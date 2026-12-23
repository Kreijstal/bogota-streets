"""Stage the short Canal Albina road crossings and their mapped merges."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'audit'), str(ROOT / 'src/prep/corridor')]
from audit.map_expansion import compiled_budget
from mapped_busway_crossing import at, grade_departure, measures, nearest
from mapped_river_bridge_stage import ASSETS, PLAN, mesh_faces
from mapped_river_crossings import builder, load_ways, segment_intersection
from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, compact_views, intersection, lane_masks, mesh_arrays, remove_covered
from lane_finish import append_geometry
from pack_tiles import add_accessor, tile_origin, write_glb, write_json
from pavement_layers import replace_faces, weld_pavement_faces
from preview_bridge_profiles import stage_paths
from roadside_fixtures import SurfaceIndex, read_glb, read_surfaces
from route_grade import ground_at
from terrain_relief import clip_faces


TILE = '-7_6'
CHAINS = (('661082882', '661082887', '661082884'), ('661082890', '661082892', '661082895'))
ARTERIALS = ('52445005', '90057710')
WATERWAY = '708111357'
HALF_WIDTH = 1.86
DEPTH = .24
WATER_CLEARANCE = .10
CLEARANCE_ALLOWANCE = .02


def frame(trace, stations, s):
    p = at(stations, trace, s)
    tangent = at(stations, trace, s + .02) - at(stations, trace, s - .02)
    tangent /= np.linalg.norm(tangent)
    return p, np.asarray((-tangent[1], tangent[0]))


def survey_paths(ways):
    result = []
    water = ways[WATERWAY]
    if water[2].get('waterway') != 'canal' or water[2].get('tunnel') != 'culvert':
        raise ValueError('The archived Canal Albina classification changed')
    for i, ids in enumerate(CHAINS):
        bank_a, bridge, bank_b = [ways[key] for key in ids]
        if any(tags.get('highway') != 'tertiary_link' or tags.get('oneway') != 'yes' for _, _, tags in (bank_a, bridge, bank_b)):
            raise ValueError('The surveyed road links must be one-way tertiary approaches')
        if (bridge[2].get('bridge') != 'yes' or bank_a[0][-1] != bridge[0][0] or bridge[0][-1] != bank_b[0][0]
                or bank_a[0][0] not in ways[ARTERIALS[i]][0] or bank_b[0][-1] not in ways[ARTERIALS[1-i]][0]):
            raise ValueError('The surveyed bank links do not connect to their mapped Carrera 39 nodes')
        crossing = []
        for a, b in zip(bridge[1], bridge[1][1:]):
            for p, q in zip(water[1], water[1][1:]):
                if (f := segment_intersection(a, b, p, q)) is not None:
                    crossing.append((a + f * (b - a)).tolist())
        if len(crossing) != 1:
            raise ValueError(f'The archived centerline of {ids[1]} does not cross Canal Albina once')
        points = np.vstack((bank_a[1], bridge[1][1:], bank_b[1][1:]))
        indices = np.r_[0, np.cumsum([len(x[1]) - 1 for x in (bank_a, bridge, bank_b)])]
        stations = measures(points)
        result.append({'ids': ids, 'line': points, 'distance': stations, 'joins': stations[indices], 'waterCrossing': crossing[0]})
    return result


def water_envelope(path, surface):
    line, distance = path['line'], path['distance']
    hits = []
    for s in np.linspace(0., distance[-1], int(np.ceil(distance[-1] / .10)) + 1):
        point, lateral = frame(line, distance, s)
        for offset in np.linspace(-HALF_WIDTH - .08, HALF_WIDTH + .08, 21):
            hits.extend((s, level) for level in surface.heights(point + offset * lateral))
    if not hits:
        raise ValueError('The selected span has no packed canal water underneath')
    s, y = np.asarray(hits).T
    start, finish = float(s.min() - .45), float(s.max() + .45)
    if start <= path['joins'][1] or finish >= path['joins'][2]:
        raise ValueError('A verified dry footing does not fit inside the archived bridge span')
    for station in (start, finish):
        point, lateral = frame(line, distance, station)
        if any(len(surface.heights(point + offset * lateral)) for offset in np.linspace(-HALF_WIDTH, HALF_WIDTH, 51)):
            raise ValueError('A proposed bank wall crosses the packed wet envelope')
    return start, finish, float(y.max())


def profile(path, surface, wet, crest):
    line, lengths = path['line'], path['distance']
    total = lengths[-1]
    start, finish = wet

    def level(s):
        heights = surface.heights(at(lengths, line, s))
        return float(np.mean(heights)) if len(heights) and np.ptp(heights) <= .015 else None

    def dry_tie(samples):
        prior = None
        for s in samples:
            if level(s) is None:
                break
            prior = s
        if prior is None:
            raise ValueError('The canal approach has no packed Carrera 39 pavement to tie to')
        return prior

    lead = dry_tie(np.arange(0., start, .05))
    tail = dry_tie(np.arange(total, finish, -.05))
    a, b = level(lead), level(tail)
    ga, gb = (a - level(lead - .25)) * 4., (level(tail + .25) - b) * 4.
    extend = 1.
    stations = np.unique(np.r_[lengths, np.linspace(0., total, int(np.ceil(total / .40)) + 1),
                              lead - extend, lead, start, finish, tail, tail + extend])
    before, hb = grade_departure(a, crest, ga, 0., stations[(stations >= lead) & (stations <= start)] - lead, easing=.6)
    after, ha = grade_departure(crest, b, 0., gb, stations[(stations >= finish) & (stations <= tail)] - finish, easing=.6)
    middle = stations[(stations > start) & (stations < finish)]
    outer_a, outer_b = stations[stations < lead], stations[stations > tail]
    output = np.r_[outer_a, lead + before, middle, finish + after, outer_b]
    heights = np.r_[[level(s) for s in outer_a], hb, np.full(len(middle), crest), ha, [level(s) for s in outer_b]]
    grade = float(np.max(np.abs(np.diff(heights) / np.diff(output))))
    if grade > .08:
        raise ValueError(f'The measured Carrera 39 joins make the profile too steep at {grade:.2%}')
    return output, heights, grade, (lead, tail)


def surface_mesh(path, stations, levels, ties, wet, other, origin, road, ground):
    line, distance = path['line'], path['distance']
    center = np.asarray([at(distance, line, s) - origin[PLAN] for s in stations])
    left, right = (np.asarray(builder.offset_polyline(center.tolist(), side * HALF_WIDTH)) for side in (-1., 1.))
    cross_slope = np.zeros(len(stations))
    for point, i, reach in ((left, 0, np.arange(len(stations))), (right, -1, np.arange(len(stations) - 1, -1, -1))):
        # Bank profiles meet the existing road beside the centerline as well.
        edge = point[i] + origin[PLAN]
        observed = road.heights(edge)
        other_edge = (right if i == 0 else left)[i] + origin[PLAN]
        opposite = road.heights(other_edge)
        if len(observed) == 1 and len(opposite) == 1:
            slope = (float(opposite[0]) - float(observed[0])) * (.5 if i == 0 else -.5)
            offset = abs(stations[reach] - stations[i])
            cross_slope[reach] += slope * np.clip(1. - offset / 3., 0., 1.)
    sides = [np.column_stack((edge[:, 0], levels + sign * cross_slope, edge[:, 1]))
             for edge, sign in ((left, -1.), (right, 1.))]
    for i, s in enumerate(stations):
        if ties[0] < s < ties[1]:
            continue
        for side in sides:
            measured = road.heights(side[i, PLAN] + origin[PLAN])
            if len(measured) and np.ptp(measured) < .02:
                side[i, 1] = float(np.mean(measured))
    road_faces = defaultdict(builder.MeshBuilder)
    structure = defaultdict(builder.MeshBuilder)
    for i in range(len(stations) - 1):
        if stations[i] < ties[0] - 1. - 1e-8 or stations[i+1] > ties[1] + 1. + 1e-8:
            continue
        a, b, c, d = (sides[0][i], sides[1][i], sides[1][i+1], sides[0][i+1])
        top = (a, b, c, d)
        if np.cross(b - a, c - a)[1] < 0.:
            top = top[::-1]
        builder.add_clipped_bridge_face(road_faces, 'bridge.deck', [tuple(v) for v in top])
        if wet[0] <= stations[i] and stations[i+1] <= wet[1]:
            underside = tuple(v - (0., DEPTH, 0.) for v in reversed(top))
            builder.add_clipped_bridge_face(structure, 'road.separator', [tuple(v) for v in underside], two_sided=True)
            for u, v in ((a, d), (c, b)):
                builder.add_clipped_bridge_face(structure, 'road.separator', [tuple(p) for p in (u, v, v-(0., DEPTH, 0.), u-(0., DEPTH, 0.))], two_sided=True)
            point, lateral = frame(line, distance, (stations[i] + stations[i+1]) * .5)
            _, neighbor_station = nearest(point, other['line'])
            neighbor = at(other['distance'], other['line'], neighbor_station)
            exterior = 0 if (neighbor - point) @ lateral > 0 else 1
            for side in (0, 1):
                u, v = sides[side][i:i+2]
                outward = v[PLAN] - u[PLAN]
                outward = np.asarray((-outward[1], outward[0])) * ((.15 if side else -.15) / np.linalg.norm(outward))
                out = np.asarray((outward[0], 0., outward[1]))
                height = np.full(2, .72)
                if side != exterior:
                    # The paired decks share a surface where their shoulders
                    # meet. Guard only the open inner edges of the wet span.
                    gaps = [nearest(p[PLAN] + origin[PLAN], other['line'])[0] - HALF_WIDTH for p in (u, v)]
                    height = np.clip((np.asarray(gaps) - .32) * 1.4, 0., .72)
                if not height.any():
                    continue
                up, vp = (u + (0., height[0], 0.), v + (0., height[1], 0.))
                rail = [(u, v, vp, up), (u + out, v + out, vp + out, up + out), (up, vp, vp + out, up + out)]
                if abs(stations[i] - wet[0]) < 1e-8:
                    rail.append((u, u + out, up + out, up))
                if abs(stations[i+1] - wet[1]) < 1e-8:
                    rail.append((v, v + out, vp + out, vp))
                for face in rail:
                    builder.add_clipped_bridge_face(structure, 'road.curb', [tuple(p) for p in face], two_sided=True)
    for station in wet:
        i = int(np.argmin(abs(stations - station)))
        end = [side[i] for side in sides]
        feet = []
        for corner in end:
            xz = corner[PLAN] + origin[PLAN]
            y = min(builder.elev_at(*xz), ground(xz)) - .18
            feet.append((corner[0], y, corner[2]))
        builder.add_clipped_bridge_face(structure, 'road.separator', [tuple(end[0]), tuple(end[1]), feet[1], feet[0]], two_sided=True)
    return mesh_faces(road_faces)['bridge.deck'], mesh_faces(structure)


def close_edges(packet, paths, fits, origin):
    lanes = {lane['id']: lane for lane in packet['lanes']}
    target = lambda key: next(row for row in packet['lanes'] if row['id'].startswith(f'lane-{TILE}-way-{key}-'))
    ties = defaultdict(list)
    for j, (path, (s, elevations, _, _)) in enumerate(zip(paths, fits)):
        polyline, lengths = path['line'], path['distance']
        for i, key in enumerate(path['ids']):
            lane = target(key)
            if any(lane['ports']):
                raise ValueError('A canal link unexpectedly owns a cross-tile port')
            lo, hi = path['joins'][i:i+2]
            q = s[(s >= lo - 1e-8) & (s <= hi + 1e-8)]
            xz = np.asarray([at(lengths, polyline, d) for d in q]) - origin[PLAN]
            lane['localCenterline'] = np.column_stack((xz[:, 0], np.interp(q, s, elevations) + .015, xz[:, 1])).tolist()
        first, last = (target(path['ids'][i]) for i in (0, 2))
        ties[ARTERIALS[j]].append((first['localCenterline'][0], None, first))
        ties[ARTERIALS[1-j]].append((last['localCenterline'][-1], last, None))
    for key, joins in ties.items():
        road = target(key)
        points = np.asarray(road['localCenterline'])
        if any(road['ports']):
            raise ValueError('The local Carrera 39 junction unexpectedly owns a cross-tile port')
        nodes = []
        for junction, incoming, outgoing in joins:
            gap = np.linalg.norm(points[:, PLAN] - np.asarray(junction)[PLAN], axis=1)
            at_node = int(gap.argmin())
            if gap[at_node] > .02 or at_node in (0, len(points) - 1) or abs(points[at_node, 1] - junction[1]) > .05:
                raise ValueError(f'Cannot prove the existing road merge for {key} at {junction}')
            nodes.append((at_node, incoming, outgoing))
            points[at_node] = junction
        nodes.sort(key=lambda row: row[0])
        cuts = [0, *(n for n, _, _ in nodes), len(points) - 1]
        ids = [road['id']]
        for i in range(1, len(cuts) - 1):
            name = f'{road["id"].rsplit("-", 1)[0]}-{i}'
            if name in lanes:
                raise ValueError(f'Duplicate local Carrera 39 split lane {name}')
            ids.append(name)
        previous_outgoing = road['nextInTile']
        for i, (start, finish) in enumerate(zip(cuts, cuts[1:])):
            lane = road if i == 0 else dict(road, id=ids[i])
            lane['localCenterline'] = points[start:finish+1].tolist()
            lane['nextInTile'] = [ids[i+1]] if i + 1 < len(ids) else previous_outgoing
            if i < len(nodes):
                _, incoming, outgoing = nodes[i]
                if incoming is not None:
                    incoming['nextInTile'] = [ids[i+1]]
                if outgoing is not None:
                    lane['nextInTile'].append(outgoing['id'])
            if i:
                packet['lanes'].append(lane)
    return {key: len(rows) for key, rows in ties.items()}


def clear_old_edges(faces, geos, masks, grid):
    """Keep the old sidewalk and curb outside the six short swept lanes."""
    changed = 0
    output = []
    for face in faces:
        horizontal = face[:, PLAN]
        cells = bins(horizontal.min(axis=0), horizontal.max(axis=0))
        nearby = set().union(*(grid[key] for key in cells if key in grid))
        covered = []
        for i in sorted(nearby):
            hit = intersection(face, masks[i])
            if len(hit) >= 3 and area(hit) > 1e-8:
                covered.append(hit)
        # Clipping and quantizing old overlays can leave long, thin triangles.
        # Discard one only when its vertices and edge midpoints remain inside the lane.
        remainder = None
        if covered:
            if area(face) < .0002:
                probes = np.r_[face[:, :3], (face[:, :3] + np.roll(face[:, :3], 1, axis=0)) / 2.]
                inside = np.zeros(len(probes), dtype=bool)
                for i in nearby:
                    planes = masks[i]
                    inside |= np.all(probes @ planes[:, :3].T + planes[:, 3] >= 0., axis=1)
                if inside.all():
                    remainder = []
            if remainder is None:
                remainder = remove_covered(geos, face, covered, min_cut=.00001, min_remaining=.00025)
        if remainder is None:
            output.append(face)
        else:
            changed += 1
            output.extend(remainder)
    return np.asarray(output).reshape(-1, 3, 8), changed


def apply(base, survey, output):
    source = base / ASSETS
    mesh = source / f'{TILE}.glb.gz'
    manifest = json.loads((source / 'index.json').read_bytes())
    packet = json.loads((source / f'{TILE}.json').read_bytes())
    ports = json.dumps(packet['ports'], separators=(',', ':'))
    size = manifest['tileSize']
    x, z = tile_origin(TILE, size)
    origin = np.asarray((x, 0., z))
    road, water = SurfaceIndex(), SurfaceIndex()
    read_surfaces(mesh, origin, {'road.asphalt': road, 'water.channel': water})
    road.finalize()
    water.finalize()
    builder.DEM = builder.DEMSampler(builder.DEM_PATH)
    ground = lambda p: ground_at({TILE: packet}, size, manifest['groundStep'], *p)
    ways = load_ways(survey)
    paths = survey_paths(ways)
    wet = [water_envelope(path, water) for path in paths]
    crest = math.ceil((max(row[2] for row in wet) + DEPTH + WATER_CLEARANCE + CLEARANCE_ALLOWANCE) * 100.) / 100.
    fits = [profile(p, road, waterline[:2], crest) for p, waterline in zip(paths, wet)]
    junctions = close_edges(packet, paths, fits, origin)
    way_prefixes = tuple(f'lane-{TILE}-way-{way}-' for chain in CHAINS for way in chain)
    links = [lane for lane in packet['lanes'] if lane['id'].startswith(way_prefixes)]
    local = np.concatenate([np.asarray(lane['localCenterline'])[:, PLAN] for lane in links])
    cells = set(bins(local.min(axis=0) - 2., local.max(axis=0) + 2.))
    masks, grid = lane_masks(links, cells, half_width=1.80, depth=.08, height=.60)
    for planes in masks:
        planes[:2, 3] += .06  # Keep neighboring clearance cells overlapping after packing.
    geos = PlanarGeometry()
    variants = [surface_mesh(path, s, y, ties, w[:2], paths[1-i], origin, road, ground)
                for i, (path, (s, y, _, ties), w) in enumerate(zip(paths, fits, wet))]
    roofs = [group[0] for group in variants]
    roofs[1] = clip_faces(roofs[1], [(t[:, :3], False) for t in roofs[0]], 16., 40)
    top = np.concatenate(roofs)
    top = replace_faces(top, weld_pavement_faces({0: (0, top)}).get(0, {}))
    deck_cuts = [triangle[:, :3] for triangle in top]
    doc, raw = read_glb(mesh)
    node = doc['nodes'][0]
    offset, scale = (np.asarray(node[key]) for key in ('translation', 'scale'))
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {item['name']: i for i, item in enumerate(doc['materials'])}
    data = bytearray(raw)
    removed = {}
    cleared = {}
    for part in parts[:]:
        name = doc['materials'][part['material']]['name']
        if name not in ('road.asphalt', 'road.curb', 'road.separator', 'ground.sidewalk', 'ground.brickPavers'):
            continue
        vertices, ids = mesh_arrays(doc, raw, part, scale, offset)
        source_faces = vertices[ids]
        if name in ('road.curb', 'ground.sidewalk'):
            clipped, cleared[name] = clear_old_edges(source_faces, geos, masks, grid)
        else:
            clipped = clip_faces(source_faces, [(t, name != 'road.asphalt') for t in deck_cuts], 16., 40)
        if len(clipped) == len(source_faces) and np.array_equal(source_faces, clipped):
            continue
        removed[name] = len(source_faces) - len(clipped)
        append_geometry(doc, data, part, clipped.reshape(-1, 8), offset, scale, add_accessor)
    deck = dict(doc['materials'][materials['road.asphalt']], name='bridge.deck',
                extras={'corridorSurface': 'road.asphalt'})
    materials['bridge.deck'] = len(doc['materials'])
    doc['materials'].append(deck)
    additions = {'bridge.deck': top}
    for name in ('road.separator', 'road.curb'):
        additions[name] = np.concatenate([group[1][name] for group in variants])
    for name, faces in additions.items():
        if name == 'bridge.deck':
            faces[:, :, 6:8] = faces[:, :, PLAN] + origin[PLAN]
        part = {'material': materials[name], 'mode': 4}
        append_geometry(doc, data, part, faces.reshape(-1, 8), offset, scale, add_accessor)
        parts.append(part)
    if json.dumps(packet['ports'], separators=(',', ':')) != ports:
        raise ValueError('The Canal Albina edit touched an attached boundary port')
    manifest['tiles'][TILE].update(triangles=sum(doc['accessors'][p['indices']]['count'] // 3 for p in parts), draws=len(parts))
    game = output / 'game'
    game.mkdir(parents=True)
    stage_paths(base, game, {TILE})
    out = game / ASSETS
    write_glb(out / mesh.name, doc, compact_views(doc, data))
    contract = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())
    peak = compiled_budget(out / mesh.name, size, contract['frame']['renderCellMeters'])
    if peak > contract['triangleBudget']['t0']:
        raise ValueError(f'{TILE} touches up to {peak} triangles in one rendered cell')
    manifest['tiles'][TILE]['peakCellTriangles'] = peak
    write_json(out / f'{TILE}.json', packet)
    write_json(out / 'index.json', manifest)
    write_json(output / 'canal-bridges.json', {'tile': TILE, 'sourceMeshSHA256': sha256(mesh.read_bytes()).hexdigest(),
               'sourceSurveySHA256': sha256(survey.read_bytes()).hexdigest(), 'crestY': crest,
               'slabThicknessMetres': DEPTH, 'modeledWaterClearanceMetres': crest - max(row[2] for row in wet) - DEPTH,
               'spans': [{'ways': path['ids'], 'waterCrossing': path['waterCrossing'], 'bridgeMetres': float(np.diff(path['joins'])[1]),
                          'abutmentStations': list(w[:2]), 'highestWetY': w[2], 'maximumGrade': fit[2],
                          'packedRoadTies': list(fit[3])}
                         for path, w, fit in zip(paths, wet, fits)], 'splitJunctions': junctions, 'portCount': len(packet['ports']),
               'clipTriangleDelta': removed, 'clearedOldEdgeFaces': cleared, 'peakRenderCellTriangles': peak,
               'addedTriangles': {name: len(faces) for name, faces in additions.items()}})
    print(f'Staged two measured Canal Albina links with a {crest:.2f} m deck crest', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('--survey', required=True, type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    if args.stage.exists():
        parser.error('Use a new preview directory')
    apply(args.game.resolve(), args.survey, args.stage.resolve())


if __name__ == '__main__':
    main()
