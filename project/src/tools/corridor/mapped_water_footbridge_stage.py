"""Stage three measured water footbridges and a surveyed travel-lane opening."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from mapped_canal_bridge_stage import ROOT, TILE, frame
from audit.map_expansion import ExpansionElevation, bounds, compiled_budget
from busway_joins import subtract
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from mapped_busway_crossing import at, grade_departure, measures, nearest
from mapped_river_bridge_stage import ASSETS, PLAN, mesh_faces
from mapped_river_crossings import builder, find_crossings, load_ways
from pack_tiles import add_accessor, tile_origin, write_glb, write_json
from preview_bridge_profiles import remove_coplanar_fragments, remove_matches, stage_paths
from roadside_fixtures import SurfaceIndex, read_glb, read_surfaces
from route_grade import ground_at
from terrain_relief import clip_faces


NEIGHBOR = '-6_6'
CHAINS = (
    ('661082418', ('661082415', '661082418', '661082417'), '708111355'),
    ('692637463', ('692637462', '692637463', '692637464'), '636183964'),
    ('636181219', ('636181219', '636181220'), '90034569'),
)
HALF_WIDTH = 1.65  # retain the measured width of the archived packed deck
DEPTH = .24
PAVEMENT = ('road.asphalt', 'road.trunk', 'road.busway')
JERSEY_RAMP = '24152203'
JERSEY_THROUGH = '638011660'


def chain(ways, ids):
    refs, points = [], []
    for key in ids:
        nodes, line, _ = ways[key]
        if refs and nodes[-1] == refs[-1]:
            nodes, line = nodes[::-1], line[::-1]
        if refs and nodes[0] != refs[-1]:
            raise ValueError(f'The mapped footway {key} no longer joins {refs[-1]}')
        start = int(bool(refs))
        refs.extend(nodes[start:])
        points.extend(line[start:])
    return np.asarray(points)


def sample_levels(surface, point, normal, width=HALF_WIDTH):
    return [(v, float(max(h))) for v in np.linspace(-width, width, 15)
            if len(h := surface.heights(point + normal * v))]


def fit_walk(points, water, road, side_paths, bridge):
    stations = measures(points)
    total = stations[-1]
    wet = []
    for s in np.linspace(.015, total - .015, int(total / .07) + 1):
        p, normal = frame(points, stations, s)
        wet.extend((s, y) for _, y in sample_levels(water, p, normal, HALF_WIDTH+.06))
    if not wet:
        raise ValueError(f'{bridge} has no measured water below the mapped bridge')
    lo = min(s for s, _ in wet) - .45
    hi = max(s for s, _ in wet) + .45
    if not 0. < lo < hi < total:
        raise ValueError(f'{bridge} has no dry modeled bank seat')
    crest = math.ceil((max(y for _, y in wet) + DEPTH + .12) * 100.) / 100.

    def landing(mark, stop, direction):
        for s in np.arange(stop, mark + direction * .025, direction * .025):
            p, normal = frame(points, stations, s)
            if not sample_levels(road, p, normal):
                continue
            measured = []
            for d in np.arange(0., 1.6, .10) * direction:
                p, normal = frame(points, stations, s + d)
                measured.extend((d, v, y) for v, y in sample_levels(road, p, normal))
            along, across, y = np.asarray(measured).T
            plane = np.column_stack((along, across, np.ones(len(y))))
            slope, crossfall, level = np.linalg.lstsq(plane, y, rcond=None)[0]
            return (s, float(level), float(crossfall), float(slope))
        raise ValueError(f'{bridge} has no packed asphalt at the mapped road end')

    start, end = landing(0., lo, -1), landing(total, hi, 1)
    knots = [(start[0], start[1]), (lo, crest), (hi, crest), (end[0], end[1])]
    if bridge == '636181219':
        # The independent cycle path meets the western bank at the old bridge
        # head. Keep its exact junction tied into the lower fitted profile.
        join = stations[1]
        point = at(stations, points, join)
        values = side_paths.heights(point)
        if len(values):
            level = float(min(values))
            knots.insert(-1, (join, level))
    grade = 0.
    piece = []
    for (a, y), (b, z) in zip(knots, knots[1:]):
        run = np.unique(np.r_[np.linspace(0., b - a, max(2, int((b - a) / .32) + 1)),
                              stations[(stations > a) & (stations < b)] - a])
        slope_a = start[3] if a == start[0] else 0.
        slope_b = end[3] if b == end[0] else 0.
        along, heights = grade_departure(y, z, slope_a, slope_b, run, easing=.30, max_grade=.10)
        grade = max(grade, abs(np.diff(heights) / np.diff(along)).max())
        piece.extend(zip(along + a, heights))
    # Fill the shoulder part of the angled mouths. The actual old road
    # footprint is cut out of this extension during the mesh edit.
    for (tie, level, _, slope), edge in ((start, 0.), (end, total)):
        heel = np.linspace(edge, tie, int(np.ceil(abs(edge - tie) / .30)) + 1)
        piece.extend((s, level + slope * (s - tie)) for s in heel)
    return {'points': points, 'distance': stations, 'wet': (lo, hi), 'crest': crest,
            'waterMax': max(y for _, y in wet), 'ties': (start, end), 'grade': float(grade),
            'profile': np.unique(np.asarray(piece), axis=0)}


def build_walk(tile, size, fits, ground):
    x, z = tile_origin(tile, size)
    local = np.array([x, z])
    output = defaultdict(builder.MeshBuilder)
    for span in fits:
        line, lengths = span['points'], span['distance']
        lo, hi = span['wet']
        wet_s = np.linspace(lo, hi, int(np.ceil((hi - lo) / 2.2)) + 1)
        axis = np.asarray([at(lengths, line, s) - local for s in wet_s])
        builder.add_profiled_walk_span(output, [(p[0], span['crest'], p[1]) for p in axis],
                                       HALF_WIDTH, {}, 0., 0., lambda *_: True, deck_depth=DEPTH)
        for s in (lo, hi):
            p, normal = frame(line, lengths, s)
            a, b = p - normal * HALF_WIDTH, p + normal * HALF_WIDTH
            feet = [min(ground(v), span['crest'] - DEPTH) - .12 for v in (a, b)]
            face = [(a[0]-x, span['crest'], a[1]-z), (b[0]-x, span['crest'], b[1]-z),
                    (b[0]-x, feet[1], b[1]-z), (a[0]-x, feet[0], a[1]-z)]
            builder.add_clipped_bridge_face(output, 'road.separator', face, two_sided=True)
        for i, marks in enumerate((span['profile'][span['profile'][:, 0] <= lo + 1e-8],
                                   span['profile'][span['profile'][:, 0] >= hi - 1e-8])):
            marks = np.asarray([(s, y) for j, (s, y) in enumerate(marks)
                                if not j or s - marks[j-1, 0] > 1e-7])
            for a, corner, b, joint in zip(line, line[1:], line[2:], lengths[1:-1]):
                before, after = corner - a, b - corner
                cosine = float(before @ after / (np.linalg.norm(before) * np.linalg.norm(after)))
                if cosine > .98 or not marks[0, 0] < joint < marks[-1, 0]:
                    continue
                # Dense samples beside an inside mitre would fold the strip
                # back over itself. The surveyed shared corner stays pinned.
                reach = HALF_WIDTH * math.sqrt((1. - cosine) / max(.05, 1. + cosine)) + .05
                distance = abs(marks[:, 0] - joint)
                marks = marks[(distance >= reach) | (distance < 1e-7)]
            center = np.asarray([at(lengths, line, s) for s, _ in marks])
            left = builder.offset_polyline(center.tolist(), -HALF_WIDTH)
            right = builder.offset_polyline(center.tolist(), HALF_WIDTH)
            sections = []
            for (s, y), a, b in zip(marks, left, right):
                tie_s, _, crossfall, _ = span['ties'][i]
                crossfall *= np.clip(1. - (s - tie_s) * (1 if i == 0 else -1) / 2., 0., 1.)
                sections.append(((a[0]-x, y - crossfall*HALF_WIDTH, a[1]-z),
                                 (b[0]-x, y + crossfall*HALF_WIDTH, b[1]-z)))
            for (a, b), (d, c) in zip(sections, sections[1:]):
                builder.add_clipped_bridge_face(output, 'ground.sidewalk', [a, b, c, d])
                for u, v in ((a, d), (c, b)):
                    uf = (u[0], min(u[1] - .15, ground((u[0]+x, u[2]+z))), u[2])
                    vf = (v[0], min(v[1] - .15, ground((v[0]+x, v[2]+z))), v[2])
                    builder.add_clipped_bridge_face(output, 'road.curb', [u, v, vf, uf], two_sided=True)
    return mesh_faces(output)


def archived_shell(tile, size, ways, elevation):
    x, z = tile_origin(tile, size)
    geometry = defaultdict(builder.MeshBuilder)
    for bridge, _, _ in CHAINS:
        line = ways[bridge][1] - [x, z]
        builder.add_bridge_structure(geometry, line.tolist(), True, HALF_WIDTH, 5.6,
                                     f'fb_{bridge}', True, True)
    builder.DEM = elevation
    for cell in geometry.values():
        cell.drape_dem(x, z)
    builder.DEM = None
    return mesh_faces(geometry)


def barrier_source(ways, elevation, x, z):
    _, line, tags = ways[JERSEY_RAMP]
    if tags.get('highway') != 'trunk_link' or tags.get('barrier') or 'layer' in tags:
        raise ValueError('The inherited Jersey ribbon needs new source attribution')
    source = defaultdict(builder.MeshBuilder)
    width = max(3.4, int(tags['lanes']) * 1.75)
    y = builder.ROAD_Y + .008 + builder.stable_hash('road_' + JERSEY_RAMP) * .008
    builder.add_raised_curb_ribbon(source, 'road.separator', (line - [x, z]).tolist(), .24, y, y + .82,
                                   center_offset=-(width + .34), both_sides=True)
    builder.DEM = elevation
    for cell in source.values():
        cell.drape_dem(x, z)
    builder.DEM = None
    trace = builder.resample_polyline((line - [x, z]).tolist(), 16.)
    center = np.asarray(builder.offset_polyline(trace, -(width + .34)))
    return mesh_faces(source)['road.separator'][:, :, :3], center, y, elevation, (x, z)


def open_jersey_ribbon(faces, centerline, half_width=1.80):
    # The source mesh belongs to one height layer. Subtract the mitered
    # carriageway footprint directly from its top and vertical walls.
    left = builder.offset_polyline(centerline, half_width)
    right = builder.offset_polyline(centerline, -half_width)
    masks = [(a, b, d, c) for a, b, c, d in zip(right, right[1:], left, left[1:])]
    trimmed = []
    change = 0
    for face in faces:
        original = [tuple(p) for p in face]
        pieces = [original]
        for mask in masks:
            pieces = [piece for polygon in pieces for piece in subtract(polygon, mask)]
        change += pieces != [original]
        trimmed.extend((p[0], b, c) for p in pieces for b, c in zip(p[1:], p[2:]))
    return np.asarray(trimmed).reshape(-1, 3, 8), change


def edit_mesh(source, target, old, extra, divider, masks):
    doc, raw = read_glb(source)
    node = doc['nodes'][0]
    translation, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    mats = {m['name']: i for i, m in enumerate(doc['materials'])}
    data = bytearray(raw)
    counts = defaultdict(int)
    sidewalk_cuts = [(face[:, :3], False) for face in extra['ground.sidewalk']]
    road_cuts = []
    for part in parts:
        if doc['materials'][part['material']]['name'] not in PAVEMENT:
            continue
        v, i = mesh_arrays(doc, raw, part, scale, translation)
        for face in v[i, :3]:
            if np.cross(face[1] - face[0], face[2] - face[0])[1] > .002:
                road_cuts.append((face, False))
    for name in ('ground.sidewalk', 'road.curb'):
        extra[name] = clip_faces(extra[name], road_cuts, 16., 40)
    for part in parts[:]:
        name = doc['materials'][part['material']]['name']
        if name not in old and name not in ('ground.sidewalk', 'ground.brickPavers', 'road.curb'):
            continue
        vertices, ids = mesh_arrays(doc, raw, part, scale, translation)
        faces = vertices[ids]
        revised = faces
        if name in old:
            targets = old[name][:, :, :3]
            retire, _ = remove_matches(faces, targets)
            remove_coplanar_fragments(faces, targets, retire, fascia=True)
            if retire.any():
                counts[name] += int(retire.sum())
                revised = faces[~retire]
        if name == 'road.separator' and divider is not None:
            targets, center, base, dem, world = divider
            belongs, _ = remove_matches(revised, targets)
            remove_coplanar_fragments(revised, targets, belongs, fascia=True)
            low, high = center.min(0) - .27, center.max(0) + .27
            inside = np.all((revised[:, :, PLAN] >= low) & (revised[:, :, PLAN] <= high), axis=(1, 2))
            # Earlier road joins clipped and refitted some vertical faces.
            # Keep their attribution within the original offset and section.
            for j in np.flatnonzero(inside & ~belongs):
                fragment = revised[j, :, :3]
                belongs[j] = all(nearest(p[PLAN], center)[0] < .267
                                 and base - .07 < p[1] - dem.elev(*(p[PLAN] + world)) < base + .87
                                 for p in fragment)
            if belongs.any():
                open_spans, changed = open_jersey_ribbon(revised[belongs], masks)
                if changed:
                    counts['jerseyFacesOpened'] += changed
                    revised = np.concatenate((revised[~belongs], open_spans))
        if name in ('ground.sidewalk', 'ground.brickPavers', 'road.curb'):
            revised = clip_faces(revised, sidewalk_cuts, 16., 40)
        if not len(revised):
            parts.remove(part)
        elif len(revised) != len(faces) or not np.array_equal(revised, faces):
            append_geometry(doc, data, part, revised.reshape(-1, 8), translation, scale, add_accessor)
    for name, faces in extra.items():
        part = {'material': mats[name], 'mode': 4}
        append_geometry(doc, data, part, faces.reshape(-1, 8), translation, scale, add_accessor)
        parts.append(part)
    write_glb(target, doc, compact_views(doc, data))
    return dict(counts), sum(doc['accessors'][p['indices']]['count'] // 3 for p in parts), len(parts)


def apply(base, survey, output):
    source = base / ASSETS
    manifest = json.loads((source / 'index.json').read_bytes())
    contract = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())
    size = manifest['tileSize']
    packets = {t: json.loads((source / f'{t}.json').read_bytes()) for t in (TILE, NEIGHBOR)}
    dem_path = ROOT / 'osm/dem_bogota.json'
    dem = builder.DEMSampler(dem_path)
    topography = ExpansionElevation(ROOT / 'osm/copernicus_N04W075_dem.tif', contract['frame'], bounds(TILE, size),
                                    json.loads(dem_path.read_bytes())['datumASL'], dem.elev)
    road, water, side_paths = SurfaceIndex(), SurfaceIndex(), SurfaceIndex()
    for t in packets:
        x, z = tile_origin(t, size)
        read_surfaces(source / f'{t}.glb.gz', np.array([x, 0., z]),
                      {**dict.fromkeys(PAVEMENT, road), 'water.channel': water, 'ground.brickPavers': side_paths})
    for surface in (road, water, side_paths):
        surface.finalize()
    ways = load_ways(survey)
    fits = []
    for bridge, ids, canal in CHAINS:
        mapped_water, lower_road = find_crossings(ways[bridge], ways)
        if len(mapped_water) != 1 or mapped_water[0]['way'] != canal or lower_road:
            raise ValueError(f'{bridge} no longer represents one water-only crossing')
        fits.append(fit_walk(chain(ways, ids), water, road, side_paths, bridge))
    ground = lambda p: ground_at(packets, size, manifest['groundStep'], *p)
    game = output / 'game'
    game.mkdir(parents=True)
    stage_paths(base, game, set(packets))
    assets = game / ASSETS
    report = {}
    for t in packets:
        old = archived_shell(t, size, ways, topography if t == TILE else dem)
        extra = build_walk(t, size, fits, ground)
        divider, masks = None, None
        if t == TILE:
            x, z = tile_origin(t, size)
            divider = barrier_source(ways, topography, x, z)
            lane = next(l for l in packets[t]['lanes'] if f'-way-{JERSEY_THROUGH}-' in l['id'])
            masks = np.asarray(lane['localCenterline'])[:, PLAN].tolist()
        filename = f'{t}.glb.gz'
        counts, triangles, draws = edit_mesh(source / filename, assets / filename, old, extra, divider, masks)
        (assets / f'{t}.json').symlink_to(source / f'{t}.json')
        peak = compiled_budget(assets / filename, size, contract['frame']['renderCellMeters'])
        if peak > contract['triangleBudget']['t0']:
            raise ValueError(f'{t} exceeds the render cell budget at {peak} triangles')
        manifest['tiles'][t].update(triangles=triangles, draws=draws, peakCellTriangles=peak)
        report[t] = {'retired': counts, 'meshSHA256': sha256((assets / filename).read_bytes()).hexdigest()}
    write_json(assets / 'index.json', manifest)
    write_json(output / 'water-footbridges.json', {'tiles': report,
               'fits': [{'bridge': k, 'ways': ids, 'waterWay': w, 'wet': span['wet'], 'grade': span['grade'],
                         'crest': span['crest'], 'waterMax': span['waterMax'], 'ties': span['ties']}
                        for (k, ids, w), span in zip(CHAINS, fits)]})
    print(json.dumps(report), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('--survey', required=True, type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    apply(args.game.resolve(), args.survey.resolve(), args.stage.resolve())


if __name__ == '__main__':
    main()
