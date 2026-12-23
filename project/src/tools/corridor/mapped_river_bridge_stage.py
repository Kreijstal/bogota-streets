"""Stage connected, bank-supported roadway profiles over the mapped Río Tunjuelito spans."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'audit'), str(ROOT / 'src/prep/corridor')]
from mapped_river_crossings import PLAN, PAVEMENT, builder, load_ways
from intersection_surfaces import compact_views, intersection, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, tile_origin, write_glb, write_json
from preview_bridge_profiles import stage_paths
from roadside_fixtures import SurfaceIndex, read_glb, read_surfaces
from terrain_relief import clip_faces


ASSETS = Path('build/assets/corridor')
DEPTH = .72
WATER_CLEARANCE = .35
GRADE_LIMIT = .08
APPROACH_TAPER = 28.5
LANE_DATUM_BLEND = 10.
GUIDE_CHAINS = {'reverseRoute': ('246741001', '74515672', '80205596'),
                'route': ('74518739', '74515689', '74515664')}
ROAD_LINKS = ((('74515670', 0), ('89723706', 0), '260480442'),
              (('814005688', 1), ('74515676', 0), '880654915'))
SURFACE_DETAILS = ('road.curb', 'road.separator', 'road.marking', 'road.paint.white',
                   'road.paint.yellow', 'ground.sidewalk')


@dataclass(frozen=True)
class RiverProfile:
    center: np.ndarray
    across: np.ndarray
    along: np.ndarray
    deck_bands: tuple
    wet: float
    crest: float
    taper: float

    @property
    def limit(self):
        return self.wet + self.taper

    def stations(self, xz):
        return (xz - self.center) @ self.along

    def cross(self, xz):
        return (xz - self.center) @ self.across

    def height(self, stations):
        phase = np.clip((self.limit - abs(stations)) / self.taper, 0., 1.)
        return self.crest * phase**2 * (3. - 2. * phase)

    def point(self, station, lateral):
        basis = np.stack((self.along, self.across))
        return self.center + np.linalg.solve(basis, [station, lateral])


def road_height(surface, point, expected):
    heights = surface.heights(point)
    heights = heights[abs(heights - expected) < .44]
    return float(max(heights)) if len(heights) else None


def profile_for(ways, evidence, origin, road, water):
    keys = ('74515670', '74515672', '74515689', '74515676')
    if set(keys) != set(evidence['bridges']):
        raise ValueError('This replay requires the four surveyed Río Tunjuelito roadway spans')
    traces = np.asarray([ways[key][1] for key in keys]) - origin[PLAN]
    tangent = traces[1, 1] - traces[1, 0]
    tangent /= np.linalg.norm(tangent)
    across = np.asarray((-tangent[1], tangent[0]))
    crossings = np.asarray([evidence['bridges'][key]['waterCrossings'][0]['point'] for key in keys]) - origin[PLAN]
    center = crossings.mean(axis=0)
    slope = np.linalg.lstsq(((crossings - center) @ across)[:, None], (crossings - center) @ tangent, rcond=None)[0][0]
    along = tangent - slope * across
    centers = ((traces - center) @ across).mean(axis=1)
    bands = ((centers[1] - 2.2, centers[0] + 5.25), (centers[3] - 5.25, centers[2] + 2.2))
    probe = RiverProfile(center, across, along, bands, 7.5, 0., APPROACH_TAPER)
    levels = []
    wet = []
    for low, high in bands:
        for station in np.arange(-8., 8.001, .25):
            for offset in np.arange(low, high + .01, .25):
                point = probe.point(station, offset)
                water_y = water.heights(point)
                if not len(water_y):
                    continue
                terrain = builder.elev_at(*(point + origin[PLAN]))
                road_y = road_height(road, point, terrain + .20)
                # The packed gap between the parallel lanes has the same bridge
                # slab over water. Fit its underside to the adjacent road datum.
                levels.append(float(max(water_y) - (terrain + .18 if road_y is None else road_y)))
                wet.append(abs(station))
    if not levels or max(wet) > 7.25:
        raise ValueError('The packed wet footprint exceeds the surveyed crossing profile')
    crest = np.ceil((max(levels) + DEPTH + WATER_CLEARANCE + .035) * 100.) / 100.
    return RiverProfile(center, across, along, bands, 7.5, float(crest), APPROACH_TAPER)


def slice_faces(faces, normal, origin, start, end):
    planes = np.asarray([(*normal, -normal @ origin - start), (*(-normal), normal @ origin + end)])
    triangles = []
    for face in faces:
        clipped = intersection(face, planes)
        triangles.extend((clipped[0], a, b) for a, b in zip(clipped[1:], clipped[2:]))
    return np.asarray(triangles).reshape(-1, 3, 8)


def normalise(faces):
    normal = np.cross(faces[:, 1, :3] - faces[:, 0, :3], faces[:, 2, :3] - faces[:, 0, :3])
    length = np.linalg.norm(normal, axis=1)
    valid = length > 1e-8
    faces = faces[valid]
    faces[:, :, 3:6] = normal[valid, None] / length[valid, None, None]
    return faces


def mesh_faces(mesh):
    faces = defaultdict(list)
    for cell in mesh.values():
        for material, (positions, normals, uv, ids) in cell.buckets.items():
            fields = np.column_stack((np.asarray(positions).reshape(-1, 3), np.asarray(normals).reshape(-1, 3),
                                      np.asarray(uv).reshape(-1, 2)))
            faces[material].extend(fields[np.asarray(ids).reshape(-1, 3)])
    return {name: np.asarray(corners) for name, corners in faces.items()}


def move_road(faces, profile, tile_origin, *, roof):
    position = faces[:, :, PLAN]
    station, lateral = profile.stations(position), profile.cross(position)
    within = ((station.max(axis=1) > -profile.limit) & (station.min(axis=1) < profile.limit)
              & (lateral.min(axis=1) > min(a for a, _ in profile.deck_bands) - 2.)
              & (lateral.max(axis=1) < max(b for _, b in profile.deck_bands) + 2.))
    for i in np.flatnonzero(within):
        xz = position[i].mean(axis=0)
        datum = builder.elev_at(*(xz + tile_origin[PLAN]))
        if abs(faces[i, :, 1].mean() - datum) > (0.50 if roof else 1.10):
            within[i] = False
    if not within.any():
        return faces, np.empty((0, 3, 8))
    n = np.asarray((profile.along[0], 0., profile.along[1]))
    o = np.asarray((profile.center[0], 0., profile.center[1]))
    stops = np.unique(np.r_[station.min() - 1., -profile.limit,
                            np.arange(-profile.limit, profile.limit, 1.25),
                            -profile.wet, profile.wet, profile.limit, station.max() + 1.])
    retained, raised = [faces[~within]], []
    selected = faces[within]
    plan_y = station[within]
    for start, end in zip(stops, stops[1:]):
        candidates = selected[(plan_y.min(axis=1) < end + 1e-8) & (plan_y.max(axis=1) > start - 1e-8)]
        section = slice_faces(candidates, n, o, start, end)
        if not len(section):
            continue
        position = section[:, :, PLAN]
        section[:, :, 1] += profile.height(profile.stations(position))
        if roof and start >= -profile.limit and end <= profile.limit:
            raised.append(normalise(section))
        else:
            retained.append(normalise(section))
    return np.concatenate(retained), np.concatenate(raised) if raised else np.empty((0, 3, 8))


def restore_banks(profile, origin, ways, connecting, roof):
    """Restore only source-aligned pavement uncovered by the obsolete ramps."""
    surveyed = defaultdict(builder.MeshBuilder)
    for key in sorted(connecting):
        _, trace, tags = ways[key]
        busway = tags.get('highway') == 'service' and tags.get('bus') in ('yes', 'designated')
        width = 2.2 if busway else max(3.4, int(tags.get('lanes', 2)) * 1.75)
        jitter = builder.stable_hash(f'road_{key}') * .008
        height = builder.BUSWAY_Y + jitter / 2. if busway else builder.ROAD_Y + .008 + jitter
        material = 'road.busway' if busway else 'road.trunk'
        builder.add_clipped_ribbon(surveyed, material, (trace - origin[PLAN]).tolist(), width, height,
                                   busway_uv=busway)
    for cell in surveyed.values():
        cell.drape_dem(origin[0], origin[2])
    normal = np.asarray((profile.along[0], 0., profile.along[1]))
    center = np.asarray((profile.center[0], 0., profile.center[1]))
    recorded = roof.nearby(profile.center, 58.)
    recorded = np.unique(recorded.reshape(-1, 9), axis=0).reshape(-1, 3, 3)
    output = {}
    for name, faces in mesh_faces(surveyed).items():
        recorded_stations = profile.stations(faces[:, :, PLAN])
        low, high = recorded_stations.min(axis=1), recorded_stations.max(axis=1)
        keep = (low < 52.) & (high > -52.) & ((low < -profile.limit) | (high > profile.limit))
        fill = np.concatenate((slice_faces(faces[keep], normal, center, -52., -profile.limit),
                               slice_faces(faces[keep], normal, center, profile.limit, 52.)))
        if not len(fill):
            continue
        old = [(face, False) for face in recorded]
        restored = normalise(clip_faces(fill, old, 16., 40))
        if len(restored):
            output[name] = restored
            roof.add(restored[:, :, :3])
    return output


def make_shell(profile, origin, roofs, water):
    meshes = defaultdict(builder.MeshBuilder)
    clearance = []

    def xyz(station, lateral):
        point = profile.point(station, lateral)
        natural_y = builder.elev_at(*(point + origin[PLAN]))
        h = road_height(roofs, point, natural_y + profile.crest + .18)
        return np.asarray([point[0], natural_y + profile.crest + .18 if h is None else h, point[1]])

    for left, right in profile.deck_bands:
        stations = np.linspace(-profile.wet, profile.wet, 25)
        for a, b in zip(stations, stations[1:]):
            corners = np.asarray([xyz(s, t) for s, t in ((a, left), (a, right), (b, right), (b, left))])
            bottom = corners - (0., DEPTH, 0.)
            builder.add_clipped_bridge_face(meshes, 'road.separator', [tuple(p) for p in bottom], two_sided=True)
            for i, j in ((0, 3), (2, 1)):
                builder.add_clipped_bridge_face(meshes, 'road.separator', [tuple(p) for p in (corners[i], corners[j], bottom[j], bottom[i])], two_sided=True)
        for station in (-profile.wet, profile.wet):
            edge = np.asarray([xyz(station, off) for off in (left, right)])
            low = edge.copy()
            for i, point in enumerate(edge):
                ground = builder.elev_at(*(point[PLAN] + origin[PLAN]))
                low[i, 1] = ground - .25
            for offset in np.linspace(left, right, 41):
                if len(water.heights(profile.point(station, offset))):
                    raise ValueError('The concrete abutment would cross the packed water surface')
            builder.add_clipped_bridge_face(meshes, 'road.separator', [tuple(p) for p in (edge[0], edge[1], low[1], low[0])], two_sided=True)
        for station in np.linspace(-profile.wet, profile.wet, 61):
            for offset in np.linspace(left, right, 51):
                top = xyz(station, offset)
                clearance.extend(top[1] - DEPTH - y for y in water.heights(top[PLAN]))
    if not clearance or min(clearance) < WATER_CLEARANCE:
        raise ValueError(f'The copied road envelope cannot meet water clearance: {min(clearance, default=None)}')
    return mesh_faces(meshes)['road.separator'], float(min(clearance))


def regrade_lanes(packet, ids, profile, surfaces, origin):
    grades = {}
    limit = profile.limit + LANE_DATUM_BLEND
    for lane in packet['lanes']:
        if not any(f'-way-{key}-' in lane['id'] for key in ids):
            continue
        points = np.asarray(lane['localCenterline'])
        out = [points[0]]
        for a, b in zip(points, points[1:]):
            near = profile.stations(np.asarray((a, b))[:, PLAN])
            if near.min() < limit and near.max() > -limit:
                run = np.linalg.norm((b - a)[PLAN])
                out.extend(a + t * (b - a) for t in np.linspace(0., 1., int(np.ceil(run / .75)) + 1)[1:])
            else:
                out.append(b)
        points = np.asarray(out)
        samples = profile.stations(points[:, PLAN])
        active = abs(samples) <= limit
        for i in np.flatnonzero(active):
            offset = profile.height(samples[i])
            datum = builder.elev_at(*(points[i, PLAN] + origin[PLAN]))
            y = road_height(surfaces, points[i, PLAN], datum + .19 + offset)
            if y is None:
                raise ValueError(f'{lane["id"]} lacks its measured road surface at {points[i]}')
            # Connect the measured deck to the pre-existing guide datum over
            # several metres of unchanged approach paving.
            weight = np.clip((limit - abs(samples[i])) / LANE_DATUM_BLEND, 0., 1.)
            weight = weight**2 * (3. - 2. * weight)
            points[i, 1] += weight * (y + .02 - points[i, 1])
        runs = np.linalg.norm(np.diff(points[:, PLAN], axis=0), axis=1)
        slopes = abs(np.diff(points[:, 1]) / np.maximum(runs, 1e-6))
        grade = float(max(slopes[active[:-1] | active[1:]], default=0.))
        if grade > GRADE_LIMIT:
            raise ValueError(f'{lane["id"]} exceeds the 8% road limit at {grade:.2%}')
        lane['localCenterline'] = points.tolist()
        grades[lane['id']] = grade
    return grades


def center_guides(manifest, ways, profile, origin):
    report = {}
    for field, names in GUIDE_CHAINS.items():
        chain = [ways[name] for name in names]
        if any(a[0][-1] != b[0][0] for a, b in zip(chain, chain[1:])):
            raise ValueError(f'The archived bridge chain for {field} is disconnected')
        lane = np.concatenate([chain[0][1], *(row[1][1:] for row in chain[1:])]) - origin[PLAN]
        vectors = np.diff(lane, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        starts = lane[:-1][lengths > .01]
        vectors = vectors[lengths > .01]
        runs = (vectors * vectors).sum(axis=1)
        world = np.asarray(manifest[field]).copy()
        points = world - origin[PLAN]
        offsets = []
        for i in np.flatnonzero(abs(profile.stations(points)) < 120.):
            relative = points[i] - starts
            fraction = np.clip((relative * vectors).sum(axis=1) / runs, 0., 1.)
            projected = starts + fraction[:, None] * vectors
            delta = projected - points[i]
            gaps = np.linalg.norm(delta, axis=1)
            closest = int(gaps.argmin())
            if gaps[closest] > 6. or np.any(projected[closest] < 2.) or np.any(projected[closest] > manifest['tileSize'] - 2.):
                continue
            fraction = np.clip((120. - abs(profile.stations(points[i]))) / 45., 0., 1.)
            weight = fraction**2 * (3. - 2. * fraction)
            world[i] += weight * delta[closest]
            offsets.append(float(weight * gaps[closest]))
        if not offsets or max(offsets) < .75:
            raise ValueError(f'No out-of-lane guide samples could be attributed to {field}')
        manifest[field] = world.tolist()
        report[field] = {'guidePoints': len(offsets), 'maximumCorrectionMetres': max(offsets)}
    return report


def connect_road_lanes(packet, ways, tile):
    lanes = {lane['id']: lane for lane in packet['lanes'] if lane['kind'] == 'traffic-lane'}
    linked = []
    for (from_way, from_index), (to_way, to_index), node in ROAD_LINKS:
        before, _, before_tags = ways[from_way]
        after, _, after_tags = ways[to_way]
        if before[-1] != node or after[0] != node or any(
                tags.get('oneway') != 'yes' for tags in (before_tags, after_tags)):
            raise ValueError(f'The surveyed traffic direction at node {node} changed')
        source = lanes[f'lane-{tile}-way-{from_way}-{from_index}']
        target = lanes[f'lane-{tile}-way-{to_way}-{to_index}']
        join = np.asarray(source['localCenterline'][-1]) - target['localCenterline'][0]
        if np.linalg.norm(join) > .03:
            raise ValueError(f'The fitted road endpoints at node {node} do not meet')
        if target['id'] not in source['nextInTile']:
            source['nextInTile'].append(target['id'])
        linked.append({'node': node, 'from': source['id'], 'to': target['id']})
    return linked


def stage(base, evidence, survey, output):
    data = json.loads(evidence.read_bytes())
    tile = data['tile']
    source = base / ASSETS
    mesh = source / f'{tile}.glb.gz'
    if data['sourceMeshSHA256'] != sha256(mesh.read_bytes()).hexdigest() or data['sourceSurveySHA256'] != sha256(survey.read_bytes()).hexdigest():
        raise ValueError('The measured crossing archive and packed source no longer agree')
    packet = json.loads((source / f'{tile}.json').read_bytes())
    manifest = json.loads((source / 'index.json').read_bytes())
    x, z = tile_origin(tile, manifest['tileSize'])
    origin = np.asarray((x, 0., z))
    builder.DEM = builder.DEMSampler(builder.DEM_PATH)
    road, water = SurfaceIndex(), SurfaceIndex()
    read_surfaces(mesh, (0., 0., 0.), dict.fromkeys(PAVEMENT, road) | {'water.channel': water})
    road.finalize()
    water.finalize()
    ways = load_ways(survey)
    profile = profile_for(ways, data, origin, road, water)
    print(f'Profile peak lift {profile.crest:.3f} m over the measured wet footprint', flush=True)
    doc, raw = read_glb(mesh)
    node = doc['nodes'][0]
    scale, translation = (np.asarray(node[key]) for key in ('scale', 'translation'))
    parts = doc['meshes'][node['mesh']]['primitives']
    payload = bytearray(raw)
    materials = {row['name']: i for i, row in enumerate(doc['materials'])}
    retired = defaultdict(set)
    touched_ways = set(data['bridges'])
    for bridge in data['bridges'].values():
        touched_ways.update(way for bank in bridge['connectingWays'] for way in bank)
        for part, hit in bridge['packedShell'].items():
            retired[int(part)].update(hit['triangles'])
    roof = SurfaceIndex()
    moved = Counter()
    for i, part in enumerate(parts.copy()):
        name = doc['materials'][part['material']]['name']
        if name not in (*PAVEMENT, *SURFACE_DETAILS) and i not in retired:
            continue
        vertices, ids = mesh_arrays(doc, raw, part, scale, translation)
        keep = np.ones(len(ids), dtype=bool)
        keep[list(retired[i])] = False
        original = vertices[ids[keep]]
        retained, new = move_road(original, profile, origin, roof=name in PAVEMENT) if name in (*PAVEMENT, *SURFACE_DETAILS) else (original, [])
        if name in PAVEMENT:
            roof.add(retained[:, :, :3])
        if len(new):
            roof.add(new[:, :, :3])
            material = dict(doc['materials'][materials['bridge.deck']], extras={'corridorSurface': name})
            section = {'material': len(doc['materials']), 'mode': 4}
            doc['materials'].append(material)
            append_geometry(doc, payload, section, new.reshape(-1, 8), translation, scale, add_accessor)
            parts.append(section)
            moved[name] += len(new)
        if not len(retained):
            parts.remove(part)
        elif retired[i] or retained is not original:
            append_geometry(doc, payload, part, retained.reshape(-1, 8), translation, scale, add_accessor)
    fills = restore_banks(profile, origin, ways, touched_ways - set(data['bridges']), roof)
    for name, faces in fills.items():
        section = {'material': materials[name], 'mode': 4}
        append_geometry(doc, payload, section, faces.reshape(-1, 8), translation, scale, add_accessor)
        parts.append(section)
    roof.finalize()
    grades = regrade_lanes(packet, touched_ways, profile, roof, origin)
    links = connect_road_lanes(packet, ways, tile)
    guides = center_guides(manifest, ways, profile, origin)
    print('Measured grades: ' + ', '.join(f'{name}={g:.2%}' for name, g in grades.items()), flush=True)
    shell, headroom = make_shell(profile, origin, roof, water)
    section = {'material': materials['road.separator'], 'mode': 4}
    append_geometry(doc, payload, section, shell.reshape(-1, 8), translation, scale, add_accessor)
    parts.append(section)
    manifest['tiles'][tile].update(draws=len(parts), triangles=sum(doc['accessors'][p['indices']]['count'] // 3 for p in parts))
    game = output / 'game'
    game.mkdir(parents=True)
    stage_paths(base, game, {tile})
    packed = game / ASSETS
    write_glb(packed / mesh.name, doc, compact_views(doc, payload))
    write_json(packed / f'{tile}.json', packet)
    write_json(packed / 'index.json', manifest)
    write_json(output / 'river-stage.json', {'tile': tile, 'source': data['sourceMeshSHA256'], 'deckLiftMetres': profile.crest,
               'minimumWaterClearanceMetres': headroom, 'retiredShellFaces': sum(map(len, retired.values())),
               'roadRoofFaces': dict(moved), 'restoredApproachFaces': {name: len(faces) for name, faces in fills.items()},
               'laneGrades': grades, 'maximumGrade': max(grades.values()), 'guides': guides, 'roadLinks': links})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    if args.stage.exists():
        parser.error('Use a new preview directory')
    stage(args.game.resolve(), args.evidence, args.survey, args.stage.resolve())


if __name__ == '__main__':
    main()
