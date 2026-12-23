"""Stage smooth canopies using identifiable original tree prop faces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import json
from math import cos, radians
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import compact_views
from pack_tiles import add_accessor, write_glb
from roadside_fixtures import SurfaceIndex
from route_grade import ground_at


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from audit.glb_mesh import ARITIES, COMPONENTS, buffer_rows, read_accessor, read_glb, scene_triangles
from src.prep.corridor.tree_geometry import build_tree_crown


CORRIDOR = Path('build/assets/corridor')
CROWN_MATERIAL = 'ground.grass'
TRUNK_MATERIAL = 'ground.dirt'
FOLIAGE_MATERIAL = 'tree.leaves'
BRIDGE_MATERIALS = {'bridge.deck', 'bridge.footdeck', 'station.floor', 'station.steel'}
CROWN_FACES = 240
TRUNK_FACES = 10
LANE_WIDTH = {'bus-lane': 3.8, 'traffic-lane': 3.4}
PAVED_CAMERA_SURFACES = {'bridge.deck', 'road.asphalt', 'road.busway', 'road.busway.asphalt', 'road.trunk'}


@dataclass(frozen=True)
class SourceTree:
    prop: str
    index: int
    root: np.ndarray
    top: np.ndarray
    bounds: np.ndarray
    trunk_faces: np.ndarray
    crown_faces: np.ndarray


@dataclass(frozen=True)
class TileGeometry:
    bridge: np.ndarray
    water: np.ndarray
    pavement: np.ndarray


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _trunk_ring_center(faces, *, top=False):
    points = faces.reshape(-1, 3)
    y = points[:, 1].max() if top else points[:, 1].min()
    points = np.unique(points[np.isclose(points[:, 1], y, rtol=0, atol=.0001)], axis=0)
    if len(points) != 5:
        raise ValueError('tree trunk must have five distinct vertices in each ring')
    return points.mean(axis=0)


def source_trees(handoff_dir):
    role_props = [entry for entry in _json(handoff_dir / 'handoff.json')['geometry'] if entry['role'] == 'prop']
    for prop in role_props:
        path = handoff_dir / prop['file']
        draws = defaultdict(list)
        for draw in scene_triangles(path):
            draws[draw.material].append(draw.faces)
        # Only the original prop writer's isolated tree batches qualify. Its
        # material buffers have the same insertion order and a fixed face count.
        if set(draws) != {CROWN_MATERIAL, TRUNK_MATERIAL} or any(len(parts) != 1 for parts in draws.values()):
            continue
        crowns, trunks = draws[CROWN_MATERIAL][0], draws[TRUNK_MATERIAL][0]
        count = len(trunks) // TRUNK_FACES
        if count * TRUNK_FACES != len(trunks) or count * CROWN_FACES != len(crowns):
            continue
        for index, (crown, trunk) in enumerate(zip(crowns.reshape(-1, CROWN_FACES, 3, 3),
                                                   trunks.reshape(-1, TRUNK_FACES, 3, 3))):
            # The crown consists of three closed 42-vertex components. The
            # trunk is two open five-vertex rings. Reject unexpected layouts.
            if any(len(np.unique(lobe.reshape(-1, 3), axis=0)) != 42 for lobe in crown.reshape(3, 80, 3, 3)):
                continue
            try:
                root, top = _trunk_ring_center(trunk), _trunk_ring_center(trunk, top=True)
            except ValueError:
                continue
            if top[1] - root[1] < 2 or np.linalg.norm((top - root)[[0, 2]]) > .01:
                continue
            yield SourceTree(path.name, index, root, top, np.array([crown.min(axis=(0, 1)), crown.max(axis=(0, 1))]),
                             trunk, crown)


def face_key(face):
    """The shipped tile stores authoring positions on a centimetre grid."""
    return tuple(sorted(map(tuple, np.rint(face * 100).astype(np.int32))))


def _osm_nodes(path, frame, origin):
    lon0, lat0 = frame['datum']
    lon_metres = frame['longitudeMetersAtEquator'] * cos(radians(lat0))
    lat_metres = frame['latitudeMetersPerDegree']
    return [(node.get('id'), (float(node.get('lon')) - lon0) * lon_metres - origin[0],
             (lat0 - float(node.get('lat'))) * lat_metres - origin[2])
            for node in ET.parse(path).getroot().findall('node')
            if any(tag.get('k') == 'natural' and tag.get('v') == 'tree' for tag in node.findall('tag'))]


def _root_in_water(root, faces):
    if len(faces) == 0:
        return False
    flat = faces[:, :, [0, 2]]
    point = root[[0, 2]]
    delta = point - flat
    edges = np.roll(flat, -1, axis=1) - flat
    cross = edges[:, :, 0] * delta[:, :, 1] - edges[:, :, 1] * delta[:, :, 0]
    area = np.abs(np.sum(cross, axis=1))
    return bool(np.any((area > 1e-8) & (np.all(cross >= 0, axis=1) | np.all(cross <= 0, axis=1))))


def triangle_hits_box(triangles, low, high):
    """Test a canopy's conservative envelope against actual bridge triangles."""
    if len(triangles) == 0:
        return False
    center, radius = (low + high) / 2, (high - low) / 2
    centered = triangles - center
    edges = np.roll(centered, -1, axis=1) - centered
    bases = np.eye(3)
    normal = np.cross(edges[:, 0], edges[:, 1])[:, None, :]
    edge_axes = np.cross(edges[:, :, None, :], bases[None, None, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate((np.broadcast_to(bases, edges.shape), normal, edge_axes), axis=1)
    projections = np.einsum('tvc,tac->tav', centered, axes)
    support = np.abs(axes) @ radius
    separate = (projections.min(axis=2) > support) | (projections.max(axis=2) < -support)
    return bool(np.any(~np.any(separate, axis=1)))


@lru_cache(maxsize=12)
def _surfaces(mesh):
    bridge, water, pavement = [], [], []
    for draw in scene_triangles(mesh):
        if draw.material in BRIDGE_MATERIALS:
            bridge.append(draw.faces)
        if draw.material == 'water.channel':
            water.append(draw.faces)
        if draw.material in PAVED_CAMERA_SURFACES:
            pavement.append(draw.faces)
    return TileGeometry(*(np.concatenate(faces) if faces else np.empty((0, 3, 3))
                          for faces in (bridge, water, pavement)))


class CanopyClearance:
    def __init__(self, corridor, manifest, tile_origin):
        size = manifest['tileSize']
        bridge_surfaces, water_surfaces, lane_segments, widths = [], [], [], []
        for tile, spec in manifest['tiles'].items():
            x, z = (int(token) * size for token in tile.split('_'))
            delta = np.array([x, 0, z]) - tile_origin
            if max(abs(delta[0]), abs(delta[2])) > size:
                continue
            surfaces = _surfaces(corridor / spec['mesh'])
            bridge_surfaces.append(surfaces.bridge + delta)
            water_surfaces.append(surfaces.water + delta)
            packet = _json(corridor / spec['data'])
            port_widths = {port['id']: port['width'] for port in packet['ports']}
            for lane in packet['lanes']:
                if lane['kind'] not in LANE_WIDTH:
                    continue
                points = np.asarray(lane['localCenterline']) + delta
                port_width = max((port_widths[port] for port in lane['ports'] if port in port_widths),
                                 default=LANE_WIDTH[lane['kind']])
                for a, b in zip(points, points[1:]):
                    if np.linalg.norm((b - a)[[0, 2]]) > .001:
                        lane_segments.append((a, b))
                        widths.append(port_width / 2)

        self.bridges = np.concatenate(bridge_surfaces)
        self.bridge_low = self.bridges.min(axis=1)
        self.bridge_high = self.bridges.max(axis=1)
        self.water = np.concatenate(water_surfaces)
        segments = np.asarray(lane_segments).reshape(-1, 2, 3)
        self.lane_low, self.lane_high = segments.min(axis=1), segments.max(axis=1)
        self.widths = np.asarray(widths)
        self.lane_axis = segments[:, 1, :][:, [0, 2]] - segments[:, 0, :][:, [0, 2]]
        self.lane_length = np.linalg.norm(self.lane_axis, axis=1)
        self.lane_axis /= self.lane_length[:, None]
        self.lane_side = self.lane_axis[:, [1, 0]] * [-1, 1]
        self.lane_start = segments[:, 0, :][:, [0, 2]]

    def obstruction(self, root, positions):
        if _root_in_water(root, self.water):
            return 'mapped water at trunk'
        low, high = positions.min(axis=0) - .02, positions.max(axis=0) + .02
        near = np.all(self.bridge_high >= low, axis=1) & np.all(self.bridge_low <= high, axis=1)
        if triangle_hits_box(self.bridges[near], low, high):
            return 'bridge or station clearance'

        plan = [0, 2]
        width = self.widths[:, None]
        near = np.all(self.lane_high[:, plan] + width >= low[plan], axis=1)
        near &= np.all(self.lane_low[:, plan] - width <= high[plan], axis=1)
        near &= (self.lane_high[:, 1] + 4.5 >= low[1]) & (self.lane_low[:, 1] <= high[1])
        if np.any(near):
            center, radius = (low[plan] + high[plan]) / 2, (high[plan] - low[plan]) / 2
            offset = center - self.lane_start[near]
            forward, side = self.lane_axis[near], self.lane_side[near]
            along = np.sum(offset * forward, axis=1)
            extent = np.abs(forward) @ radius
            over = (along + extent >= 0) & (along - extent <= self.lane_length[near])
            over &= np.abs(np.sum(offset * side, axis=1)) <= np.abs(side) @ radius + self.widths[near]
            if np.any(over):
                return 'lane swept envelope'
        return None


def _float_accessor(doc, payload, data, *, bounds=False):
    data = np.ascontiguousarray(data, dtype=np.float32)
    limits = [data.min(axis=0).tolist(), data.max(axis=0).tolist()] if bounds else None
    return add_accessor(doc, payload, data, 5126, len(data), 'VEC3', 34962, limits)


def _indices(doc, payload, data):
    data = np.asarray(data, dtype=np.uint16 if data.max() <= 65535 else np.uint32)
    return add_accessor(doc, payload, data, 5123 if data.itemsize == 2 else 5125, data.size, 'SCALAR', 34963)


def _retain_mesh_faces(doc, source, payload, part, indices):
    vertices, remapped = np.unique(indices.reshape(-1), return_inverse=True)
    attributes = {}
    for name, old_index in part['attributes'].items():
        old = doc['accessors'][old_index]
        kind, component = old['type'], old['componentType']
        dtype = np.dtype(COMPONENTS[component])
        arity = ARITIES[kind]
        raw = buffer_rows(doc, source, old['bufferView'], old.get('byteOffset', 0), old['count'], arity, dtype)
        rows = raw[vertices]
        width = arity * dtype.itemsize
        stride = width + (-width % 4)
        packed = np.zeros((len(rows), stride), dtype=np.uint8)
        packed[:, :width] = rows.view(np.uint8).reshape(-1, width)
        limits = [rows.min(axis=0).tolist(), rows.max(axis=0).tolist()] if 'min' in old else None
        attributes[name] = add_accessor(doc, payload, packed, component, len(rows), kind, 34962, limits,
                                        byte_stride=stride if stride != width else None,
                                        normalized=old.get('normalized', False))
    part['attributes'] = attributes
    part['indices'] = _indices(doc, payload, remapped)


def replace_canopies(source_mesh, destination, trees, osm_nodes, clearance, *, roadside_pruning=False):
    if source_mesh.resolve() == destination.resolve():
        raise ValueError('the scenery replay requires a mesh in a separate stage')
    doc, binary = read_glb(source_mesh)
    node, = doc['nodes']
    translation = np.asarray(node['translation'])
    scale = np.asarray(node['scale'])
    if np.ptp(scale) != 0:
        raise ValueError('the scenery replay requires a uniform tile mesh scale')
    parts = doc['meshes'][node['mesh']]['primitives']
    original_draw_count = len(parts)
    index_arrays = []
    original = {CROWN_MATERIAL: defaultdict(list), TRUNK_MATERIAL: defaultdict(list)}
    for part_number, part in enumerate(parts):
        points = read_accessor(doc, binary, part['attributes']['POSITION']) * scale + translation
        indices = read_accessor(doc, binary, part['indices']).reshape(-1, 3)
        index_arrays.append(indices)
        material = doc['materials'][part['material']]['name']
        if material in original:
            for i, face in enumerate(points[indices]):
                original[material][face_key(face)].append((part_number, i))

    used = set()
    crowns = []
    records = []
    for tree in trees:
        record = {'prop': tree.prop, 'ordinal': tree.index, 'root': tree.root.round(3).tolist()}
        osm_node = next((node for node, x, z in osm_nodes
                         if np.linalg.norm(tree.root[[0, 2]] - [x, z]) < .02), None)
        if osm_node:
            record['osmTreeNode'] = osm_node
        records.append(record)
        lookups = [original[CROWN_MATERIAL][face_key(face)] for face in tree.crown_faces]
        trunk = [original[TRUNK_MATERIAL][face_key(face)] for face in tree.trunk_faces]
        matches = {hits[0] for hits in lookups if len(hits) == 1}
        trunk_count = sum(len(hits) == 1 for hits in trunk)
        record.update(crownFacesMatched=len(matches), trunkFacesMatched=trunk_count)
        if len(matches) != CROWN_FACES or trunk_count != TRUNK_FACES or (matches & used):
            record['result'] = 'retained, incomplete match to original tree'
            continue
        for spread in (1., .9, .8, .7, .6):
            crown = build_tree_crown(tree.root, tree.top, tree.bounds,
                                     osm_node or f'{tree.root[0]:.3f},{tree.root[2]:.3f}', spread=spread)
            obstruction = clearance.obstruction(tree.root, crown.positions)
            if obstruction is None:
                break
        if roadside_pruning and osm_node and obstruction == 'lane swept envelope':
            low, high = tree.bounds
            # Keep the trunk tip inside the crown as its lower edge is lifted
            # away from the lane. The original surveyed tree bounds cap growth.
            maximum_lift = tree.top[1] - low[1] - .05
            for lift in np.arange(0., maximum_lift, .1):
                pruned = np.array([low + [0., lift, 0.], high])
                for spread in (.8, .7, .6, .55):
                    crown = build_tree_crown(tree.root, tree.top, pruned, osm_node, spread=spread)
                    obstruction = clearance.obstruction(tree.root, crown.positions)
                    if obstruction is None:
                        break
                if obstruction is None:
                    record['lowerCrownLiftMetres'] = round(float(lift), 2)
                    break
        if obstruction is not None:
            record['result'] = f'retained, {obstruction}'
            continue
        used.update(matches)
        crowns.append(crown)
        record.update(result='replaced', spread=spread)

    if not crowns:
        return records, 0, 0

    data = bytearray(binary)
    for part_number, part in enumerate(tuple(parts)):
        cut = [i for p, i in used if p == part_number]
        if cut:
            active = np.ones(len(index_arrays[part_number]), dtype=bool)
            active[cut] = False
            if active.any():
                _retain_mesh_faces(doc, binary, data, part, index_arrays[part_number][active])
            else:
                parts.remove(part)

    sample_points = (np.concatenate([crown.positions for crown in crowns]) - translation) / scale
    offsets = np.cumsum([0] + [len(crown.positions) for crown in crowns[:-1]])
    sample_indices = np.concatenate([crown.triangles + offset for crown, offset in zip(crowns, offsets)])
    new_material = len(doc['materials'])
    doc['materials'].append({'name': FOLIAGE_MATERIAL,
                             'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1],
                                                      'metallicFactor': 0, 'roughnessFactor': 1}})
    parts.append({'mode': 4, 'material': new_material, 'indices': _indices(doc, data, sample_indices),
                  'attributes': {'POSITION': _float_accessor(doc, data, sample_points, bounds=True),
                                 'NORMAL': _float_accessor(doc, data, np.concatenate([c.normals for c in crowns])),
                                 'COLOR_0': _float_accessor(doc, data, np.concatenate([c.colors for c in crowns]))}})
    write_glb(destination, doc, compact_views(doc, data))
    return records, len(sample_indices) - len(used), len(parts) - original_draw_count


def _camera(tile, origin, packet, pavement_faces, manifest, records):
    trees = np.asarray([row['root'] for row in records if row['result'] == 'replaced'])
    if trees.size == 0:
        return None
    lanes = [np.asarray(lane['localCenterline']) for lane in packet['lanes'] if lane['kind'] in LANE_WIDTH]
    if not lanes:
        return None
    segments = np.concatenate([np.stack((lane[:-1], lane[1:]), axis=1) for lane in lanes])
    delta = segments[:, 1, :] - segments[:, 0, :]
    lengths = np.linalg.norm(delta[:, [0, 2]], axis=1)
    useful = lengths > .5
    if not useful.any():
        return None
    starts = segments[useful, 0, :]
    delta, lengths = delta[useful], lengths[useful]
    n = np.maximum(1, np.ceil(lengths / 9).astype(int))
    points = np.concatenate([a + (np.arange(count)[:, None] + .5) * diff / count
                             for a, diff, count in zip(starts, delta, n)])
    directions = np.repeat(delta[:, [0, 2]] / lengths[:, None], n, axis=0)
    # Foliage should be clearly visible ahead, while the camera remains on a
    # rendered lane and retains the driver-facing orientation of that lane.
    offset = trees[None, :, [0, 2]] - points[:, None, [0, 2]]
    distances = np.maximum(np.linalg.norm(offset, axis=2), .1)
    forward = (offset * directions[:, None, :]).sum(axis=2) / distances
    visible = (distances >= 12) & (distances <= 45) & (forward >= .78) & (forward <= .97)
    weights = np.where(visible, np.exp(-((distances - 24) / 18) ** 2), 0.)
    score = weights.sum(axis=1)
    # An isolated roadside tree can be closer or directly ahead. Keep it a
    # valid witness if there is no well-framed cluster.
    fallback = np.where((distances >= 7) & (forward >= .57), 1 / distances, 0.).max(axis=1)
    pavement = SurfaceIndex()
    pavement.add(pavement_faces)
    pavement.finalize()
    size, step = manifest['tileSize'], manifest['groundStep']
    for i in np.argsort(-(score + .1 * fallback), kind='stable')[:120]:
        point = points[i]
        h = pavement.heights(point[[0, 2]])
        if not len(h):
            continue
        y = float(min(h, key=lambda value: abs(value - point[1])))
        if abs(y - point[1]) > .8 or fallback[i] == 0:
            continue
        u, v = directions[i]
        x, _, z = point + origin
        drone_x = float(x - 9 * u + 6 * v)
        drone_z = float(z - 9 * v - 6 * u)
        drone_ground = ground_at({tile: packet}, size, step, drone_x, drone_z)
        if drone_ground is None:
            drone_x, drone_z = float(x), float(z)
            drone_ground = ground_at({tile: packet}, size, step, drone_x, drone_z)
        if drone_ground is None:
            continue
        nearby = visible[i]
        focus = offset[i, nearby].mean(axis=0) if nearby.any() else offset[i, int(fallback_for_tree(forward[i], distances[i]))]
        norm = np.linalg.norm(focus)
        gaze = np.array([u, v]) * .72 + focus / norm * .28
        return {'tile': tile, 'p': [float(x), float(z)], 'fwd': [float(u), float(v)], 'y': y,
                'source': 'rendered lane pavement near remodeled canopies', 'visibleCanopyCount': int(nearby.sum()),
                'shots': {'driver': {'pos': [float(x), y + 3.8, float(z)],
                                     'target': [float(x + gaze[0] * 25), y + 1.5, float(z + gaze[1] * 25)], 'fov': 64},
                          'drone': {'pos': [drone_x, float(drone_ground) + 23, drone_z],
                                    'target': [float(x + gaze[0] * 20), y + 2, float(z + gaze[1] * 20)], 'fov': 64}}}
    return None


def fallback_for_tree(alignment, distance):
    return np.argmax(np.where((distance >= 7) & (alignment >= .57), 1 / distance, 0.))


def _stage_tile(tile, *, source, site, handoffs, osm, manifest, frame, stage, write_cameras):
    size = manifest['tileSize']
    x, z = (int(token) * size for token in tile.split('_'))
    origin = np.array([x, 0, z])
    source_survey = osm / f'candelaria_{tile}.osm'
    trees = list(source_trees(handoffs / tile))
    osm_nodes = _osm_nodes(source_survey, frame, origin)
    clearance = CanopyClearance(source, manifest, origin)
    spec = manifest['tiles'][tile]
    records, delta, draws = replace_canopies(source / spec['mesh'], site / CORRIDOR / spec['mesh'], trees,
                                             osm_nodes, clearance)
    replaced = sum(entry['result'] == 'replaced' for entry in records)
    report = {'tile': tile, 'sourceSurvey': str(source_survey), 'sourceHandoff': str(handoffs / tile / 'handoff.json'),
              'originalTreeFootprints': len(trees), 'resultingTreeFootprints': len(trees),
              'trunkFacesReplaced': 0, 'crownsReplaced': replaced, 'originalCrownsRetained': len(trees) - replaced,
              'lawnFacesReplaced': 0, 'triangleDelta': delta, 'drawDelta': draws,
              'outcomes': Counter(entry['result'] for entry in records), 'trees': records}
    filename = 'trees.json' if not write_cameras else f'trees-{tile}.json'
    (stage / filename).write_text(json.dumps(report, indent=2) + '\n')
    camera = None
    if write_cameras and replaced:
        camera = _camera(tile, origin, _json(source / spec['data']), _surfaces(source / spec['mesh']).pavement,
                         manifest, records)
    summary = {k: v for k, v in report.items() if k != 'trees'}
    return tile, summary, camera


def stage_tree_previews(game, handoffs, osm, stage, *, tile=None, jobs=1):
    source = game / CORRIDOR
    manifest = _json(source / 'index.json')
    frame = _json(ROOT / 'src/prep/corridor/contract.json')['frame']
    tiles = [tile] if tile else sorted(manifest['tiles'])
    if any(key not in manifest['tiles'] for key in tiles):
        raise ValueError('a requested tree preview tile is absent from the source game')
    stage.mkdir(parents=True, exist_ok=False)
    site = stage / 'game'
    shutil.copytree(game, site)
    patch = partial(_stage_tile, source=source, site=site, handoffs=handoffs, osm=osm, manifest=manifest,
                    frame=frame, stage=stage, write_cameras=tile is None)
    if jobs == 1:
        results = list(map(patch, tiles))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(patch, tiles))

    cameras, summaries = {}, {}
    for key, summary, camera in results:
        spec = manifest['tiles'][key]
        spec['triangles'] += summary['triangleDelta']
        spec['draws'] += summary['drawDelta']
        summaries[key] = summary
        if camera:
            cameras[key] = {'cameras': [[0, camera]]}
        print(f'{key}: {summary["crownsReplaced"]}/{summary["originalTreeFootprints"]} canopies replaced', flush=True)
    (site / CORRIDOR / 'index.json').write_text(json.dumps(manifest, separators=(',', ':')))
    if tile is None:
        (stage / 'trees-summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
        (stage / 'cameras.json').write_text(json.dumps(cameras, indent=2) + '\n')
        missing = [key for key, summary in summaries.items() if summary['crownsReplaced'] and key not in cameras]
        if missing:
            print(f'Tiles awaiting a camera review position: {", ".join(missing)}', flush=True)
    print(f'Playable preview at {site}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--game', type=Path, default=ROOT / 'game')
    parser.add_argument('--handoffs', type=Path, default=ROOT / 'src/prep/corridor/tiles')
    parser.add_argument('--osm', type=Path, default=ROOT / 'osm')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--tile')
    selection.add_argument('--all-tiles', action='store_true')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    stage_tree_previews(args.game, args.handoffs, args.osm, args.stage, tile=args.tile, jobs=args.jobs)


if __name__ == '__main__':
    main()
