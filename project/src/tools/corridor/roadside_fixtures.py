"""Fit street poles to the edges of the packed map's rendered carriageways."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import struct

import numpy as np


ROAD = frozenset(('road.asphalt', 'road.trunk', 'road.busway', 'bridge.deck'))
SUPPORT = frozenset(('ground.sidewalk', 'ground.grass', 'ground.pavement', 'ground.dirt', 'ground.brickPavers'))
OBSTACLE = frozenset(('station.floor', 'station.glass', 'bridge.footdeck', 'road.separator'))
STREET_POLES = frozenset(('signal.parametric', 'utility.pole'))
BIN_SIZE = 12
SEARCH_RADIUS = 24
SEARCH_STEPS = SEARCH_RADIUS * 2
ROAD_CLEARANCE = 0.70
OBSTACLE_CLEARANCE = 0.45
MAX_ROADSIDE_GAP = 3.5

# Give articulated buses room to turn across the intersection near Santa Isabel.
SIGNAL_POSITIONS = {'signal--4_5-osm-13252332858': (-2529.79, 3836.20)}
# Swing this arm over its approach and point the lenses toward oncoming traffic.
SIGNAL_YAWS = {'signal-0_6-osm-14052012953': -2.0068}

# Prefer the smallest displacement, checking up to 24 m from the former pole.
OFFSETS = sorted(((i * .5, j * .5)
                  for i in range(-SEARCH_STEPS, SEARCH_STEPS + 1)
                  for j in range(-SEARCH_STEPS, SEARCH_STEPS + 1)
                  if 0 < i * i + j * j <= SEARCH_STEPS ** 2),
                 key=lambda p: p[0] ** 2 + p[1] ** 2)


def read_glb(file):
    raw = gzip.decompress(file.read_bytes()) if file.suffix == '.gz' else file.read_bytes()
    size = struct.unpack_from('<I', raw, 12)[0]
    return json.loads(raw[20:20 + size]), memoryview(raw)[28 + size:]


def glb_values(doc, binary, index):
    accessor = doc['accessors'][index]
    view = doc['bufferViews'][accessor['bufferView']]
    dtype = np.dtype({5121:'u1', 5123:'<u2', 5125:'<u4', 5126:'<f4'}[accessor['componentType']])
    width = {'SCALAR':1, 'VEC3':3}[accessor['type']]
    start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    return np.ndarray((accessor['count'], width), dtype, binary, start,
                      (view.get('byteStride', width * dtype.itemsize), dtype.itemsize))


def cells(bounds):
    i0, j0, i1, j1 = (math.floor(value / BIN_SIZE) for value in bounds)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            yield i, j


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class SurfaceIndex:
    def __init__(self):
        self.bins = defaultdict(list)

    def add(self, faces):
        flat = faces[:, :, [0, 2]]
        minima, maxima = flat.min(axis=1), flat.max(axis=1)
        for tri, lo, hi in zip(faces, minima, maxima):
            for key in cells((*lo, *hi)):
                self.bins[key].append(tri)

    def finalize(self):
        for key, faces in self.bins.items():
            self.bins[key] = np.asarray(faces, dtype=np.float64)

    def nearby(self, point, radius):
        x, z = point
        selected = [self.bins[key] for key in cells((x - radius, z - radius, x + radius, z + radius)) if key in self.bins]
        return np.concatenate(selected) if selected else np.empty((0, 3, 3))

    def nearest(self, point, radius):
        faces = self.nearby(point, radius)
        if not len(faces):
            return math.inf, None
        flat = faces[:, :, [0, 2]]
        p = np.asarray(point)
        a = flat[:, 0]
        u, v = flat[:, 1] - a, flat[:, 2] - a
        area = cross(u, v)
        valid = np.abs(area) > 1e-8
        denominator = np.where(valid, area, 1)
        w1 = cross(p - a, v) / denominator
        w2 = cross(u, p - a) / denominator
        if np.any(valid & (w1 >= -1e-8) & (w2 >= -1e-8) & (w1 + w2 <= 1 + 1e-8)):
            return 0., p
        edges = np.roll(flat, -1, axis=1) - flat
        squared = (edges * edges).sum(axis=2)
        t = np.clip(((p - flat) * edges).sum(axis=2) / np.where(squared > 0, squared, 1), 0, 1)
        closest = flat + edges * t[..., None]
        dist = ((closest - p) ** 2).sum(axis=2)
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        return math.sqrt(dist[i, j]), closest[i, j]

    def heights(self, point):
        faces = self.nearby(point, 0)
        a, b, c = faces.transpose(1, 0, 2)
        u, v = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]]
        area = cross(u, v)
        valid = np.abs(area) > 1e-8
        area = np.where(valid, area, 1)
        diff = np.asarray(point) - a[:, [0, 2]]
        w1, w2 = cross(diff, v) / area, cross(u, diff) / area
        inside = valid & (w1 >= -1e-8) & (w2 >= -1e-8) & (w1 + w2 <= 1 + 1e-8)
        return (a[:, 1] + w1 * (b[:, 1] - a[:, 1]) + w2 * (c[:, 1] - a[:, 1]))[inside]


def read_surfaces(file, origin, indexes, legacy=False):
    doc, buffer = read_glb(file)
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        if legacy and node.get('extras', {}).get('group') not in ('roads', 'bridges', 'buildings', 'station', 'backdrop'):
            continue
        if 'rotation' in node or 'matrix' in node:
            raise ValueError(f'Unbaked mesh transform in {file}')
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            material = doc['materials'][primitive['material']]['name']
            index = indexes.get(material)
            # Callers querying all vehicle decks also need surfaced spans.
            if index is None and material in ('bridge.deck.asphalt', 'bridge.deck.busway'):
                index = indexes.get('bridge.deck')
            if index is None:
                continue
            points = glb_values(doc, buffer, primitive['attributes']['POSITION'])
            points = points * node.get('scale', [1., 1., 1.]) + node.get('translation', [0., 0., 0.]) + origin
            if 'indices' in primitive:
                faces = points[glb_values(doc, buffer, primitive['indices']).reshape(-1, 3)]
            else:
                faces = points.reshape(-1, 3, 3)
            index.add(faces)


def building_obstacles(tiles, size):
    buildings = SurfaceIndex()
    for tile, packet in tiles.items():
        x, z = (int(value) * size for value in tile.split('_'))
        faces = []
        for record in packet['physics']:
            if record['kind'] != 'building':
                continue
            for polygon in record['footprintParts']:
                a, *ring = [(x + px, 0, z + pz) for px, pz in polygon]
                faces.extend((a, b, c) for b, c in zip(ring, ring[1:]))
        if faces:
            buildings.add(np.asarray(faces))
    buildings.finalize()
    return buildings


def contains_core(x, z, core):
    return core[0] < x < core[1] and core[2] < z < core[3]


def guide_keepout(routes, half_width=2.3):
    protected = SurfaceIndex()
    angles = np.arange(8) * (2 * math.pi / 8)
    circle = np.column_stack((np.cos(angles), np.sin(angles))) * half_width / math.cos(math.pi / 8)
    for route in routes:
        points = np.asarray(route, dtype=float)
        if len(points) < 2:
            continue
        edge = np.diff(points, axis=0)
        span = np.linalg.norm(edge, axis=1)
        offsets = edge[span > 1e-8, ::-1] * [-1, 1] / span[span > 1e-8, None] * half_width
        start, end = points[:-1][span > 1e-8], points[1:][span > 1e-8]
        corners = np.stack((start - offsets, end - offsets, end + offsets, start + offsets), axis=1)
        flat = np.insert(corners, 1, 0., axis=2)
        protected.add(flat[:, [[0, 1, 2], [0, 2, 3]], :].reshape(-1, 3, 3))
        turns = points[:, None] + circle
        centres = np.broadcast_to(points[:, None], turns.shape)
        fans = np.stack((centres, turns, np.roll(turns, 1, axis=1)), axis=2).reshape(-1, 3, 2)
        protected.add(np.insert(fans, 1, 0., axis=2))
    protected.finalize()
    return protected


def fit_corridor(output, tiles, size, core, *, signals_only=False, fixtures=None, protected_routes=()):
    roads, support, obstacles = SurfaceIndex(), SurfaceIndex(), SurfaceIndex()
    road_materials = ROAD | {'road.busway.asphalt', 'road.busway.pavers'} if protected_routes else ROAD
    indexes = {**dict.fromkeys(road_materials, roads), **dict.fromkeys(SUPPORT, support),
               **dict.fromkeys(OBSTACLE, obstacles)}
    for tile in tiles:
        x, z = (int(value) * size for value in tile.split('_'))
        read_surfaces(output / f'{tile}.glb.gz', (x, 0, z), indexes)
    for index in roads, support, obstacles:
        index.finalize()
    buildings = building_obstacles(tiles, size)
    audit = []
    occupied = defaultdict(list)
    protected = guide_keepout(protected_routes) if protected_routes else None
    if signals_only or fixtures is not None:
        for tile, packet in tiles.items():
            x, z = (int(value) * size for value in tile.split('_'))
            for item in packet['placements']:
                retained = (item['asset'] == 'utility.pole' if fixtures is None else
                            item['asset'] in STREET_POLES and item['id'] not in fixtures)
                if retained:
                    lx, _, lz = item['localPosition']
                    wx, wz = x + lx, z + lz
                    occupied[(math.floor(wx / BIN_SIZE), math.floor(wz / BIN_SIZE))].append((wx, wz))
    assets = ('signal.parametric',) if signals_only else ('signal.parametric', 'utility.pole')
    for asset in assets:
        for tile, packet in sorted(tiles.items()):
            x, z = (int(value) * size for value in tile.split('_'))
            physics = {p.get('feature'): p for p in packet['physics']}
            suppressed = set()
            for item in packet['placements']:
                if item['asset'] != asset or (fixtures is not None and item['id'] not in fixtures):
                    continue
                lx, base, lz = item['localPosition']
                old = (x + lx, z + lz)
                before = [old[0], base, old[1]]
                if contains_core(*old, core):
                    # The original map owns this part of the world. The runtime skips these.
                    audit.append(dict(id=item['id'], tile=tile, asset=asset, before=before, status='legacy-covered'))
                    continue
                start_gap, _ = roads.nearest(old, MAX_ROADSIDE_GAP)
                is_signal = asset == 'signal.parametric'

                def site(point):
                    wx, wz = point
                    if not (x + .55 <= wx <= x + size - .55 and z + .55 <= wz <= z + size - .55):
                        return None
                    if contains_core(wx, wz, core):
                        return None
                    if protected is not None and len(protected.heights(point)):
                        return None
                    gap, edge = roads.nearest(point, MAX_ROADSIDE_GAP)
                    if not ROAD_CLEARANCE <= gap <= MAX_ROADSIDE_GAP:
                        return None
                    if any(index.nearest(point, OBSTACLE_CLEARANCE)[0] < OBSTACLE_CLEARANCE for index in (obstacles, buildings)):
                        return None
                    if any(math.dist(point, other) < 1.5
                           for key in cells((wx-1.5, wz-1.5, wx+1.5, wz+1.5)) for other in occupied[key]):
                        return None
                    heights = support.heights(point)
                    heights = heights[abs(heights - base) <= 1.5]
                    if not len(heights):
                        return None
                    return gap, edge, float(max(heights))

                chosen = SIGNAL_POSITIONS.get(item['id'], old)
                result = site(chosen)
                if result is None and chosen != old:
                    chosen = old
                    result = site(chosen)
                if result is None:
                    fallback = None
                    for dx, dz in OFFSETS:
                        point = (round(old[0] + dx, 2), round(old[1] + dz, 2))
                        fit = site(point)
                        if fit is None:
                            continue
                        if fallback is None:
                            fallback = (point, fit)
                        edge = fit[1]
                        yaw = math.atan2(edge[1] - point[1], point[0] - edge[0])
                        if not is_signal or math.cos(yaw - item['yaw']) >= .5:
                            chosen, result = point, fit
                            break
                    if result is None and fallback is not None:
                        chosen, result = fallback
                record = dict(id=item['id'], tile=tile, asset=asset, before=before,
                              oldRoadClearanceM=round(start_gap, 3) if start_gap <= MAX_ROADSIDE_GAP else None)
                if result is None:
                    suppressed.add(item['id'])
                    record['status'] = 'no-clear-roadside-site'
                else:
                    wx, wz = chosen
                    gap, edge, y = result
                    y = base if signals_only and chosen == old else round(y - .02, 2)
                    occupied[(math.floor(wx / BIN_SIZE), math.floor(wz / BIN_SIZE))].append(chosen)
                    local = [round(wx - x, 2), y, round(wz - z, 2)]
                    if chosen != old and is_signal:
                        item['yaw'] = round(math.atan2(edge[1] - wz, wx - edge[0]), 4)
                    item['localPosition'] = local
                    if is_signal and (chosen != old or not signals_only):
                        item['yaw'] = SIGNAL_YAWS.get(item['id'], item['yaw'])
                        collider = physics[item['id']]
                        collider['localCenter'] = [local[0], round(y + collider['halfExtents'][1], 2), local[2]]
                        collider['rotationYXZ'][1] = item['yaw']
                    record.update(status='moved' if chosen != old else 'kept',
                                  after=[wx, y, wz], roadClearanceM=round(gap, 3))
                audit.append(record)
            if suppressed:
                packet['placements'] = [p for p in packet['placements'] if p['id'] not in suppressed]
                packet['physics'] = [p for p in packet['physics'] if p.get('feature') not in suppressed]
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--signals-only', action='store_true')
    parser.add_argument('--fixture', action='append', help='Only fit the named fixture placements')
    parser.add_argument('--protect-bus-guide', action='store_true', help='Keep poles outside the driven guide')
    args = parser.parse_args()
    manifest = json.loads((args.source / 'index.json').read_bytes())
    packets = {tile:json.loads((args.source / spec['data']).read_bytes()) for tile, spec in manifest['tiles'].items()}
    fixtures = set(args.fixture or ()) or None
    if fixtures is not None:
        found = {item['id'] for packet in packets.values() for item in packet['placements']
                 if item['asset'] in STREET_POLES}
        if missing := fixtures.difference(found):
            parser.error('unknown fixture IDs ' + ', '.join(sorted(missing)))
        selected = {tile for tile, packet in packets.items()
                    if any(item['id'] in fixtures for item in packet['placements'])}
        coordinates = {tuple(map(int, tile.split('_'))) for tile in selected}
        vicinity = {(x + dx, z + dz) for x, z in coordinates
                    for dx in (-1, 0, 1) for dz in (-1, 0, 1)}
        packets = {tile: packet for tile, packet in packets.items()
                   if tuple(map(int, tile.split('_'))) in vicinity}
    guides = (manifest['route'], manifest['reverseRoute']) if args.protect_bus_guide else ()
    report = fit_corridor(args.source, packets, manifest['tileSize'], (-280, 240, -815, 800),
                          signals_only=args.signals_only, fixtures=fixtures, protected_routes=guides)
    args.output.mkdir(parents=True, exist_ok=True)
    for tile, packet in packets.items():
        (args.output / f'{tile}.json').write_text(json.dumps(packet, separators=(',', ':'), ensure_ascii=False) + '\n')
    args.audit.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    for asset in STREET_POLES:
        rows = [r for r in report if r['asset'] == asset]
        print(asset, Counter(r['status'] for r in rows), sum(r.get('oldRoadClearanceM') == 0 for r in rows), 'in road')
