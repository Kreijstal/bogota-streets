"""Install surveyed urban signs and markings from the 2024 Colombian manual."""
from argparse import ArgumentParser
from collections import defaultdict
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from clean_mesh import packed_array
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at
from standards import load_registry


WHITE, YELLOW = 'road.paint.white', 'road.paint.yellow'
BLACK, RED, METAL = 'sign.black', 'sign.red', 'sign.galvanized'
BIKE_ASPHALT = 'road.cycleway'
REGISTRY = load_registry()
SIGNAGE_PROFILES = (
    'road-marking-colors', 'regulatory-sign-colors', 'longitudinal-line-widths',
    'longitudinal-dash-pattern-50', 'stop-line', 'segregated-two-way-cycleway-markings',
    'urban-sign-placement', 'round-sign-support', 'sr-01-urban', 'sr-30-up-to-50',
)
PROFILES = {name: REGISTRY['profiles'][name]['values'] for name in SIGNAGE_PROFILES}
MARKING_COLORS = PROFILES['road-marking-colors']
FACE_COLORS = PROFILES['regulatory-sign-colors']
COLORS = {WHITE: bytes.fromhex(MARKING_COLORS['white'][1:]),
          YELLOW: bytes.fromhex(MARKING_COLORS['yellow'][1:]),
          BLACK: bytes.fromhex(FACE_COLORS['black'][1:]),
          RED: bytes.fromhex(FACE_COLORS['red'][1:]),
          METAL: (154, 160, 164), BIKE_ASPHALT: (209, 207, 204)}
LINE_WIDTHS = PROFILES['longitudinal-line-widths']
SIGN_PLACEMENT = PROFILES['urban-sign-placement']
STOP_SIGN = PROFILES['sr-01-urban']
SPEED_SIGN = PROFILES['sr-30-up-to-50']
PAVED_ROADS = {'road.asphalt', 'road.trunk'}
WALKWAYS = {'ground.sidewalk', 'ground.brickPavers'}
PLAN = [0, 2]

# Proportions of the annex's Series B and C legends. Coordinates are normalized
# glyph centerlines, with separate strokes for the crossbars and diagonals.
GLYPHS = {
    'P': [[(.11, 0), (.11, 1), (.57, 1), (.77, .92), (.84, .75), (.76, .59), (.58, .51), (.11, .51)]],
    'A': [[(.05, 0), (.48, 1), (.95, 0)], [(.25, .34), (.75, .34)]],
    'R': [[(.1, 0), (.1, 1), (.56, 1), (.78, .92), (.85, .75), (.76, .58), (.58, .5), (.1, .5)],
          [(.5, .5), (.91, 0)]],
    'E': [[(.83, 1), (.12, 1), (.12, 0), (.84, 0)], [(.12, .53), (.72, .53)]],
    '3': [[(.15, .86), (.28, .96), (.55, 1), (.77, .89), (.85, .73), (.76, .58), (.56, .51),
           (.76, .45), (.87, .28), (.8, .12), (.63, .02), (.36, 0), (.15, .08)]],
    '0': [[(.47, 0), (.25, .04), (.12, .16), (.065, .32), (.065, .68), (.12, .84), (.25, .96), (.47, 1),
           (.69, .96), (.82, .84), (.875, .68), (.875, .32), (.82, .16), (.69, .04), (.47, 0)]],
}


def linear(rgb):
    return [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
            for v in (c / 255 for c in rgb)]


def normal2(direction):
    return np.array([-direction[1], direction[0]])


def unit(direction):
    return direction / np.linalg.norm(direction)


class Paint:
    def __init__(self):
        self.parts = defaultdict(list)

    def triangle(self, material, a, b, c):
        points = np.array([a, b, c])
        n = np.cross(points[1] - points[0], points[2] - points[0])
        length = np.linalg.norm(n)
        if length > 1e-8:
            self.parts[material].append(np.column_stack((points, np.tile(n / length, (3, 1)), points[:, PLAN])))

    def quad(self, material, a, b, c, d):
        self.triangle(material, a, b, c)
        self.triangle(material, a, c, d)

    def ribbon(self, material, a, b, width, surface):
        right = normal2(unit(b - a)) * (width / 2)
        points = [a - right, a + right, b + right, b - right]
        heights = [surface(p) for p in points]
        middle = surface((a + b) / 2)
        if middle is None or any(y is None or abs(y - middle) > .20 for y in heights):
            return False
        self.quad(material, *[(p[0], y + .006, p[1]) for p, y in zip(points, heights)])
        return True

    def sign(self, point, base, forward, legend):
        # Figure 2-5, Series B SR-01 and Series C SR-30 (up to 50 km/h).
        is_stop = legend == 'PARE'
        half_panel = (STOP_SIGN['panelWidthM'] if is_stop else SPEED_SIGN['panelDiameterM']) / 2
        turn = math.radians(SIGN_PLACEMENT['faceAngleToRoadDeg'] - 90)
        face = -forward * math.cos(turn) - normal2(forward) * math.sin(turn)
        right = -normal2(face)
        # Leave 5 cm above the minimum panel clearance on the uneven sidewalk.
        center_y = base + round(SIGN_PLACEMENT['minimumPanelBottomM'] + .05 + half_panel, 9)

        def board(x, y, depth):
            # Mount the sign on the approach side of the round support.
            p = point + right * x + face * (.038 + depth)
            return (p[0], center_y + y, p[1])

        def ring(radius, sides):
            angle = (np.arange(sides) + (.5 if sides == 8 else 0)) * (2 * math.pi / sides)
            return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))

        def disk(material, radius, sides, depth, reverse=False):
            rim = ring(radius, sides)
            if reverse:
                rim = rim[::-1]
            for a, b in zip(rim, np.roll(rim, -1, axis=0)):
                self.triangle(material, board(0, 0, depth), board(*a, depth), board(*b, depth))

        sides = 8 if is_stop else 48
        outer = half_panel / math.cos(math.pi / 8) if is_stop else half_panel
        disk(METAL, outer, sides, -.010, reverse=True)
        rim = ring(outer, sides)
        for a, b in zip(rim, np.roll(rim, -1, axis=0)):
            self.quad(METAL, board(*a, -.010), board(*b, -.010), board(*b, .010), board(*a, .010))
        if is_stop:
            disk(RED, outer, sides, .010)
            disk(WHITE, outer - .010, sides, .011)
            disk(RED, outer - .023, sides, .012)
            self.legend(legend, .386, .16, .025, WHITE, lambda x, y: board(x, y, .013))
        else:
            disk(WHITE, outer, sides, .010)
            disk(RED, .276, sides, .011)
            disk(WHITE, .216, sides, .012)
            self.legend(legend, .312, .264, .041, BLACK, lambda x, y: board(x, y, .013))

        # Rolled galvanized pole with a closed top below the sign's rim.
        support = PROFILES['round-sign-support']
        posts = ring(support['insideDiameterM'] / 2 + support['wallThicknessM'], 12) + point
        top = center_y + .19
        for a, b in zip(posts, np.roll(posts, -1, axis=0)):
            self.quad(WHITE, (b[0], base - .03, b[1]), (a[0], base - .03, a[1]),
                      (a[0], top, a[1]), (b[0], top, b[1]))
            self.triangle(WHITE, (point[0], top, point[1]), (b[0], top, b[1]), (a[0], top, a[1]))

    def legend(self, text, width, height, stroke, material, to_world):
        for i, char in enumerate(text):
            spacing = width / len(text)
            for path in GLYPHS[char]:
                points = [np.array([-width / 2 + i * spacing + spacing * (.08 + .84 * x),
                                    (height - stroke) * (y - .5)]) for x, y in path]
                for a, b in zip(points, points[1:]):
                    n = normal2(unit(b - a)) * stroke / 2
                    self.quad(material, to_world(*(a - n)), to_world(*(b - n)),
                              to_world(*(b + n)), to_world(*(a + n)))
                for point in points:
                    angles = np.arange(10) * math.tau / 10
                    circle = point + stroke / 2 * np.column_stack((np.cos(angles), np.sin(angles)))
                    for a, b in zip(circle, np.roll(circle, -1, axis=0)):
                        self.triangle(material, to_world(*point), to_world(*a), to_world(*b))


def cycle_symbols(paint, points, surface, distance, station, direction):
    """Add the 0.80 × 1.20 m bicycle and its forward arrow per Figure 3-27."""
    center, forward = position_at(points, distance, station)
    forward *= direction
    right = normal2(forward)
    center += right * .64
    pending = Paint()

    def point(x, y):
        where = center + right * x + forward * y
        level = surface(where)
        if level is None:
            raise ValueError('uncovered cycle symbol')
        return (where[0], level + .006, where[1])

    try:
        # Stretch the wheel silhouettes along the direction of travel.
        angle = np.arange(24) * math.tau / 24
        for x in (-.232, .232):
            outside = np.column_stack((x + .168 * np.cos(angle), -.266 + .334 * np.sin(angle)))
            inside = np.column_stack((x + .127 * np.cos(angle), -.266 + .293 * np.sin(angle)))
            for i in range(len(angle)):
                j = (i + 1) % len(angle)
                pending.quad(WHITE, point(*outside[i]), point(*outside[j]),
                             point(*inside[j]), point(*inside[i]))
        for a, b in (
            ((-.23, -.28), (-.12, .51)), ((-.12, .51), (-.07, .58)),
            ((-.15, .32), (.12, .32)), ((-.16, .15), (.035, -.22)), ((.035, -.22), (.13, .40)),
            ((.13, .40), (.232, -.266)), ((.08, .42), (.20, .42)), ((.035, -.22), (.22, -.22)),
        ):
            a, b = np.array(a), np.array(b)
            n = normal2(unit(b - a)) * .019
            pending.quad(WHITE, point(*(a - n)), point(*(b - n)), point(*(b + n)), point(*(a + n)))
        pending.quad(WHITE, point(-.045, 1.0), point(.045, 1.0),
                     point(.045, 1.66), point(-.045, 1.66))
        pending.triangle(WHITE, point(-.16, 1.56), point(.16, 1.56), point(0., 2.0))
    except ValueError:
        return False

    paint.parts[WHITE].extend(pending.parts[WHITE])
    return True


def tags(element):
    return {tag.get('k'): tag.get('v') for tag in element.findall('tag')}


def path_data(points):
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    return delta, lengths, np.r_[0., np.cumsum(lengths)]


def position_at(points, distances, s):
    i = max(0, min(len(distances) - 2, np.searchsorted(distances, s, side='right') - 1))
    a, b = points[i:i + 2]
    return a + (b - a) * (s - distances[i]) / (distances[i + 1] - distances[i]), unit(b - a)


def projection(point, points):
    delta, lengths, distance = path_data(points)
    weights = np.clip(np.sum((point - points[:-1]) * delta, axis=1) / lengths**2, 0., 1.)
    near = points[:-1] + weights[:, None] * delta
    gaps = np.linalg.norm(near - point, axis=1)
    i = gaps.argmin()
    return distance[i] + weights[i] * lengths[i], near[i], delta[i] / lengths[i], gaps[i]


def paint_line(paint, points, surface, material, width, offset, start, end, pattern=None):
    _, _, distance = path_data(points)
    if pattern:
        painted, gap = pattern
        intervals = [(s, min(s + painted, end)) for s in np.arange(start, end, painted + gap)]
    else:
        intervals = [(start, end)]
    count = 0
    for first, last in intervals:
        steps = sorted(set([first, last, *distance[(distance > first) & (distance < last)],
                            *np.arange(first + 1.2, last, 1.2)]))
        line = []
        for s in steps:
            point, heading = position_at(points, distance, s)
            # Sample both sides of a vertex to share the same paint edge at a bend.
            before = position_at(points, distance, max(0., s - .025))[1]
            after = position_at(points, distance, min(distance[-1], s + .025))[1]
            right = normal2(unit(before + after)) if np.linalg.norm(before + after) > .1 else normal2(heading)
            line.append(point + offset * right)
        for a, b in zip(line, line[1:]):
            if np.linalg.norm(b - a) > .025:
                count += paint.ribbon(material, a, b, width, surface)
    return count


def apply_signage(path, packet, tile, size, step, osm, survey, project, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('colombianSignage'):
        raise ValueError(f'{path} already contains the surveyed signage. Start from the unmodified tile.')
    node = doc['nodes'][0]
    origin, scale = np.array(node['translation']), np.array(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    before = len(mesh['primitives'])
    triangles_before = sum(doc['accessors'][p['indices']]['count'] // 3 for p in mesh['primitives'])
    palette = {m['name']: i for i, m in enumerate(doc['materials'])}

    road, cycle, sidewalk, obstacles = (SurfaceIndex() for _ in range(4))
    for part in mesh['primitives']:
        material = doc['materials'][part['material']]['name']
        if material not in PAVED_ROADS | WALKWAYS | {'station.glass', 'road.busway', 'bridge.deck', 'road.tactile'}:
            continue
        xyz = packed_array(doc, data, part['attributes']['POSITION']) * scale + origin
        indices = packed_array(doc, data, part['indices']).reshape(-1, 3)
        tris = xyz[indices]
        if material in PAVED_ROADS or material in ('road.busway', 'bridge.deck'):
            road.add(tris)
        if material == 'ground.brickPavers':
            cycle.add(tris)
        if material in WALKWAYS:
            sidewalk.add(tris)
        if material in ('station.glass', 'road.tactile'):
            obstacles.add(tris)
    for surface in (road, cycle, sidewalk, obstacles):
        surface.finalize()

    tx, tz = (int(value) * size for value in tile.split('_'))

    def ground(point):
        return ground_at({tile: packet}, size, step, tx + point[0], tz + point[1])

    def height(point, index, tolerance):
        if not np.all((point >= .01) & (point <= size - .01)):
            return None
        y = ground(point)
        values = index.heights(point)
        values = values[abs(values - y) < tolerance]
        return float(values.max()) if len(values) else None

    roadway = lambda p: height(p, road, .30)

    def bikeway(p):
        if roadway(p) is not None or height(p, cycle, .45) is None:
            return None
        # Sidewalk and path meshes share the existing raised platform.
        # Allow for differences in tessellation between the underlying faces
        # and the restored asphalt without changing the level of the platform.
        level = height(p, sidewalk, .65)
        return None if level is None else level + .010

    def cycle_paint(p):
        y = bikeway(p)
        return None if y is None else y + .018

    root = ET.parse(osm).getroot()
    nodes = {n.get('id'): n for n in root.findall('node')}
    ways = {w.get('id'): w for w in root.findall('way')}

    def local(node):
        x, z = project([float(node.get('lon')), float(node.get('lat'))])
        return np.array([x - tx, z - tz])

    def line(way):
        return np.array([local(nodes[n.get('ref')]) for n in way.findall('nd')])

    paint = Paint()
    changed = {'divided': {}, 'cycleway': {}, 'signs': {}, 'standards': {
        'registry': 'standards/registry.json',
        'schemaVersion': REGISTRY['schemaVersion'],
        'profiles': list(SIGNAGE_PROFILES),
    }}
    divided = []
    divided_width = LINE_WIDTHS['multilaneDividedRoadM']
    dash = PROFILES['longitudinal-dash-pattern-50']
    for wid in survey['divided']:
        way = ways[wid]
        t = tags(way)
        if t.get('oneway') != 'yes' or t.get('maxspeed') != '50' or int(t['lanes']) < 2:
            raise ValueError(f'Confirm lane directions, count and the posted speed for way {wid}')
        points = line(way)
        _, _, distance = path_data(points)
        count = int(t['lanes'])
        half = count * 1.75
        # The packed asphalt is centered on these surveyed carriageways.
        dividers = sum(paint_line(paint, points, roadway, WHITE, divided_width, -half + lane * 3.5,
                                  5., distance[-1] - 5, (dash['dashM'], dash['gapM'])) for lane in range(1, count))
        edges = sum(paint_line(paint, points, roadway, WHITE, divided_width, sign * (half - .14),
                              5., distance[-1] - 5) for sign in (-1, 1))
        if dividers:
            divided.append(points)
        changed['divided'][wid] = [dividers, edges]

    for wid in survey['cycleway']:
        way = ways[wid]
        t = tags(way)
        if (t.get('highway') != 'cycleway' or t.get('segregated') != 'yes' or t.get('surface') != 'asphalt'
                or t.get('oneway') in ('yes', '-1')):
            raise ValueError(f'Confirm segregated two-way asphalt cycleway {wid}')
        points = line(way)
        _, _, distance = path_data(points)
        # Refinish the surveyed 2.5 m path surface where the original pavers
        # and sidewalk overlap. Keep the existing raised platform underneath.
        resurfaced = paint_line(paint, points, bikeway, BIKE_ASPHALT, 2.48, 0., 6., distance[-1] - 6)
        cycle_width = LINE_WIDTHS['cyclewayM']
        center = paint_line(paint, points, cycle_paint, YELLOW, cycle_width, 0., 6., distance[-1] - 6)
        edges = sum(paint_line(paint, points, cycle_paint, WHITE, cycle_width, offset, 6., distance[-1] - 6)
                    for offset in (-1.16, 1.16))
        symbols = sum(cycle_symbols(paint, points, cycle_paint, distance, station, direction)
                      for station, direction in ((21., 1), (distance[-1] - 18., -1)))
        changed['cycleway'][wid] = [center, edges, symbols, resurfaced]

    for kind in ('stops', 'speeds'):
        for nid, wid in survey[kind].items():
            record = nodes[nid]
            nt = tags(record)
            way = ways[wid]
            wt = tags(way)
            points = line(way)
            p = local(record)
            s, center, forward, gap = projection(p, points)
            stop = kind == 'stops'
            if stop:
                if nt.get('highway') != 'stop' or nt.get('direction') not in ('forward', 'backward') or gap > .03:
                    raise ValueError(f'Unconfirmed PARE approach {nid}')
                if nt['direction'] == 'backward':
                    forward *= -1
                legend = 'PARE'
                right = normal2(forward)
                sites = (center + right * distance for distance in (3.68, 3.88, 4.08, 4.28, 4.48))
            else:
                if nt.get('traffic_sign') != 'maxspeed' or nt.get('maxspeed') != '30' or wt.get('maxspeed') != '30':
                    raise ValueError(f'Unconfirmed posted speed {nid}')
                if np.dot(p - center, normal2(forward)) < 0:
                    forward *= -1
                right = normal2(forward)
                legend = '30'
                sites = (p,)

            site = None
            half_panel = (STOP_SIGN['panelWidthM'] if stop else SPEED_SIGN['panelDiameterM']) / 2
            minimum_clearance = SIGN_PLACEMENT['minimumBoardClearanceM'] + half_panel
            maximum_offset = STOP_SIGN['maximumLateralOffsetM'] if stop else 2.
            for location in sites:
                base = height(location, sidewalk, .65)
                clearance = road.nearest(location, maximum_offset)[0]
                if (base is not None and minimum_clearance <= clearance <= maximum_offset
                        and obstacles.nearest(location, .4)[0] > .30):
                    site = location, base, clearance
                    break
            if site is None:
                changed['signs'][nid] = 'no clear mapped roadside support'
                continue
            location, base, clearance = site
            paint.sign(location, base, forward, legend)
            feature = f'road-sign-osm-{nid}'
            packet['physics'].append({
                'id': feature, 'feature': feature, 'kind': 'fixture',
                'localCenter': [round(float(location[0]), 3), round(base + 1.27, 3), round(float(location[1]), 3)],
                'halfExtents': [.04, 1.28, .04], 'rotationYXZ': [0, 0, 0],
            })
            changed['signs'][nid] = {'legend': legend, 'way': wid, 'localBase': [*location.tolist(), base],
                                     'direction': forward.tolist(), 'roadClearance': round(clearance, 3),
                                     'profile': 'sr-01-urban' if stop else 'sr-30-up-to-50'}
            if stop:
                left = 0.10 if wt.get('oneway') != 'yes' else -3.0
                bar = center + right * np.linspace(left, 2.99, 7)[:, None]
                stop_width = PROFILES['stop-line']['upTo50MinimumWidthM']
                strips = sum(paint.ribbon(WHITE, a, b, stop_width, roadway) for a, b in zip(bar, bar[1:]))
                changed['signs'][nid]['stopLineStrips'] = strips
                if wt.get('oneway') != 'yes':
                    # The stop-controlled approach establishes the no-passing segment.
                    _, _, distance = path_data(points)
                    limits = (max(0., s - 12.), s) if nt['direction'] == 'forward' else (s, min(distance[-1], s + 12.))
                    paint_line(paint, points, roadway, YELLOW, LINE_WIDTHS['wideTwoWaySingleCarriagewayM'],
                               0., *limits)
                text_center = center - forward * 3.0 + right * (left + 2.99) / 2
                def letter(x, y):
                    where = text_center + right * x + forward * y
                    surface_y = roadway(where)
                    if surface_y is None:
                        raise ValueError(f'No pavement under PARE legend at {nid}')
                    return (where[0], surface_y + .006, where[1])
                # Ground legend extends upstream from the stop bar.
                paint.legend('PARE', 2.0, 1.6, .11, WHITE, letter)

    payload = bytearray(data)
    for part in mesh['primitives'][:]:
        if doc['materials'][part['material']]['name'] != 'road.marking':
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        keep = np.ones(len(ids), dtype=bool)
        for i, face in enumerate(vertices[ids, :3]):
            xyz = face[:, PLAN]
            edges = np.roll(xyz, -1, axis=0) - xyz
            lengths = np.linalg.norm(edges, axis=1)
            longest = lengths.argmax()
            tight = abs(np.linalg.det(np.array([xyz[1] - xyz[0], xyz[2] - xyz[0]]))) / max(lengths[longest], .001)
            if not (.45 < lengths[longest] and .015 < tight < .30):
                continue
            center = face.mean(axis=0)
            if roadway(center[PLAN]) is None or abs(center[1] - ground(center[PLAN])) > .37:
                continue
            for points in divided:
                _, _, tangent, gap = projection(center[PLAN], points)
                if gap < .35 and abs(tangent @ unit(edges[longest])) > .96:
                    keep[i] = False
                    break
        if not np.all(keep):
            indices = np.ascontiguousarray(ids[keep].ravel())
            part['indices'] = add_accessor(doc, payload, indices, 5123 if indices.itemsize == 2 else 5125,
                                           len(indices), 'SCALAR', 34963)
    for tag, faces in paint.parts.items():
        if tag not in palette:
            palette[tag] = len(doc['materials'])
            doc['materials'].append({'name': tag, 'pbrMetallicRoughness': {
                'baseColorFactor': [*linear(COLORS[tag]), 1.0], 'metallicFactor': .24 if tag == METAL else 0.,
                'roughnessFactor': .58 if tag == METAL else .84}})
        part = {'material': palette[tag], 'mode': 4}
        append_geometry(doc, payload, part, np.concatenate(faces), origin, scale, add_accessor)
        mesh['primitives'].append(part)
    doc.setdefault('extras', {})['colombianSignage'] = changed
    write_glb(path, doc, compact_views(doc, payload))
    triangles = sum(doc['accessors'][p['indices']]['count'] // 3 for p in mesh['primitives'])
    return triangles - triangles_before, len(mesh['primitives']) - before, changed


def main():
    from pack_tiles import read_json, write_json, add_accessor, write_glb, world_xz
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tile', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    tile = args.tile
    survey = read_json(root / 'src/prep/corridor/signage-survey.json')[tile]
    frame = read_json(root / 'src/prep/corridor/contract.json')['frame']
    manifest = read_json(args.source / 'index.json')
    spec = manifest['tiles'][tile]
    packet = read_json(args.source / spec['data'])
    args.output.mkdir(parents=True, exist_ok=True)
    mesh = args.output / spec['mesh']
    if mesh.resolve() == (args.source / spec['mesh']).resolve():
        parser.error('write the updated tile to a separate staging directory')
    mesh.write_bytes((args.source / spec['mesh']).read_bytes())
    triangles, draws, report = apply_signage(
        mesh, packet, tile, manifest['tileSize'], manifest['groundStep'], root / f'osm/candelaria_{tile}.osm',
        survey, lambda p: world_xz(p, frame), add_accessor, write_glb,
    )
    spec['triangles'] += triangles
    spec['draws'] += draws
    write_json(args.output / spec['data'], packet)
    write_json(args.output / 'index.json', manifest)
    print(report)
    print(f'{tile} updated by {triangles:+} triangles and {draws:+} draws')


if __name__ == '__main__':
    main()
