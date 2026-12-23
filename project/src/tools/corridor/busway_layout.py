"""Rebuild surveyed TransMilenio lane edges, separators and passing lanes."""

from collections import defaultdict
import math
import xml.etree.ElementTree as ET

import numpy as np

from busway_surfaces import BUSWAY, CLASSES, MATERIAL
from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, compact_views, intersection, mesh_arrays, remove_covered
from lane_finish import append_geometry
from regulatory_signage import COLORS, LINE_WIDTHS, PLAN, WHITE, linear, normal2, path_data, position_at, projection, tags, unit
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at
from surveyed_road_paint import PavementPaint


MARKER = 'surveyedBuswayLayout'
SEPARATOR = 'road.separator'
BLOCK = 'road.separator.busway'
ROAD_PAINT = {WHITE, 'road.marking'}
OLD_EDGES = (SEPARATOR, 'road.curb', 'ground.sidewalk')
PAINT_WIDTH = LINE_WIDTHS['multilaneDividedRoadM']
BLOCK_HEIGHT = .23
BLOCK_WIDTH = .42
BLOCK_LENGTH = 1.12
BLOCK_SPACING = 2.
OLD_HALF_WIDTH = 2.2


def read_ways(path, layouts, offset, project):
    osm = ET.parse(path).getroot()
    ids = {item['way'] for item in layouts}
    nodes = {item.get('id'): item for item in osm.findall('node')}
    result = {}
    for way in osm.findall('way'):
        way_id = way.get('id')
        if way_id not in ids or tags(way).get('bridge') in ('yes', 'viaduct'):
            continue
        coords = []
        for element in way.findall('nd'):
            node = nodes.get(element.get('ref'))
            if node is None:
                continue
            point = np.asarray(project([float(node.get('lon')), float(node.get('lat'))])) - offset
            if not coords or np.linalg.norm(point - coords[-1]) >= .10:
                coords.append(point)
        if len(coords) >= 2:
            result[way_id] = np.asarray(coords), tags(way)
    return result


def height_near(index, point, datum, allowance):
    levels = index.heights(point)
    return max((float(y) for y in levels if abs(y - datum) <= allowance), default=None)


def profiles(points, interval, spacing):
    _, _, distance = path_data(points)
    first, last = sorted(projection(p, points)[0] for p in interval)
    stations = sorted(set([first, last, *distance[(distance > first) & (distance < last)],
                           *np.arange(first + spacing, last, spacing)]))
    profile = []
    for s in stations:
        point, forward = position_at(points, distance, s)
        before = position_at(points, distance, max(0, s - .10))[1]
        after = position_at(points, distance, min(distance[-1], s + .10))[1]
        if np.linalg.norm(before + after) > .3:
            forward = unit(before + after)
        profile.append((s, point, normal2(forward)))
    return profile


def position(point, y):
    return point[0], y, point[1]


def clip_prism(a, b, low, high, width):
    """Cover the grade-following band, including vertical faces on its edges."""
    start, end = a[1], b[1]
    across = normal2(unit(end - start))
    forward = np.array([across[1], -across[0]])
    dy = (b[3] - a[3]) / np.linalg.norm(end - start)
    slope = np.array([-dy * forward[0], 1., -dy * forward[1]])
    along = np.array([forward[0], 0., forward[1]])
    right = np.array([across[0], 0., across[1]])
    bottom = -slope @ position(start, a[3])
    return np.array([[*along, .018 - forward @ start], [*-along, .018 + forward @ end],
                     [*right, width - across @ start], [*-right, width + across @ start],
                     [*slope, bottom - low], [*-slope, high - bottom]])


class Layout:
    def __init__(self):
        self.paint = PavementPaint()
        self.masks = defaultdict(lambda: defaultdict(list))
        self.physics = []
        self.connections = []

    def mask(self, names, a, b, width, heights):
        planes = clip_prism(a, b, *heights, width)
        lo, hi = np.minimum(a[1], b[1]) - width, np.maximum(a[1], b[1]) + width
        for name in names:
            for cell in bins(lo, hi):
                self.masks[name][cell].append(planes)

    def clear_widened_shoulder(self, a, b, side, heights):
        # The old curb sometimes follows the edge of mixed traffic, which
        # can sit farther from the busway axis than its own low separator.
        ring = np.array([
            a[1] + a[2] * side * (OLD_HALF_WIDTH - .20),
            b[1] + b[2] * side * (OLD_HALF_WIDTH - .20),
            np.asarray(b[5])[PLAN] + b[2] * side * .28,
            np.asarray(a[5])[PLAN] + a[2] * side * .28,
        ])
        if side < 0:
            ring = ring[::-1]
        height_planes = clip_prism(a, b, *heights, OLD_HALF_WIDTH)[-2:]
        sides = []
        for p, q in zip(ring, np.roll(ring, -1, axis=0)):
            inward = normal2(unit(q - p))
            sides.append([inward[0], 0., inward[1], -inward @ p])
        planes = np.concatenate((sides, height_planes))
        for name in OLD_EDGES:
            for cell in bins(ring.min(axis=0), ring.max(axis=0)):
                self.masks[name][cell].append(planes)

    def separators(self, way, points, profile, side, surface, size, block_length):
        # The KartaView run shows discrete yellow concrete blocks on the
        # edge next to general traffic, with bevels visible at both ends.
        _, _, distance = path_data(points)
        first, last = profile[0][0], profile[-1][0]
        for s in np.arange(math.ceil(first / BLOCK_SPACING) * BLOCK_SPACING, last, BLOCK_SPACING):
            center, direction = position_at(points, distance, s)
            side_vector = normal2(direction)
            center += side_vector * side * (OLD_HALF_WIDTH + BLOCK_WIDTH / 2)
            if (center < block_length / 2).any() or (center > size - block_length / 2).any():
                continue
            ends = np.array([center - direction * block_length / 2, center + direction * block_length / 2])
            levels = [surface(p) for p in ends]
            if any(y is None for y in levels) or abs(levels[1] - levels[0]) > .16:
                continue
            p, q = map(np.asarray, (position(ends[0], levels[0] - .065), position(ends[1], levels[1] - .065)))
            across = np.asarray(position(side_vector * BLOCK_WIDTH / 2, 0.))
            base = np.array([p + across, q + across, q - across, p - across])
            top = []
            for v, f, r in zip(base, (1, -1, -1, 1), (-1, -1, 1, 1)):
                xz = v[PLAN] + direction * .21 * f + side_vector * .045 * r
                top.append(position(xz, v[1] + BLOCK_HEIGHT + .065))
            self.paint.quad(BLOCK, *top)
            for i in range(4):
                j = (i + 1) % 4
                self.paint.quad(BLOCK, base[i], base[j], top[j], top[i])
            self.physics.append({
                'id': f'busway-separator-{way}-{round(s * 100)}', 'feature': f'busway-separator-{way}',
                'kind': 'separator', 'localCenter': [*position(center, sum(levels) / 2 + .085)],
                'halfExtents': [.15, .12, block_length / 2 - .15], 'rotationYXZ': [0., math.atan2(*direction), 0.],
            })

    def repaint(self, profile, side, road, width):
        for a, b in zip(profile, profile[1:]):
            if a[3] is None or b[3] is None:
                continue
            p = a[1] + a[2] * side * (width - .20)
            q = b[1] + b[2] * side * (width - .20)
            self.paint.ribbon(WHITE, p, q, PAINT_WIDTH, road)


def replace_faces(faces, grid, allowed, directions=None):
    vertices = faces[:, :, PLAN]
    lo, hi = vertices.min(axis=1), vertices.max(axis=1)
    geos = PlanarGeometry()
    kept = []
    changed = False
    for i, face in enumerate(faces):
        if not allowed[i]:
            kept.append(face)
            continue
        cutters = [plane for cell in bins(lo[i], hi[i]) for plane in grid.get(cell, ())]
        covered = []
        seen = set()
        for plane in cutters:
            key = id(plane)
            if key in seen:
                continue
            seen.add(key)
            if directions is not None and abs(directions[i] @ plane[0, PLAN]) < .95:
                continue
            piece = intersection(face, plane)
            if area(piece) > .00008:
                covered.append(piece)
        remaining = remove_covered(geos, face, covered, min_cut=.00012, min_remaining=.00012) if covered else None
        if remaining is None:
            kept.append(face)
        else:
            changed = True
            kept.extend(remaining)
    return kept if changed else None


def clearance_index(packet):
    segments = []
    for lane in packet['lanes']:
        if lane['kind'] != 'traffic-lane':
            continue
        points = np.asarray(lane['localCenterline'], dtype=float)
        segments.extend(zip(points, points[1:]))
    if not segments:
        return lambda p, y: math.inf
    a, b = np.asarray(segments).transpose(1, 0, 2)
    d = b - a
    squared = np.sum(d[:, PLAN] ** 2, axis=1)
    valid = squared > .01
    a, d, squared = a[valid], d[valid], squared[valid]

    def distance(point, level):
        t = np.clip(np.sum((point - a[:, PLAN]) * d[:, PLAN], axis=1) / squared, 0., 1.)
        nearest = a + t[:, None] * d
        on_grade = np.abs(nearest[:, 1] - level) < .85
        gaps = np.linalg.norm(nearest[on_grade][:, PLAN] - point, axis=1)
        return gaps.min(initial=math.inf)
    return distance


def apply_busway_layout(path, packet, tile, size, step, osm, layouts, project, add_accessor, write_glb):
    offset = np.asarray([int(value) * size for value in tile.split('_')])
    ways = read_ways(osm, layouts, offset, project)
    if not ways:
        return 0, 0
    doc, raw = read_glb(path)
    if doc.get('extras', {}).get(MARKER):
        return 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    material_names = {material['name']: i for i, material in enumerate(doc['materials'])}
    part_rows = []
    bus, others = SurfaceIndex(), SurfaceIndex()
    for part in mesh['primitives']:
        name = doc['materials'][part['material']]['name']
        if name in (*CLASSES, *ROAD_PAINT, *OLD_EDGES, 'road.trunk', 'road.asphalt'):
            vertices, indices = mesh_arrays(doc, raw, part, scale, origin)
            faces = vertices[indices]
            part_rows.append((name, part, faces))
            if name in CLASSES:
                bus.add(faces[:, :, :3])
            if name in ('road.trunk', 'road.asphalt'):
                others.add(faces[:, :, :3])
    bus.finalize()
    others.finalize()
    if not bus.bins:
        return 0, 0

    def ground(point):
        return ground_at({tile: packet}, size, step, *(np.clip(point, 0, size - 1e-5) + offset))

    def road(point):
        if (point < -1e-5).any() or (point > size + 1e-5).any():
            return None
        return height_near(bus, point, ground(point), .76)

    design = Layout()
    clearance = clearance_index(packet)
    for item in layouts:
        if item['way'] not in ways:
            continue
        points, attributes = ways[item['way']]
        if attributes.get('lanes') != str(item['lanes']) or attributes.get('oneway') != 'yes':
            continue
        interval = [np.asarray(project(p)) - offset for p in item['extent']]
        profile = [(s, p, n, road(p)) for s, p, n in profiles(points, interval, 2.)]
        if item['lanes'] == 1:
            side = item['trafficSide']
            for a, b in zip(profile, profile[1:]):
                if a[3] is None or b[3] is None:
                    continue
                edge = [(v[0], v[1] + v[2] * side * (OLD_HALF_WIDTH + .29), v[2], v[3]) for v in (a, b)]
                design.mask(OLD_EDGES, *edge, .42, (-.25, 1.05))
                design.mask(ROAD_PAINT, a, b, 2.13, (-.035, .12))
                ends = []
                for row in (a, b):
                    inner = row[1] + row[2] * side * (OLD_HALF_WIDTH - .07)
                    outer = row[1] + row[2] * side * (OLD_HALF_WIDTH + .72)
                    inner_height = road(inner)
                    outer_height = height_near(others, outer, row[3], .25)
                    ends.append((
                        position(inner, (row[3] if inner_height is None else inner_height) + .008),
                        position(outer, (row[3] if outer_height is None else outer_height) + .008),
                    ))
                first, last = ends
                quad = (first[1], last[1], last[0], first[0]) if side > 0 else (first[0], last[0], last[1], first[1])
                design.paint.quad('road.curb', *quad)
            design.repaint(profile, side, road, OLD_HALF_WIDTH)
            def base_height(point):
                if clearance(point, ground(point) + .21) < 1.48:
                    return None
                estimated = ground(point) + .21
                road_height = height_near(others, point, estimated, .26)
                if road_height is not None:
                    return road_height
                _, center, _, _ = projection(point, points)
                center_height = road(center)
                return center_height if center_height is not None else estimated

            design.separators(item['way'], points, profile, side,
                              base_height, size, item.get('separatorLengthM', BLOCK_LENGTH))
        else:
            build_passing_section(design, packet, item, attributes, profile, road, ground, others, clearance)
    if not design.paint.parts:
        return 0, 0

    original_draws = len(mesh['primitives'])
    payload = bytearray(raw)
    delta = 0
    for name, part, faces in part_rows:
        if name not in design.masks:
            continue
        directions = None
        if name in ROAD_PAINT:
            edges = faces[:, :, PLAN] - np.roll(faces[:, :, PLAN], 1, axis=1)
            lengths = np.linalg.norm(edges, axis=2)
            longest = lengths.argmax(axis=1)
            length = lengths.max(axis=1)
            directions = edges[np.arange(len(edges)), longest] / np.maximum(length[:, None], .001)
            width = abs(np.linalg.det(faces[:, 1:, PLAN] - faces[:, :1, PLAN])) / np.maximum(length, .001)
            allowed = (length > .35) & (width < .26)
        else:
            allowed = np.ptp(faces[:, :, 1], axis=1) < 1.13
        if (kept := replace_faces(faces, design.masks[name], allowed, directions)) is None:
            continue
        if kept:
            append_geometry(doc, payload, part, np.asarray(kept).reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
        delta += len(kept) - len(faces)

    for name, faces in design.paint.parts.items():
        if not faces:
            continue
        if name not in material_names:
            base = {'name': name, 'pbrMetallicRoughness': {'baseColorFactor': [1., 1., 1., 1.], 'roughnessFactor': .94, 'metallicFactor': 0.}}
            if name == BLOCK:
                base['doubleSided'] = True
            if name == WHITE:
                base['pbrMetallicRoughness']['baseColorFactor'] = [*linear(COLORS[WHITE]), 1.]
            material_names[name] = len(doc['materials'])
            doc['materials'].append(base)
        part = {'material': material_names[name], 'mode': 4}
        append_geometry(doc, payload, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        mesh['primitives'].append(part)
        delta += len(faces)
    packet['physics'].extend(design.physics)
    packet['lanes'].extend(design.connections)
    doc.setdefault('extras', {})[MARKER] = {'separators': len(design.physics), 'passingLanes': len(design.connections) // 3}
    write_glb(path, doc, compact_views(doc, payload))
    return delta, len(mesh['primitives']) - original_draws


def build_passing_section(design, packet, item, attributes, profile, road, ground, others, clearance):
    """Expand a mapped two-lane section and taper into the adjoining pavement."""
    side = item['trafficSide']
    width = item['laneWidthM'] * 2
    extra = width - OLD_HALF_WIDTH * 2
    taper = 24.
    margin = .20
    mask_heights = (-.23, .95)
    material = MATERIAL.get(attributes.get('surface'), BUSWAY)
    stations = np.array([row[0] for row in profile])
    permitted = np.zeros(len(profile), dtype=bool)
    for i, (_, center, right, y) in enumerate(profile):
        if y is None:
            continue
        paved_edge = center + right * side * (OLD_HALF_WIDTH + extra + .32)
        outer_ground = ground(paved_edge)
        middle = center + right * side * (OLD_HALF_WIDTH + extra / 2)
        if abs(outer_ground - y) > .71 or min(clearance(paved_edge, y), clearance(middle, y)) < 1.55:
            continue
        permitted[i] = True
    # Pavement must fit for a complete two-lane section and both tapers.
    samples = np.flatnonzero(permitted)
    groups = np.split(samples, np.flatnonzero(np.diff(samples) != 1) + 1)
    for group in groups:
        if not len(group):
            continue
        start, stop = stations[group[0]], stations[group[-1]]
        if stop - start < 2 * taper + 16.:
            continue
        corners = []
        for i in group:
            s, center, right, y = profile[i]
            widening = extra * min(1., (s - start) / taper, (stop - s) / taper)
            inner = center + right * side * (OLD_HALF_WIDTH - margin)
            outer = center + right * side * (OLD_HALF_WIDTH + widening)
            y_inner = road(inner)
            y_outer = height_near(others, outer, y, .20)
            # Match the existing bus pavement at the overlap, retaining its
            # crossfall only when there's adjacent road at the same grade.
            y_inner = y if y_inner is None else y_inner
            y_outer = y if y_outer is None else y_outer
            corners.append((s, center, right, y, position(inner, y_inner + .013),
                            position(outer, y_outer + .016), widening))
        for a, b in zip(corners, corners[1:]):
            quad = (a[5], b[5], b[4], a[4]) if side > 0 else (a[4], b[4], b[5], a[5])
            design.paint.quad(material, *quad)
            design.clear_widened_shoulder(a, b, side, mask_heights)
            design.mask(ROAD_PAINT, a, b, OLD_HALF_WIDTH + .16, (-.035, .12))
            p, q = (np.array(row[5]) - position(row[2] * side * .19, 0.) for row in (a, b))
            add_stripe(design.paint, p, q, PAINT_WIDTH)
            p, q = (np.array(position(row[1] - row[2] * side * (OLD_HALF_WIDTH - .19), row[3])) for row in (a, b))
            add_stripe(design.paint, p, q, PAINT_WIDTH)
            add_outer_curb(design, item['way'], a, b, side)
        full = [row for row in corners if row[6] >= extra - .001]
        if len(full) < 2:
            continue
        for a, b in zip(full, full[1:]):
            first, last = a[0], b[0]
            prev = math.floor(first / 8.) * 8.
            for s in (prev, prev + 8.):
                lo, hi = max(first, s), min(last, s + 3.)
                if hi - lo < .025:
                    continue
                points = []
                for distance in (lo, hi):
                    t = (distance - first) / (last - first)
                    p = a[1] + a[2] * side * extra / 2
                    q = b[1] + b[2] * side * extra / 2
                    points.append(p * (1. - t) + q * t)
                design.paint.ribbon(WHITE, *points, PAINT_WIDTH, road)
        add_passing_lane(design, packet, item['way'], corners, side, width, extra)


def add_stripe(paint, a, b, width):
    shift = np.asarray(position(normal2(unit(b[PLAN] - a[PLAN])) * width / 2, 0.))
    a = a + (0., .009, 0.)
    b = b + (0., .009, 0.)
    paint.quad(WHITE, a - shift, a + shift, b + shift, b - shift)


def add_passing_lane(design, packet, way, corners, side, width, extra):
    """Connect the offset lane to the mapped through lane at both tapers."""
    for lane in packet['lanes']:
        if lane['kind'] != 'bus-lane' or f'-tm-way-{way}-' not in lane['id']:
            continue
        samples = np.asarray(lane['localCenterline'], dtype=float)
        flat = samples[:, PLAN]
        _, lengths, chain = path_data(flat)
        if np.any(lengths < .02):
            continue
        a, b = [projection(end[1], flat)[0] for end in (corners[0], corners[-1])]
        if not .1 < a < b < chain[-1] - .1:
            continue
        first = [np.interp(a, chain, samples[:, i]) for i in range(3)]
        last = [np.interp(b, chain, samples[:, i]) for i in range(3)]
        before = samples[chain < a].tolist() + [first]
        middle = [first] + samples[(chain > a) & (chain < b)].tolist() + [last]
        after = [last] + samples[chain > b].tolist()
        offset = extra / 2 + width / 4
        parallel = [[*position(row[1] + row[2] * side * offset * row[6] / extra, row[3])]
                    for row in corners[1:-1]]
        suffix = round(corners[0][0] * 100)
        prefix = lane['id'] + f'-bay-{suffix}'
        middle_id, pass_id, after_id = (f'{prefix}-{key}' for key in ('boarding', 'passing', 'through'))
        start_port, end_port = lane['ports']
        design.connections.extend([
            {**lane, 'id': middle_id, 'localCenterline': middle, 'ports': [None, None], 'nextInTile': [after_id]},
            {**lane, 'id': pass_id, 'localCenterline': [first, *parallel, last], 'ports': [None, None], 'nextInTile': [after_id]},
            {**lane, 'id': after_id, 'localCenterline': after, 'ports': [None, end_port]},
        ])
        for boarding in packet.get('boarding', ()):
            if boarding['lane'] != lane['id']:
                continue
            station = projection(np.asarray(boarding['vehiclePosition'])[PLAN], flat)[0]
            if station >= a:
                boarding['lane'] = middle_id if station <= b else after_id
        lane.update(localCenterline=before, ports=[start_port, None], nextInTile=[middle_id, pass_id])
        break


def add_outer_curb(design, way, a, b, side):
    # The edge belongs outside the widened pavement even through the taper.
    p, q = [np.asarray(row[5]) - (0., .035, 0.) for row in (a, b)]
    u, v = [np.asarray(position(row[2] * side, 0.)) for row in (a, b)]
    top = np.array([0., .23, 0.])
    width = .30
    p2, q2 = p + u * width, q + v * width
    quads = (
        (p, q, q + top + v * .032, p + top + u * .032),
        (p + top + u * .032, q + top + v * .032, q2 + top - v * .032, p2 + top - u * .032),
        (p2 + top - u * .032, q2 + top - v * .032, q2, p2),
    )
    for quad in quads:
        design.paint.quad(SEPARATOR, *(quad[::-1] if side > 0 else quad))
    center = (p + q) / 2 + (u + v) * width / 4 + top / 2
    length = np.linalg.norm((q - p)[PLAN])
    yaw = math.atan2(q[0] - p[0], q[2] - p[2])
    design.physics.append({
        'id': f'busway-curb-{way}-{round(a[0] * 100)}', 'feature': f'busway-curb-{way}',
        'kind': 'separator', 'localCenter': center.tolist(), 'halfExtents': [width / 2, .115, length / 2],
        'rotationYXZ': [0., yaw, 0.],
    })
