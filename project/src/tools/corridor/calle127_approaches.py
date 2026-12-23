"""Join the west end of Calle 127 over Autopista Norte to its mapped approaches."""

from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb, SurfaceIndex
from route_grade import ground_at


TILE = '4_-13'
# OSM paths are ordered from the deck joint toward the west. The exit
# branches off the north carriageway at node 268261583.
SOUTH_DECK, SOUTH_ROAD = '24680572', '715462839'
NORTH_DECK, NORTH_ROAD = '1012545846', '90000717'
EXIT, EXIT_CONTINUATION = '1013868172', '1013868171'
PLAN = [0, 2]
DECK_HALF_WIDTH = 5.55


def normal(direction):
    return direction[::-1] * [-1., 1.]


class Ribbon:
    def __init__(self, path, length, inlet, half_width, outlet_width):
        self.path = np.asarray(path)
        self.vectors = np.diff(self.path, axis=0)
        self.runs = np.linalg.norm(self.vectors, axis=1)
        self.chain = np.r_[0., self.runs.cumsum()]
        if length > self.chain[-1]:
            raise ValueError('Calle 127 approach exceeds mapped road coverage')
        self.inlet = inlet
        self.length = length
        # Include every OSM corner as well as short slices on the grade.
        corners = self.chain[self.chain < length]
        samples = np.linspace(0., length, int(np.ceil(length / 2.5)) + 1)
        regular = samples[np.min(abs(samples[:, None] - corners), axis=1) > .25]
        self.stations = np.unique(np.r_[corners, regular, length])
        self.centers = np.array([self.point(s) for s in self.stations])
        units = self.vectors / self.runs[:, None]
        tangent = np.vstack((inlet, units[:-1] + units[1:], units[-1]))
        direction = units[np.minimum(np.searchsorted(self.chain, self.stations, side='right') - 1,
                                     len(units) - 1)].copy()
        corners = np.searchsorted(self.stations, self.chain[self.chain < length])
        direction[corners] = tangent[:len(corners)]
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        cross = direction[:, ::-1] * [-1., 1.]
        widths = np.interp(self.stations, [0., length], [half_width, outlet_width])
        self.left = self.centers + cross * widths[:, None]
        self.right = self.centers - cross * widths[:, None]

    def point(self, station):
        return np.array([np.interp(station, self.chain, axis) for axis in self.path.T])

    def distance(self, point):
        fraction = np.clip(np.sum((point - self.path[:-1]) * self.vectors, axis=1) / self.runs**2, 0., 1.)
        offsets = self.path[:-1] + fraction[:, None] * self.vectors - point
        k = np.argmin(np.sum(offsets**2, axis=1))
        # Extend the inlet plane across the full width of the deck joint.
        if k == 0 and fraction[0] < .35:
            return max(0., float(np.dot(point - self.path[0], self.inlet)))
        return self.chain[k] + fraction[k] * self.runs[k]

    def polygon(self, geos):
        return geos.polygon(list(map(tuple, np.vstack((self.left, self.right[::-1])))))


def smoothfall(distance, length):
    t = np.clip(distance / length, 0., 1.)
    return (1. - t)**2 * (1. + 2. * t)


def survey_paths(osm, project, offset):
    root = ET.parse(osm).getroot()
    ids = {SOUTH_DECK, SOUTH_ROAD, NORTH_DECK, NORTH_ROAD, EXIT, EXIT_CONTINUATION}
    ways = {w.get('id'): [n.get('ref') for n in w.findall('nd')]
            for w in root.findall('way') if w.get('id') in ids}
    south, north = ways[SOUTH_DECK], list(reversed(ways[NORTH_DECK]))
    eastbound = list(reversed(ways[SOUTH_ROAD]))
    westbound, exit_lane, continuation = ways[NORTH_ROAD], ways[EXIT], ways[EXIT_CONTINUATION]
    if not (south[0] == eastbound[0] and north[0] == westbound[0] == exit_lane[0]
            and exit_lane[-1] == continuation[0]):
        raise ValueError('Calle 127 OSM approach junctions have changed')
    routes = (south, north, eastbound, westbound, exit_lane + continuation[1:])
    refs = {ref for route in routes for ref in route}
    nodes = {n.get('id'): np.asarray(project([float(n.get('lon')), float(n.get('lat'))])) - offset
             for n in root.findall('node') if n.get('id') in refs}
    return tuple(np.array([nodes[ref] for ref in route]) for route in routes)


def deck_joint(deck, ribbon, ground):
    start, tangent = ribbon.path[0], ribbon.inlet
    across = normal(tangent)
    offsets = np.array([-4.7, 0., 4.7])
    levels = []
    for lateral in offsets:
        point = start - .12 * tangent + lateral * across
        levels.append(max(h for h in deck.heights(point) if h > ground(point) + 3.))
    rise, center = np.polyfit(offsets, levels, 1)
    return lambda point: center + rise * np.dot(point - start, across)


def replace_ramp_faces(faces, material, ribbons, ground):
    plan = faces[:, :, PLAN]
    centers = plan.mean(axis=1)
    removed = np.zeros(len(faces), dtype=bool)
    for ribbon in ribbons:
        delta = centers - ribbon.path[0]
        along, across = delta @ ribbon.inlet, delta @ normal(ribbon.inlet)
        indices = np.flatnonzero((along > .001) & (along < 28.1) & (np.abs(across) < 5.72))
        if not len(indices):
            continue
        if material != 'bridge.deck':
            # Only replace the old ramp's elevated trim and retaining
            # wall faces. Leave the low, separately mapped local roads.
            base = np.array([[ground(point) for point in tri] for tri in plan[indices]])
            levels = faces[indices, :, 1] - base
            lateral = (plan[indices] - ribbon.path[0]) @ normal(ribbon.inlet)
            edge = (abs(abs(lateral) - DECK_HALF_WIDTH) < .24).all(axis=1)
            elevated = levels.max(axis=1) > 1.02
            old_soffit = (levels.max(axis=1) - levels.min(axis=1) > .3) & (levels.min(axis=1) > -.43)
            if material == 'road.separator':
                elevated |= old_soffit & (levels.max(axis=1) > .25)
            indices = indices[elevated & (edge | (levels.min(axis=1) > .5))]
        removed[indices] = True
    return removed


def fix_traffic_lanes(packet, profiles, surface):
    ids = {lane['id']: lane for lane in packet['lanes']}
    lane_for = lambda way: ids[f'lane-{TILE}-way-{way}-0']
    for way, ribbon, reverse in profiles:
        lane = lane_for(way)
        original = np.asarray(lane['localCenterline'])
        # Keep the original continuation and tile ports. Resample only the
        # raised portion along its OSM centerline.
        k = 0 if not reverse else -1
        start = ribbon.distance(original[k, PLAN])
        stop = min(ribbon.length, ribbon.distance(original[-1-k, PLAN]))
        stations = ribbon.stations[(ribbon.stations > start + .03) & (ribbon.stations < stop - .03)]
        stations = np.r_[start, stations, stop]
        graded = []
        for s in stations:
            point = ribbon.point(s)
            heights = surface.heights(point)
            if not len(heights):
                heights = surface.heights(ribbon.point(np.clip(s, .001, ribbon.length - .001)))
            if not len(heights):
                raise ValueError(f'Calle 127 way {way} has no deck at {s:.2f} m ({point})')
            h = max(heights)
            graded.append([float(point[0]), float(h + .035), float(point[1])])
        tail = original[ribbon.length + .03 < np.array([ribbon.distance(p) for p in original[:, PLAN]])].tolist()
        lane['localCenterline'] = (tail + graded[::-1]) if reverse else (graded + tail)

    for bridge, approach, outgoing in ((SOUTH_DECK, SOUTH_ROAD, False),
                                       (NORTH_DECK, NORTH_ROAD, True),
                                       (NORTH_DECK, EXIT, True)):
        deck, road = lane_for(bridge), lane_for(approach)
        before, after = (deck, road) if outgoing else (road, deck)
        # Match the junction exactly so the runtime accepts lane continuity.
        if outgoing:
            deck['localCenterline'][-1] = road['localCenterline'][0]
        else:
            deck['localCenterline'][0] = road['localCenterline'][-1]
        if after['id'] not in before['nextInTile']:
            before['nextInTile'].append(after['id'])


def repair_calle127_west(path, packet, size, step, osm, project, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('calle127WestApproaches'):
        return 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    original_draws = len(mesh['primitives'])
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    offset = np.array([int(t) * size for t in TILE.split('_')])
    south_deck, north_deck, south_road, north_road, exit_road = survey_paths(osm, project, offset)

    def approach(road, span):
        tangent = span[0] - span[1]
        return Ribbon(road, 70., tangent / np.linalg.norm(tangent), DECK_HALF_WIDTH, 5.25)

    south, north = approach(south_road, south_deck), approach(north_road, north_deck)
    slip = Ribbon(exit_road, 66., north.inlet, 2.2, 3.4)
    ground = lambda point: ground_at({TILE: packet}, size, step, *(point + offset))
    payload = bytearray(data)
    existing = SurfaceIndex()
    paved = SurfaceIndex()
    removed = 0
    for part in mesh['primitives'][:]:
        tag = doc['materials'][part['material']]['name']
        if tag not in {'bridge.deck', 'road.separator', 'road.curb', 'road.trunk', 'road.asphalt'}:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        faces = vertices[ids]
        if tag in {'road.trunk', 'road.asphalt'}:
            paved.add(faces[:, :, :3])
            continue
        discard = replace_ramp_faces(faces[:, :, :3], tag, (south, north), ground)
        if tag == 'bridge.deck':
            existing.add(faces[~discard, :, :3])
        if discard.any():
            removed += int(discard.sum())
            if discard.all():
                mesh['primitives'].remove(part)
            else:
                append_geometry(doc, payload, part, faces[~discard].reshape(-1, 8), origin, scale, add_accessor)
    existing.finalize()
    paved.finalize()
    geos = PlanarGeometry()
    destroy = geos.lib.GEOSGeom_destroy
    shell = {r: r.polygon(geos) for r in (south, north, slip)}
    groups = defaultdict(list)

    def face(tag, vertices, *, upward=False, double=False):
        for k in range(1, len(vertices) - 1):
            tri = np.array([vertices[0], vertices[k], vertices[k + 1]])
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            length = np.linalg.norm(n)
            if length < 1e-7:
                continue
            if upward and n[1] < 0:
                tri, n = tri[[0, 2, 1]], -n
            uv = tri[:, PLAN] if upward else np.column_stack((tri[:, 0] + tri[:, 2], tri[:, 1]))
            groups[tag].append(np.column_stack((tri, np.tile(n / length, (3, 1)), uv)))
            if double:
                groups[tag].append(np.column_stack((tri[::-1], np.tile(-n / length, (3, 1)), uv[::-1])))

    def xyz(point, elevation):
        return [point[0], elevation, point[1]]

    def landed_height(point):
        base = ground(point)
        return max((h for h in paved.heights(point) if abs(h - base) < .08), default=base + .012)

    def main_grade(ribbon):
        seam = deck_joint(existing, ribbon, ground)

        def elevation(point, station):
            fraction = smoothfall(station, ribbon.length)
            return (ground(point) + .012) * (1. - fraction) + seam(point) * fraction

        return elevation

    north_grade = main_grade(north)

    def exit_grade(point, station):
        # Keep a common surface through the fork before descending along the loop.
        fraction = smoothfall(max(0., station - 25.), slip.length - 25.)
        return (ground(point) + .012) * (1. - fraction) + north_grade(point, north.distance(point)) * fraction

    grades = {south: main_grade(south), north: north_grade, slip: exit_grade}
    for ribbon, grade in grades.items():
        cuts = np.stack((ribbon.left, ribbon.right), axis=1)
        for a, b in zip(cuts, cuts[1:]):
            outline = [a[0], a[1], b[1], b[0]]
            poly = geos.polygon(list(map(tuple, outline)))
            if ribbon is slip:
                remainder = geos.lib.GEOSDifference(poly, shell[north])
                destroy(poly)
                poly = remainder
            for piece in geos.convex_parts(poly):
                vertices = [xyz(p, grade(p, ribbon.distance(p))) for p in np.array(piece)]
                face('bridge.deck', vertices, upward=True)
            destroy(poly)

    surface = SurfaceIndex()
    surface.add(np.array(groups['bridge.deck'])[:, :, :3])
    surface.finalize()

    combined = geos.lib.GEOSUnion(shell[north], shell[slip])
    for outline, ribbons in ((shell[south], (south,)), (combined, (north, slip))):
        open_ends = []
        for ribbon in ribbons:
            for k in (0, -1):
                l, r = ribbon.left[k], ribbon.right[k]
                width = np.linalg.norm(r - l)
                open_ends.append(((l + r) / 2, normal((r - l) / width), width / 2))
        for polygon in geos.polygons(outline):
            boundary = np.array(geos.outline(polygon))
            for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
                midpoint = (a + b) / 2
                # The union may split a cross section into several edges.
                # Keep the entire joint and toe open to traffic.
                if any(max(abs(np.dot(a - center, direction)), abs(np.dot(b - center, direction))) < .005
                       and np.linalg.norm(midpoint - center) <= half_width
                       for center, direction, half_width in open_ends):
                    continue
                ha, hb = (max(surface.heights(p), default=None) for p in (a, b))
                if ha is None or hb is None:
                    continue
                ga, gb = ground(a), ground(b)
                face('road.separator', [xyz(a, ga - .24), xyz(b, gb - .24), xyz(b, hb), xyz(a, ha)], double=True)
                # Taper the parapets into the adjacent curbs near grade.
                ra, rb = (np.interp(h - g, [.16, 1.4], [.18, .92]) for h, g in ((ha, ga), (hb, gb)))
                outward = normal((b - a) / np.linalg.norm(b - a))
                if max(surface.heights(midpoint + .10 * outward), default=None) is not None:
                    outward = -outward
                # Concrete profile with an inclined traffic-side face and a cap.
                opa, opb = a + outward * .25, b + outward * .25
                ia, ib = a + outward * .10, b + outward * .10
                for c, d, top_a, top_b in ((a, b, ia, ib), (opa, opb, opa, opb)):
                    face('road.curb', [xyz(c, ha), xyz(d, hb),
                                       xyz(top_b, hb + rb), xyz(top_a, ha + ra)], double=True)
                face('road.curb', [xyz(ia, ha + ra), xyz(ib, hb + rb),
                                   xyz(opb, hb + rb), xyz(opa, ha + ra)], upward=True)
    for polygon in (*shell.values(), combined):
        destroy(polygon)

    for ribbon in (south, north):
        for station in np.arange(2., ribbon.length - 5., 10.5):
            a, b = ribbon.point(station), ribbon.point(station + 3.5)
            side = normal((b - a) / np.linalg.norm(b - a))
            for lane in (-1.75, 1.75):
                corners = [p + side * (lane + width) for p, width in ((a, -.06), (b, -.06), (b, .06), (a, .06))]
                heights = [max(surface.heights(p), default=landed_height(p)) + .019 for p in corners]
                face('road.marking', [xyz(p, h) for p, h in zip(corners, heights)], upward=True)

    fix_traffic_lanes(packet, ((SOUTH_ROAD, south, True), (NORTH_ROAD, north, False),
                              (EXIT, slip, False), (EXIT_CONTINUATION, slip, False)), surface)
    for tag, triangles in groups.items():
        part = {'material': materials[tag], 'mode': 4}
        append_geometry(doc, payload, part, np.concatenate(triangles), origin, scale, add_accessor)
        mesh['primitives'].append(part)
    doc.setdefault('extras', {})['calle127WestApproaches'] = True
    write_glb(path, doc, compact_views(doc, payload))
    return sum(map(len, groups.values())) - removed, len(mesh['primitives']) - original_draws
