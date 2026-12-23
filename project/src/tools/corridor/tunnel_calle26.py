"""Reconstruct the surveyed underpasses at Av. Las Américas, San Diego and Bavaria.

The horizontal alignment and junctions are OSM. Depths, vertical curves and
clearance are fitted to the playable terrain, not surveyed engineering levels.
Requires Shapely >= 2.1 (GEOS constrained triangulation).
"""

from collections import defaultdict
from functools import lru_cache
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh
from shapely.ops import substring

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb
from route_grade import ground_at

TILES = ('-1_1', '-1_2', '0_2', '1_3', '1_4')
MARK = 'calle26Underpasses'
PLAN = [0, 2]

# (OSM road chain, number of lanes, approach length at each end, half width).
# Approach lengths are measured from the joins to the
# covered OSM ways. A short approach can include part of an inclined portal.
CHAINS = (
    (
        'cad',
        [
            ((908397307, 532774629, 532774630), 3, 85, 100, 5.35),
            ((143793214, 321399282, 1195021949, 231044793), 3, 100, 85, 5.35),
            ((1510576145, 143792767, 143792769), 0, 85, 100, 2.2),
            ((532780096, 321399769, 1510576147), 0, 100, 85, 2.2),
            ((364267465, 364267467), 3, 60, 0, 4.65),
            ((364267468, 364267469), 3, 0, 60, 4.65),
            ((1529766951, 364267462, 364267463), 1, 60, 0, 2.25),
        ],
    ),
    (
        'sanDiego',
        [
            ((532780102, 88876529, 1067962780, 889995787, 857647110), 2, 88, 108, 3.75),
            ((88876524, 231047520, 1189852489, 532780095), 2, 108, 88, 3.75),
            ((532780098, 509345546, 231048651), 0, 88, 108, 2.25),
            ((509345551, 231047524, 1511147888), 0, 108, 88, 2.25),
            ((404953469, 524156938), 1, 29, 0, 2.3),
            ((524156935, 348453318), 1, 0, 43, 2.25),
            ((31097145,), 1, 48, 0, 2.1),
            ((509345547,), 2, 48, 0, 3.65),
            ((1013893182, 624477609), 2, 0, 30, 3.55),
            ((1013893182, 175596413), 1, 0, 32, 2.15),
        ],
    ),
    ('bavaria', [((89527078, 24350466, 24350465), 1, 79, 74, 3.25)]),
    (
        'calle26A',
        [
            ((75491291, 638349915), -2, 0, 24, 3.5),
            ((89527146, 638349911, 638349919, 638349913), -2, 13, 52, 3.4),
        ],
    ),
)
UPPER = {
    89574221: 3.5,
    528496442: 3.4,
    535799803: 5.1,
    908609778: 3.5,
    1178596080: 3.4,
    1067962785: 5.1,
    908609777: 3.5,
    1055838693: 3.4,
    1055838692: 3.4,
    1062132903: 3.5,
    1029205984: 3.5,
    597171711: 3.5,
}
MATERIALS = {
    'tunnel.floor': 'road.asphalt',
    'tunnel.busway': 'road.busway',
    'tunnel.wall': 'bridge.deck',
    'tunnel.roof': 'bridge.deck',
    'tunnel.stripe': 'road.paint.white',
    'tunnel.yellow': 'road.paint.yellow',
}


def survey(osm_dir, project):
    required = set(UPPER)
    required.update(w for _, group in CHAINS for chain, *_ in group for w in chain)
    ways, nodes = {}, {}
    for tile in TILES:
        root = ET.parse(osm_dir / f'candelaria_{tile}.osm')
        for way in root.findall('way'):
            key = int(way.get('id'))
            if key in required:
                ways[key] = [ref.get('ref') for ref in way.findall('nd')]
        for n in root.findall('node'):
            nodes[n.get('id')] = (float(n.get('lon')), float(n.get('lat')))
    return {i: sh.LineString([project(nodes[r]) for r in ways[i]]) for i in required}


def pieces(shape):
    if shape.is_empty:
        return
    if shape.geom_type == 'Polygon':
        yield shape
    elif hasattr(shape, 'geoms'):
        for part in shape.geoms:
            yield from pieces(part)


def corridor(line, width):
    return line.buffer(width, cap_style='flat', join_style='mitre', mitre_limit=1.5)


def union(parts):
    return sh.union_all(parts, grid_size=0.001)


def xyz(p, y):
    return np.array([p[0], y, p[1]])


def triangles(poly, grid=0):
    """Constrain long faces to the DEM and vertical profile, even on bends."""
    if poly.is_empty:
        return
    parts = [poly]
    if grid:
        x, z, u, v = poly.bounds
        a, b = np.meshgrid(np.arange(x, u, grid), np.arange(z, v, grid))
        cells = sh.box(a.ravel(), b.ravel(), a.ravel() + grid, b.ravel() + grid)
        parts = sh.intersection(cells[sh.intersects(cells, poly)], poly)
    for part in parts:
        for polygon in pieces(part):
            if polygon.area < 1e-6:
                continue
            for tri in sh.constrained_delaunay_triangles(polygon).geoms:
                yield np.asarray(tri.exterior.coords)[:3]


class Crossing:
    def __init__(self, name, group, ways, ground):
        self.name, self.ground = name, ground
        self.ids, self.paths = set(), []
        roads, buses, caps, ramps, cuts = [], [], [], [], []
        self.depth = 6.05 if name in ('cad', 'sanDiego') else 5.25
        for ids, count, start, end, width in group:
            self.ids.update(map(str, ids))
            line = sh.line_merge(sh.MultiLineString([ways[i] for i in ids]), directed=True)
            assert line.geom_type == 'LineString', ids
            first = ways[ids[0]].length - start if start else 0
            last = line.length - ways[ids[-1]].length + end if end else line.length
            if ids[-1] == 857647110:
                last -= ways[889995787].length
            line = substring(line, first, last)
            self.paths.append((line, count, width))
            (roads if count else buses).append(corridor(line, width))
            for length, arm in ((start, line), (end, line.reverse())):
                if not length:
                    continue
                # Extend short ramp profiles through inclined portions of the
                # mapped tunnel, away from the adjacent at-grade junctions.
                run = max(length, 58 if name != 'calle26A' else 47)
                if name == 'sanDiego' and length == 108:
                    run = 128
                a = np.asarray(arm.coords[0])
                b = np.asarray(arm.interpolate(2.0).coords[0])
                tangent = (b - a) / np.linalg.norm(b - a)
                side = np.array([tangent[1], -tangent[0]])
                cap = sh.LineString([a - width * side, a + width * side])
                caps.append(cap)
                ramps.append((cap, run, arm))
                cuts.append(corridor(substring(arm, 0.0, run), width + 0.1))
        self.service = {}
        if name == 'cad':
            # Calle 34 separates from Las Américas at the same OSM node.
            # Ease the surface lanes past the side of each retaining wall.
            for key, sign in ((1067962785, 1), (1178596080, -1)):
                line = ways[key]
                if sign < 0:
                    line = line.reverse()
                plan = np.asarray(line.segmentize(2.0).coords)
                distance = np.r_[0.0, np.linalg.norm(np.diff(plan, axis=0), axis=1).cumsum()]
                shift = np.interp(distance, [0.0, 10.0, 24.0, 44.0, 60.0], [0.0, 6.7, 5.8, 3.1, 0.0])
                plan[:, 1] += sign * shift
                self.service[str(key)] = sh.LineString(plan if sign > 0 else plan[::-1])
        self.shape = union(roads + buses).buffer(1.5).buffer(-1.5).simplify(0.015)
        self.shape = self.shape.union(union(roads + buses)).simplify(0.015)
        self.bus = union(buses).intersection(self.shape)
        self.service_road = union([corridor(line, 3.55) for line in self.service.values()]).difference(
            self.shape
        )
        self.caps = union(caps)
        self.ramps = ramps
        # The two main carriageways, TransMilenio and their merges share a
        # continuous floor, without internal retaining walls at junctions.
        self.open = self.shape.intersection(union(cuts).buffer(1.7).buffer(-0.2))
        self.cover = self.shape.difference(self.open)
        # Exposed cuts must not contain thin slivers of roof between parallel ramps.
        self.cover = self.cover.buffer(-0.85).buffer(1.0).intersection(self.shape).simplify(0.01)
        self.open = self.shape.difference(self.cover)
        self.upper = union(
            [corridor(ways[i], width) for i, width in UPPER.items() if i in ways]
        ).intersection(self.cover)
        self.bounds = self.shape.bounds
        self.profile = None
        if name in ('cad', 'sanDiego', 'bavaria', 'calle26A'):
            self.fit_grade()

    def fit_grade(self):
        # Smooth GLO-30 facet edges in the excavation. Constrain the height
        # at every mouth and the minimum clearance under the upper roads.
        x, z, u, v = self.bounds
        self.base = np.array([int(x) - 7, int(z) - 7])
        q = np.indices((int(u) - int(x) + 16, int(v) - int(z) + 16)).transpose(1, 2, 0) + self.base
        pts = sh.points(q)
        mask = sh.contains_xy(self.shape.buffer(6.0), q[:, :, 0], q[:, :, 1])
        ground = np.zeros(mask.shape)
        ground[mask] = [self.ground(*p) for p in q[mask]]
        mouth = sh.distance(self.caps, pts[mask])
        roof = sh.distance(self.cover, pts[mask])
        f = mouth / np.maximum(0.001, mouth + roof)
        y = ground.copy()
        y[mask] -= self.depth * f
        # Do not let smoothing drift away from the mapped surface at a join.
        cap = ground[mask] - np.maximum(0.0, self.depth - 0.40 - roof * 0.22) * np.minimum(1.0, mouth / 24.0)
        fixed = np.clip((3.0 - mouth) / 2.0, 0, 1)
        weight = np.zeros(mask.shape)
        for dx, dz in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            weight += np.roll(mask, (dx, dz), axis=(0, 1))
        for _ in range(70):
            mean = np.zeros_like(y)
            for dx, dz in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                mean += np.roll(y, (dx, dz), axis=(0, 1))
            next_y = mean[mask] / np.maximum(1, weight[mask])
            y[mask] = np.minimum(cap, next_y * (1.0 - fixed) + fixed * ground[mask])
        # Blend each short merge towards a straight grade through its first
        # 24 m. The roof of an adjacent parallel road can be substantially
        # closer in plan than the actual portal reached by the vehicle.
        for edge, run, arm in self.ramps:
            if run > 70 or (self.name == 'sanDiego' and arm.coords[0][0] > 1200):
                continue
            a = np.array(arm.coords[0])
            b = np.array(arm.interpolate(24.0).coords[0])
            direction = (b - a) / np.linalg.norm(b - a)
            along = (q - a) @ direction
            across = (q - a) @ np.array([direction[1], -direction[0]])
            i, j = np.rint(b - self.base).astype(int)
            slope = (y[i, j] - self.ground(*a)) / np.linalg.norm(b - a)
            linear = self.ground(*a) + np.maximum(0.0, along) * slope
            f = (
                np.clip((27.0 - along) / 8.0, 0.0, 1.0)
                * np.clip((7.0 - abs(across)) / 3.0, 0.0, 1.0)
                * np.clip((along + 2.0) / 3.0, 0.0, 1.0)
            )
            y = y * (1.0 - f) + linear * f
        # The east access from Carrera 5 meets a steep hillside. Bound the
        # descent from that mouth by a cone through its actual surveyed
        # entrance level. The adjoining branch shares the same merge height.
        if self.name == 'sanDiego':
            cap = next(
                edge for edge, _, arm in self.ramps if arm.coords[0][0] > 1253 and arm.coords[0][1] < 2960
            )
            anchor = np.array(cap.centroid.coords[0])
            limit = self.ground(*anchor) - 0.156 * np.linalg.norm(q - anchor, axis=2)
            y = np.maximum(y, np.minimum(ground, limit))
        self.profile = y

    @lru_cache(maxsize=50000)
    def drop(self, x, z):
        point = sh.Point(x, z)
        # Interpolate between the nearest entrance and roof edge in the
        # shared cut. Nearest-way projection jumps at a fork.
        start = self.caps.distance(point)
        remaining = self.cover.distance(point)
        f = start / max(0.001, start + remaining)
        # 10% vertical transitions leave a constant-gradient middle section.
        f = min(1.0, f)
        eased = 0.5 * f * f / 0.1 if f < 0.1 else f - 0.05 if f < 0.9 else 0.9 - 0.5 * (1.0 - f) ** 2 / 0.1
        return self.depth * eased / 0.9

    def floor(self, p):
        if self.profile is None:
            return self.ground(*p) - self.drop(*p) + 0.008
        u, v = p - self.base
        i, j = int(u), int(v)
        if not (0 <= i < len(self.profile) - 1 and 0 <= j < self.profile.shape[1] - 1):
            return self.ground(*p)
        a, b = u - i, v - j
        h = self.profile[i : i + 2, j : j + 2]
        return (
            (1.0 - a) * (h[0, 0] * (1.0 - b) + h[0, 1] * b) + a * (h[1, 0] * (1.0 - b) + h[1, 1] * b) + 0.008
            if self.shape.distance(sh.Point(p)) < 4.0
            else self.ground(*p)
        )

    def segment(self, material, a, b, c, d, both=False):
        for corners in ([a, b, c], [a, c, d]):
            self.face(material, corners, both)

    def face(self, material, points, both=False):
        q = np.asarray(points)
        n = np.cross(q[1] - q[0], q[2] - q[0])
        norm = np.linalg.norm(n)
        if norm < 1e-7:
            return
        if not both and (n[1] > 0) == (material == 'tunnel.roof'):
            n, q = -n, q[::-1]
        uv = q[:, PLAN].copy()
        if abs(n[1]) < norm * 0.5:
            uv[:, 0] = q[:, 0] if abs(n[2]) > abs(n[0]) else q[:, 2]
            uv[:, 1] = q[:, 1]
        tri = np.column_stack((q, np.tile(n / norm, (3, 1)), uv))
        self.faces[material].append(tri)
        if both:
            other = tri[::-1].copy()
            other[:, 3:6] *= -1
            self.faces[material].append(other)

    def mesh(self, tile_bounds):
        shape = self.shape.intersection(tile_bounds)
        self.faces, self.boxes = defaultdict(list), []
        if shape.is_empty:
            return self.faces, self.boxes

        def pave(material, area, height, grid=5):
            for tri in triangles(area.intersection(tile_bounds), grid):
                self.face(material, [xyz(q, height(q)) for q in tri])

        pave('tunnel.floor', shape.difference(self.bus), self.floor)
        pave('tunnel.busway', self.bus, self.floor)
        pave('tunnel.roof', self.cover, lambda p: self.ground(*p) - 0.52)
        deck = 'ground.grass' if self.name in ('bavaria', 'sanDiego') else 'ground.brickPavers'
        pave(deck, self.cover.difference(self.upper), lambda p: self.ground(*p) + 0.14)
        pave('road.asphalt', self.upper, lambda p: self.ground(*p) + 0.008)
        pave('road.asphalt', self.service_road, lambda p: self.ground(*p) + 0.008)
        # Edges of the roof at the open portals, and retaining walls along
        # the cut. Derive these before tile clipping so seams remain open.
        walls = self.shape.boundary.difference(self.caps.buffer(0.08))
        fascia = self.cover.boundary.difference(self.shape.boundary.buffer(0.01))
        for is_wall, boundary in ((True, walls), (False, fascia)):
            for line in sh.get_parts(boundary.intersection(tile_bounds)):
                if line.geom_type != 'LineString':
                    continue
                vertices = np.asarray(line.simplify(0.035).segmentize(4.0).coords)
                for a, b in zip(vertices, vertices[1:]):
                    length = np.linalg.norm(b - a)
                    if length < 0.005:
                        continue
                    ga, gb = self.ground(*a), self.ground(*b)
                    fa, fb = (
                        (self.floor(a) - 0.08, self.floor(b) - 0.08) if is_wall else (ga - 0.54, gb - 0.54)
                    )
                    # At covered sections the box stops at the soffit, clear
                    # of vehicles on the upper street.
                    cap = -0.52 if is_wall and self.cover.distance(sh.Point((a + b) / 2)) < 0.1 else 0.18
                    if is_wall and cap > 0 and max(ga - fa, gb - fb) < 0.38:
                        # Feather the low edge into the adjoining carriageway.
                        ha, hb = ga + 0.008, gb + 0.008
                    else:
                        ha, hb = ga + cap, gb + cap
                    self.segment('tunnel.wall', xyz(a, fa), xyz(a, ha), xyz(b, hb), xyz(b, fb), True)
                    if is_wall:
                        # Keep the collider on the retaining side of the road.
                        mid = (a + b) / 2
                        n = (b - a)[::-1] * [1, -1] / length
                        if self.shape.contains(sh.Point(mid + n * 0.17)):
                            n = -n
                        if (
                            length > 0.18
                            and max(ga - fa, gb - fb) >= 0.38
                            and self.caps.distance(sh.Point(mid)) > 0.8
                        ):
                            self.boxes.append(
                                (
                                    xyz(mid + n * 0.12, (min(fa, fb) + max(ha, hb)) / 2),
                                    [0.125, (max(ha, hb) - min(fa, fb)) / 2, length / 2],
                                    math.atan2(*(b - a)),
                                )
                            )
                        if (self.profile is not None or self.name.startswith('bus')) and min(
                            ha - fa, hb - fb
                        ) > 1.0:
                            # Cast panel reveal, with a projecting coping along
                            # the open cut and a low concrete maintenance curb.
                            depth = min(0.045, length * 0.15)
                            ends = (b - a) * depth / length
                            pa, pb = a - n * 0.018, a + ends - n * 0.018
                            self.segment(
                                'tunnel.joint', xyz(pa, fa), xyz(pb, fa), xyz(pb, ha), xyz(pa, ha), True
                            )
                            for h1, h2, w in ((fa + 0.23, fb + 0.23, 0.18), (ha, hb, 0.085)):
                                c, e = a - n * w, b - n * w
                                self.segment(
                                    'tunnel.wall', xyz(a, h1), xyz(b, h2), xyz(e, h2), xyz(c, h1), True
                                )
                                self.segment(
                                    'tunnel.wall',
                                    xyz(c, h1),
                                    xyz(e, h2),
                                    xyz(e, h2 - 0.24),
                                    xyz(c, h1 - 0.24),
                                    True,
                                )
                        # Pale wall-foot band and yellow upper delineator.
                        for h, material in ((0.17, 'tunnel.stripe'), (0.62, 'tunnel.yellow')):
                            if min(ha - fa, hb - fb) < h + 0.2:
                                continue
                            c, d = a - n * 0.018, b - n * 0.018
                            self.segment(
                                material,
                                xyz(c, fa + h),
                                xyz(d, fb + h),
                                xyz(d, fb + h + 0.12),
                                xyz(c, fa + h + 0.12),
                                True,
                            )
        for line, count, width in self.paths:
            if not line.intersects(tile_bounds):
                continue
            if self.profile is not None or self.name.startswith('bus'):
                # The soffit follows the terrain and each fixture follows
                # the local heading. Keep it entirely inside the covered area.
                for station in np.arange(5.0, line.length - 2.0, 10.0):
                    lamp = substring(line, station, station + 1.65)
                    if not self.cover.contains(lamp.buffer(0.35)):
                        continue
                    for part, width, drop in (('tunnel.joint', 0.22, 0.61), ('tunnel.light', 0.15, 0.63)):
                        strip = corridor(lamp, width).intersection(tile_bounds)
                        for tri in triangles(strip):
                            self.face(part, [xyz(q, self.ground(*q) - drop) for q in tri], True)
            if count == 0:
                offsets = [-1.76, 1.76]
            else:
                offsets = np.linspace(-width + 0.25, width - 0.25, abs(count) + 1)[1:-1]
            for u in offsets:
                color = 'tunnel.yellow' if count < 0 else 'tunnel.stripe'
                path = line.offset_curve(u)
                for s in np.arange(0.6, path.length, 8.0 if count > 0 else 4.0):
                    stripe = substring(path, s, min(path.length, s + (3.0 if count > 0 else 4.0)))
                    if stripe.geom_type == 'LineString':
                        pave(
                            color,
                            corridor(stripe, 0.07).intersection(shape),
                            lambda p: self.floor(p) + 0.025,
                            0,
                        )
        return self.faces, self.boxes


def cut_faces(faces, area, offset, ground=None):
    """Clip the packed triangles in plan, preserving normals and UV interpolation."""
    x, z, u, v = area.bounds
    q = faces[:, :, PLAN] + offset
    mask = ((q.min(axis=1) < [u, v]) & (q.max(axis=1) > [x, z])).all(axis=1)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return None
    if ground is not None:
        # Some bridge barriers share curb and separator materials. Only
        # subtract pieces of the pre-existing pavement at terrain level.
        centers = q[ids].mean(axis=1)
        grades = np.array([ground(*p) for p in centers])
        ids = ids[faces[ids, :, 1].min(axis=1) < grades + 0.75]
        if not len(ids):
            return None
    tri = q[ids]
    polygons = sh.polygons(tri)
    full = sh.contains(area, polygons)
    partial = ~full & sh.intersects(area, polygons)
    if not (full | partial).any():
        return None
    keep = np.ones(len(faces), bool)
    keep[ids[full | partial]] = False
    extras = []
    for i, shape in zip(ids[partial], polygons[partial]):
        face = faces[i]
        a, b, c = q[i]
        basis = np.array([b - a, c - a])
        if abs(np.linalg.det(basis)) < 1e-7:
            # Vertical curb faces have zero footprint.
            keep[i] = not sh.contains_xy(area, *q[i].mean(axis=0))
            continue
        uv = np.linalg.solve(basis, face[1:] - face[0])
        for piece in triangles(shape.difference(area)):
            vertices = face[0] + (piece - a) @ uv
            if np.dot(np.cross(*np.diff(vertices[:, :3], axis=0)), face[0, 3:6]) < 0:
                vertices = vertices[::-1]
            extras.append(vertices)
    result = faces[keep]
    return np.concatenate((result, extras)) if extras else result


def lower_lanes(packet, offset, groups, approach=None):
    ports = {port['id']: port for port in packet['ports']}
    for lane in packet['lanes']:
        key = lane['id']
        match = re.search(r'-way-(\d+)-', key)
        for group in groups:
            if match and match[1] in group.service:
                line = group.service[match[1]]
                lane['localCenterline'] = [
                    xyz(np.asarray(p) - offset, group.ground(*p) + 0.025).round(3).tolist()
                    for p in line.coords
                ]
                break
            if not (
                (match and match[1] in group.ids)
                or (group.name == 'cad' and '-tm-eldorado-' in key)
                or (approach and approach in key)
                or (group.name == 'sanDiego' and '-tm-c26-sd-' in key)
            ):
                continue
            points = np.asarray(lane['localCenterline'])
            plan = points[:, PLAN] + offset
            if not sh.LineString(plan).intersects(group.shape):
                continue
            line = []
            for p, q in zip(points, points[1:]):
                n = max(1, math.ceil(np.linalg.norm((p - q)[PLAN]) / 3.0))
                line.extend(np.linspace(p, q, n, endpoint=False))
            line.append(points[-1].copy())
            changed = False
            for v in line:
                loc = v[PLAN] + offset
                if sh.contains_xy(group.shape, *loc):
                    v[1] = round(group.floor(loc) + 0.015, 3)
                    changed = True
                elif group.shape.distance(sh.Point(loc)) < 14:
                    f = min(1.0, group.shape.distance(sh.Point(loc)) / 14.0)
                    v[1] = round(v[1] * f + (group.ground(*loc) + 0.02) * (1 - f), 3)
            if changed:
                lane['localCenterline'] = np.round(line, 3).tolist()
                lane['underground'] = True
                for port, v in zip(lane['ports'], (line[0], line[-1])):
                    if port and port in ports:
                        ports[port]['world'][1] = float(v[1])
            break


def rebuild(path, tile, packet, size, groups, add_accessor, write_glb, *, marker=MARK, approach=None):
    doc, raw = read_glb(path)
    if marker in doc.get('extras', {}):
        return 0, 0, 0
    data = bytearray(raw)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    offset = np.array([int(n) * size for n in tile.split('_')])
    bounds = sh.box(*offset, *(offset + size))
    groups = [g for g in groups if g.shape.intersects(bounds)]
    if not groups:
        return 0, 0, 0
    lower_lanes(packet, offset, groups, approach)
    packet['tunnelFloors'] = True
    surface = union([a for g in groups for a in (g.shape, g.service_road)])
    trench = union([g.open for g in groups])
    sh.prepare(surface)
    sh.prepare(trench)
    draws = len(parts)
    delta = 0
    for part in list(parts):
        name = doc['materials'][part['material']]['name']
        if name.startswith('road.') or name in ('ground.sidewalk', 'ground.brickPavers', 'ground.grass'):
            area = surface
        elif name.startswith('ground.'):
            area = trench
        else:
            continue
        v, ids = mesh_arrays(doc, raw, part, scale, origin)
        result = cut_faces(v[ids], area, offset, groups[0].ground if name.startswith('road.') else None)
        if result is None:
            continue
        delta += len(result) - len(ids)
        if len(result):
            append_geometry(doc, data, part, result.reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)
    additions = defaultdict(list)
    physics = packet['physics']
    previous = len(physics)
    fixtures = {
        p['id']
        for p in packet['placements']
        if sh.contains_xy(trench, *(np.array(p['localPosition'])[PLAN] + offset))
    }
    packet['placements'] = [p for p in packet['placements'] if p['id'] not in fixtures]
    physics[:] = [p for p in physics if p['feature'] not in fixtures]
    for group in groups:
        faces, boxes = group.mesh(bounds)
        for name, rows in faces.items():
            additions[name].extend(rows)
        for i, (center, half, angle) in enumerate(boxes):
            ident = f'{tile}-tunnel-{group.name}-{i}'
            center[PLAN] -= offset
            physics.append(
                {
                    'id': 'col-' + ident,
                    'feature': ident,
                    'kind': 'wall',
                    'localCenter': center.round(3).tolist(),
                    'halfExtents': np.round(half, 3).tolist(),
                    'rotationYXZ': [0.0, round(angle, 6), 0.0],
                }
            )
    for name, faces in additions.items():
        if not faces:
            continue
        if name not in materials:
            ref = materials.get(MATERIALS.get(name), materials['road.asphalt'])
            materials[name] = len(doc['materials'])
            material = dict(doc['materials'][ref], name=name)
            if name in ('tunnel.light', 'tunnel.joint'):
                color = [0.93, 0.88, 0.72] if name == 'tunnel.light' else [0.06, 0.058, 0.052]
                material = {
                    'name': name,
                    'pbrMetallicRoughness': {
                        'baseColorFactor': [*color, 1.0],
                        'metallicFactor': 0.0,
                        'roughnessFactor': 0.72,
                    },
                }
                if name == 'tunnel.light':
                    material['emissiveFactor'] = color
            doc['materials'].append(material)
        part = {'material': materials[name], 'mode': 4, 'extras': {marker: True}}
        verts = np.concatenate(faces)
        verts[:, PLAN] = np.clip(verts[:, PLAN] - offset, 0.0, size)
        append_geometry(doc, data, part, verts, origin, scale, add_accessor)
        parts.append(part)
        delta += len(faces)
    doc.setdefault('extras', {})[marker] = [g.name for g in groups]
    write_glb(path, doc, compact_views(doc, data))
    return delta, len(parts) - draws, len(physics) - previous


def apply_tunnels(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if not all(t in indexed for t in TILES):
        return 0, 0
    ways = survey(osm_dir, project)

    def ground(x, z):
        return ground_at(packets, size, step, x, z)

    groups = [Crossing(name, group, ways, ground) for name, group in CHAINS]
    total = added = 0
    for tile in TILES:
        spec = indexed[tile]
        delta, draws, boxes = rebuild(
            output / spec['mesh'], tile, packets[tile], size, groups, add_accessor, write_glb
        )
        spec['triangles'] += delta
        spec['draws'] += draws
        spec['peakCellTriangles'] += max(0, delta)
        total += delta
        added += boxes
    return total, added
