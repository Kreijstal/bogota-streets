"""Carrera 33 and Carrera 28. Join the two raised approaches above the NQS."""

import math
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq
import shapely as sh

from carrera33_paving import chain
from intersection_surfaces import compact_views
from lane_finish import append_geometry
from nqs_calle26 import Deck, xyz, smooth, pt, UP, STRIPE, COLORS, SLAB, CURB, ASPHALT, PARAPET
from nqs_tunnels import surveyed_paths
from regulatory_signage import PLAN, Paint, linear, unit, normal2
from roadside_fixtures import read_glb
from route_grade import ground_at

TILES = ("-1_0", "0_0")
WEST = ("524974083", "24020163")
NORTH = ("541064276", "24020164")
EXIT = ("1050701307", "1050701308")
MARKER = "carrera33Overpass"
ROAD = "bridge.deck.carrera33"
# The two bridge boundary ports are at 6.06 m in the map frame.
TOP = 6.06
HALF = 4.0


class Approach(Deck):
    def __init__(self, ways, keys, ground, paint, colliders):
        self.keys = keys
        self.paint, self.colliders, self.ground = paint, colliders, ground
        axis = chain(ways, keys)
        self.length = axis.length
        self.joint = ways[keys[0]].length
        self.side = {WEST: 1, NORTH: -1, EXIT: 0}[keys]
        # Fit the ramps inside the available space between the busways.
        # At the west fork the two OSM ways share the start node, despite
        # separating into two carriageways. Keep the walls clear of both.
        if keys == WEST:
            shift = PchipInterpolator(
                [0, 44, 74, 114, 141, self.joint, self.length], [0, -4.95, -3.3, -1.4, 0.15, 0, 0]
            )
            self.start, self.end = 42.0, self.length
            slopes = [42.0, self.joint]
            self.piers = [219.05, 264.0]
        elif keys == NORTH:
            shift = PchipInterpolator(
                [0, 35, 69, 105, 121, 151, 179, self.length], [0, -1.0, 0.0, 1.3, 1.42, 0.65, 0, 0]
            )
            self.start, self.end = 31.0, self.length
            slopes = [31.0, 151.0]
            self.piers = [107.0, 142.0, 178.0, 230.0, 263.0, 293.0]
        else:
            shift = lambda s: 0.0
            self.start, self.end = 0.0, 141.0
            slopes = [self.joint, 141.0]
            self.piers = [5.0]
        self.slopes = slopes

        def point(s):
            p = pt(axis, s)
            d = unit(pt(axis, s + 3.0) - pt(axis, s - 3.0))
            return p + normal2(d) * shift(s)

        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(axis.coords), axis=0), axis=1))]
        values = np.unique(np.r_[along, np.arange(7.0, axis.length, 7.0)])
        if self.side:
            values = values[values < axis.length - 19]
            values = np.r_[values, axis.length]
        points = np.array([point(s) for s in values])
        tangents = np.array(
            [unit(point(min(axis.length, s + 4)) - point(max(0.0, s - 4))) for s in values]
        )
        # Each approach takes one side of the common cross section. The
        # outside parapets continue along the two-lane exit without a step.
        merge = unit(np.diff(np.asarray(ways[EXIT[0]].coords), axis=0)[0])
        if self.side:
            points[-1] += self.side * normal2(merge) * HALF / 2
            tangents[-1] = merge
        else:
            tangents[0] = merge
        self.curve = CubicHermiteSpline(values, points, tangents)
        self.direction = self.curve.derivative()
        self.joints = [self.joint]
        if keys == WEST:
            self.joints.extend([219.05, 264.0])
        if keys == NORTH:
            self.joints.extend([142.0, 178.0, 230.0, 263.0])

    def level(self, s, u=0.0):
        # Linear climb with 13 m vertical curves at each end. The drivable
        # surface joins the elevation used by the existing road collision.
        lo, hi = self.slopes
        t = np.clip(s - lo, 0.0, hi - lo)
        run = hi - lo
        ease = 13.0
        if t < ease:
            height = t * t / (2 * ease)
        elif t > run - ease:
            height = run - ease - (run - t) ** 2 / (2 * ease)
        else:
            height = t - ease * 0.5
        blend = height / (run - ease)
        if not self.side:
            blend = 1 - blend
        y = self.ground(self.xy(s, u)) + 0.026
        if self.keys == WEST:
            y += 0.031 * (1 - smooth(s, 43.0, 56.0))
        return float(y + (TOP - y) * blend)

    def half(self, s):
        return HALF - (HALF / 2) * smooth(s, self.length - 49, self.length - 7) if self.side else HALF

    def support(self, s, u, span):
        # The median is 2.6 m wide here. Use a narrower shaft and keep
        # the crosshead high enough for buses on either side.
        if self.keys == WEST and s == self.piers[0]:
            p = self.at(s)
            if self.cross.distance(sh.Point(p[PLAN])) < 0.85:
                raise ValueError("Pier overlaps the TransMilenio lane")
            n = xyz(self.frame(s)[1], 0.0)
            floor = self.ground(p[PLAN])
            shaft = xyz(p[PLAN], floor - 0.12)
            self.beam(SLAB, shaft, p - 1.21 * UP, 0.61, 12)
            self.collision("pier", p - 0.6 * n, p + 0.6 * n, 0.6, floor - 0.05, p[1] - 1.2)
            along = xyz(normal2(self.frame(s)[1]), 0.0)
            for sign in (-1, 1):
                a = p + sign * 0.65 * along
                for i, j, base, end in (
                    (-2.7, -0.71, 1.23, 1.62),
                    (-0.71, 0.71, 1.62, 1.62),
                    (0.71, 2.7, 1.62, 1.23),
                ):
                    self.quad(
                        CURB,
                        a + i * n - base * UP,
                        a + j * n - end * UP,
                        a + j * n - 0.95 * UP,
                        a + i * n - 0.95 * UP,
                        True,
                    )
                    if sign == 1:
                        self.quad(
                            SLAB,
                            p + i * n - base * UP - 0.65 * along,
                            p + j * n - end * UP - 0.65 * along,
                            p + j * n - end * UP + 0.65 * along,
                            p + i * n - base * UP + 0.65 * along,
                            True,
                        )
                q = p + sign * 2.7 * n
                self.quad(
                    CURB,
                    q - 0.65 * along - 0.95 * UP,
                    q + 0.65 * along - 0.95 * UP,
                    q + 0.65 * along - 1.23 * UP,
                    q - 0.65 * along - 1.23 * UP,
                    True,
                )
        else:
            super().support(s, u, span)

    def approach(self):
        # The western fork starts as a single lane beside the outbound
        # bus connection, then fans out before the start of the parapets.
        start = 0.0 if self.keys == WEST else 19.0

        def width(s):
            return 1.88 + 2.12 * smooth(s, 17.0, 42.0) if self.keys == WEST else HALF

        sections = np.linspace(start, self.start, int((self.start - start) / 2) + 1)
        for a, b in zip(sections, sections[1:]):
            u, v = width(a), width(b)
            self.mapped(
                ASPHALT,
                (self.at(a, -u), self.at(a, u), self.at(b, v), self.at(b, -v)),
                [(0, a), (6.9, a), (6.9, b), (0, b)],
            )
            for side in (-1, 1):
                f, g = side * (u - 0.8 * u / HALF), side * (v - 0.8 * v / HALF)
                self.strip(STRIPE, a, b, f - 0.075, f + 0.075, g - 0.075, g + 0.075, 0.02)
            if int(a // 3) % 3 == 0 and u > 3.45:
                self.strip(STRIPE, a, b, -0.075, 0.075, -0.075, 0.075, 0.02)

    def island(self, s, u):
        # The old at-grade asphalt extends across the unused strip on the
        # median side. Delineate the footing with a raised, tapered nose.
        p, n = self.frame(s)
        along = xyz(normal2(n), 0.0)
        lateral = xyz(n, 0.0)
        base = xyz(p + n * u, self.ground(p) + 0.01)
        rim = [
            base + x * lateral + z * along
            for x, z in (
                (-0.32, -5),
                (0.32, -5),
                (1.05, -1.45),
                (1.05, 1.45),
                (0.32, 5),
                (-0.32, 5),
                (-1.05, 1.45),
                (-1.05, -1.45),
            )
        ]
        for a, b in zip(rim, rim[1:] + rim[:1]):
            h = 0.30 * UP
            self.quad(CURB, a - 0.07 * UP, b - 0.07 * UP, b + h, a + h, True)
            self.paint.triangle(CURB, base + h, a + h, b + h)
            self.paint.triangle(CURB, base + h, b + h, a + h)
            length = np.linalg.norm(b - a)
            out = unit(np.cross(b - a, UP))
            if np.dot(out, a - base) < 0:
                out = -out
            self.mapped(
                PARAPET,
                (
                    a + 0.04 * UP + out * 0.006,
                    b + 0.04 * UP + out * 0.006,
                    b + 0.255 * UP + out * 0.006,
                    a + 0.255 * UP + out * 0.006,
                ),
                [(0, 0.17), (length, 0.17), (length, 0.385), (0, 0.385)],
                True,
            )
            self.quad(
                STRIPE,
                a + out * 0.05 + 0.046 * UP,
                b + out * 0.05 + 0.046 * UP,
                b + out * 0.18 + 0.046 * UP,
                a + out * 0.18 + 0.046 * UP,
                True,
            )

    def build(self):
        if self.side:
            self.approach()
        # Include every expansion joint, vertical curve and dash end in
        # the same section table to keep paint on the wearing course.
        stations = sorted(
            set(
                [self.start, self.end, self.joint, *self.slopes]
                + ([self.end - x for x in (2, 4, 6, 8)] if self.side else [])
                + self.joints
                + [
                    s
                    for s in range(0, math.ceil(self.end), 3)
                    if self.start < s < self.end - (8 if self.side else 0)
                ]
            )
        )
        for a, b in zip(stations, stations[1:]):
            if b - a < 0.0001:
                continue
            u, v = self.half(a), self.half(b)
            p, q, r, t = self.at(a, -u), self.at(a, u), self.at(b, v), self.at(b, -v)
            self.mapped(ASPHALT, (p, q, r, t), [(0, a), (6.9, a), (6.9, b), (0, b)])
            wall = b <= self.joint if self.side else a >= self.joint
            if wall:
                self.wall(p, t, a, b)
                self.wall(q, r, a, b)
                for c, d in ((p, t), (q, r)):
                    self.collision(
                        "retaining", c, d, 0.12, self.ground(c[PLAN]) - 0.06, max(c[1], d[1]) - 0.01
                    )
            else:
                self.girder(p, q, r, t)
            # Skip steel joint headers when painting both edge lines.
            aa = a + (0.31 if a in self.joints else 0)
            bb = b - (0.31 if b in self.joints else 0)

            def paint(x, y):
                if aa < bb:
                    self.strip(STRIPE, aa, bb, x - 0.075, x + 0.075, y - 0.075, y + 0.075, 0.017)

            for sign in (-1, 1):
                inside = sign == -self.side
                if inside and a >= self.end - 8:
                    continue
                self.barrier(
                    self.at(a, (u - 0.29) * sign),
                    self.at(b, (v - 0.29) * sign),
                    a,
                    b,
                    cap_start=a == self.start and bool(self.side),
                    cap_end=(not self.side and b == self.end) or (inside and b >= self.end - 8),
                )
                paint(sign * (u - 0.8), sign * (v - 0.8))
            if int(a // 3) % 3 == 0 and (not self.side or b < self.end - 42):
                paint(0, 0)
        # Close retaining walls transversely at the bearing seats.
        self.wall(self.at(self.joint, -HALF), self.at(self.joint, HALF))
        for s in self.joints:
            self.expansion(s, 0.51 - self.half(s), self.half(s) - 0.51)
        for s in self.piers:
            offset = {142.0: -1.0, 178.0: -2.25}.get(s, 0.0) if self.keys == NORTH else 0.0
            self.support(s, offset, min(2.86, 3.88 - abs(offset)))
            if self.keys == NORTH and s <= 230:
                self.island(s, offset)
        for s in np.arange(self.start + 16, self.end - 21, 33):
            sign = self.side or -1
            self.lamp(
                self.at(s, sign * (self.half(s) - 0.29), 0.85), -sign * xyz(self.frame(s)[1], 0), False
            )


def close_merge(west, north):
    """Fill the small wedge between the ends of the two inner parapets."""

    def inside(r, s):
        return r.at(r.end - s, -r.side * r.half(r.end - s))

    # Continue a load-bearing, closed surface to the common cross-section,
    # including a marked neutral area between the two approach lanes.
    for a, b in zip((0, 2, 4, 6), (2, 4, 6, 8)):
        p, q, r, t = inside(west, a), inside(north, a), inside(north, b), inside(west, b)
        pts = (p, q, r, t)
        if np.cross(r - p, t - p)[1] < 0:
            pts = (t, r, q, p)
        west.mapped(ASPHALT, pts, [v[PLAN] for v in pts])
        west.quad(SLAB, *(v - 0.96 * UP for v in reversed(pts)), True)
        if a:
            z = p + (t - p) * 0.18
            w = q + (r - q) * 0.18
            west.quad(STRIPE, p + 0.023 * UP, q + 0.023 * UP, w + 0.023 * UP, z + 0.023 * UP, True)


def fit_lanes(packet, offset, roads):
    """Use one profile for both collision and traffic, including both tile ports."""
    by_way = {l["id"].split("-way-")[-1].split("-")[0]: l for l in packet["lanes"] if "-way-" in l["id"]}
    for r in roads:
        for i, key in enumerate(r.keys):
            if key not in by_way:
                continue
            base = by_way[key]
            # Both incoming branches continue on the exit. Preserve the
            # two tracks so neither jumps across the merge or the tile seam.
            for side in ((r.side,) if r.side else (-1, 1)):
                right = not r.side and side == 1
                lane = base if not right else {**base, "id": base["id"][:-1] + "1"}
                a, b = (r.joint, r.length) if i else (0.0, r.joint)

                def point(s):
                    if r.side:
                        u = (
                            side
                            * 1.6
                            * (1.0 - smooth(s, r.end - 49, r.end - 7))
                            * smooth(s, r.start - 14, r.start + 8)
                        )
                    else:
                        u = side * (2.0 - 0.4 * smooth(s, 0.0, 12.0))
                    return r.at(s, u)

                if r.side and i:
                    mid = brentq(lambda s: point(s)[0], a, b)
                    if offset[0]:
                        b = mid
                    else:
                        a = mid
                if not r.side and i:
                    b = brentq(lambda s: r.xy(s, side * 1.6)[1] - 640.0, a, b) - 1e-6
                steps = np.linspace(a, b, math.ceil((b - a) / 2.5) + 1)
                pts = np.array([point(s) for s in steps])
                pts[:, PLAN] -= offset
                lane.update(trafficCenterline=pts.round(4).tolist(), roadInfill=True)
                # OSM lane endpoints and boundary ports are shared with
                # adjoining tiles. Fit only the interior samples and levels.
                first, last = base["localCenterline"][0][:], base["localCenterline"][-1][:]
                first[1] = round(float(pts[0, 1]), 4)
                last[1] = round(float(pts[-1, 1]), 4)
                if not i or not r.side:
                    lane["localCenterline"] = [
                        first,
                        *np.array([r.at(s) - xyz(offset, 0.0) for s in steps[1:-1]]).round(4).tolist(),
                        last,
                    ]
                else:
                    lane["localCenterline"][0] = first
                    lane["localCenterline"][-1] = last
                if not i:
                    target = by_way[r.keys[1]]["id"]
                    lane["nextInTile"] = [target[:-1] + "1" if right else target]
                elif r.side and not offset[0]:
                    lane["nextInTile"] = [by_way[EXIT[0]]["id"][:-1] + ("1" if side == 1 else "0")]
                if right:
                    packet["lanes"].append(lane)


def clip_tile(tris, east):
    """Clip the deck and steel at x=0 using the same interpolated seam vertices."""
    values = np.asarray(tris)
    sign = 1 if east else -1
    x = values[:, :, 0] * sign
    yield from values[x.min(axis=1) >= 0]
    for tri in values[(x.min(axis=1) < 0) & (x.max(axis=1) > 0)]:
        corners = []
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            if a[0] * sign >= 0:
                corners.append(a)
            if a[0] * b[0] < 0:
                cut = a + (b - a) * a[0] / (a[0] - b[0])
                cut[0] = 0
                corners.append(cut)
        for i in range(2, len(corners)):
            yield np.array([corners[0], corners[i - 1], corners[i]])


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if not all(t in packets for t in TILES):
        return
    paths = {}
    for t in TILES:
        paths.update(surveyed_paths(osm_dir / f"candelaria_{t}.osm", WEST + NORTH + EXIT, project))
    ground = lambda p: ground_at(packets, size, step, *p)
    paint, colliders = Paint(), []
    roads = [Approach(paths, keys, ground, paint, colliders) for keys in (WEST, NORTH, EXIT)]
    lower = {
        "1025049609": 3.7,
        "1025049610": 3.7,
        "628481318": 3.4,
        "834798735": 1.75,
        "941353450": 5.1,
        "1006826689": 5.1,
        "1006826687": 3.4,
        "1006826688": 1.8,
        "589678023": 3.7,
    }
    routes = surveyed_paths(osm_dir / "candelaria_-1_0.osm", lower, project)
    clearance = sh.union_all([line.buffer(lower[key]) for key, line in routes.items()])
    for road in roads:
        road.cross = clearance
        road.build()
    close_merge(roads[0], roads[1])
    for tile in TILES:
        packet, spec = packets[tile], indexed[tile]
        path = output / spec["mesh"]
        doc, raw = read_glb(path)
        if MARKER in doc.get("extras", {}):
            continue
        east = tile == TILES[1]
        offset = np.array([0 if east else -size, 0])
        node = doc["nodes"][0]
        origin, scale = map(np.asarray, (node["translation"], node["scale"]))
        parts = doc["meshes"][node["mesh"]]["primitives"]
        data = bytearray(raw)
        delta = 0
        for mat, faces in paint.parts.items():
            batch = list(clip_tile(faces, east))
            if not batch:
                continue
            part = dict(material=len(doc["materials"]), mode=4)
            vertices = np.concatenate(batch)
            vertices[:, PLAN] -= offset
            color = linear(COLORS.get(mat, (200, 200, 200)))
            doc["materials"].append(
                dict(
                    name=ROAD if mat == ASPHALT else f"carrera33.{mat}",
                    pbrMetallicRoughness=dict(
                        baseColorFactor=[*color, 1.0], metallicFactor=0.0, roughnessFactor=0.88
                    ),
                    extras=dict(
                        roadInfill=True, corridorSurface="nqs.asphalt" if mat == ASPHALT else mat
                    ),
                )
            )
            if mat in (SLAB, CURB):
                # Allow indirect light on shaded bearings and soffit panels.
                doc["materials"][-1].update(emissiveFactor=[0.115, 0.11, 0.102], doubleSided=True)
                doc["materials"][-1]["extras"]["rampAbutments"] = True
            append_geometry(doc, data, part, vertices, origin, scale, add_accessor)
            parts.append(part)
            delta += len(batch)
            spec["draws"] += 1
        doc.setdefault("extras", {})[MARKER] = list(WEST + NORTH + EXIT)
        write_glb(path, doc, compact_views(doc, data))
        spec["triangles"] += delta
        spec["peakCellTriangles"] += delta
        for i, (kind, center, half, yaw) in enumerate(colliders):
            if (center[0] >= 0) != east:
                continue
            ident = f"carrera33-{kind}-{i}"
            packet["physics"].append(
                dict(
                    id="col-" + ident,
                    feature=ident,
                    kind=kind,
                    roadInfill=True,
                    localCenter=(center - xyz(offset, 0.0)).round(4).tolist(),
                    halfExtents=np.round(half, 4).tolist(),
                    rotationYXZ=[0.0, round(yaw, 6), 0.0],
                )
            )
        fit_lanes(packet, offset, roads)
