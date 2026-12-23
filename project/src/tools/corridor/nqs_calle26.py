"""Reconcile the two busways, general lanes and loop of the NQS at Calle 26.

The OSM bridge tags stop at different joints. Build one cross-section through
them all. Stations run south on 143793311 from its northern joint. Distances
and levels in metres, all bearings and ramp profiles fitted to the game DEM.
"""

from functools import lru_cache
import math
import re
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
import shapely as sh
from shapely.ops import substring

import xml.etree.ElementTree as ET
from bridge_finishes import bake
from footbridge_review import source_module
from tunnel_calle26 import cut_faces, triangles
from footbridge_landings import deck_strip, add_deck, profiles, add_pier
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from nqs_tunnels import surveyed_paths
from regulatory_signage import Paint, WHITE, YELLOW, PLAN, unit, normal2, linear
from roadside_fixtures import read_glb, SurfaceIndex, read_surfaces
from route_grade import ground_at

TILE = "-1_1"
MARKER = "calle26NqsDeck"
BUS_S = (1006826684, 143793311, 1510990663)
BUS_N = (1510576144, 143793354, 1510990662)
SOUTH = (89725040, 24157165, 1008972712, 1008972713, 1154793488, 814671764, 939540078)
NORTH = (24157164, 24157162, 814671763, 344882128, 541066810)
LOOP, SPLIT = 24157166, 908389539
WALKS = (553430713, 183679480, 183679482, 532774628)
STAIRS = (354081533, 553430718, 553430721, 183679479, 183679481)
LOWER = (827169943, 1067962788, 231044793, 1510576145, 1510576147, 640076797, 1565640646)
BEDS = (1005295786, 1005295787)
NEXT_WALK = 188700588
SURVEY = BEDS + BUS_S + BUS_N + SOUTH + NORTH + WALKS + STAIRS + LOWER + (LOOP, SPLIT, NEXT_WALK)
ASPHALT, BUS = "bridge.deck.asphalt", "bridge.deck.busway"
SLAB, CURB, STEEL = "road.separator", "road.curb", "station.steel"
BLACK, JOINT_STEEL = "bridge.joint", "bridge.joint.steel"
PARAPET, WALL, RAIL, POLE = "nqs.parapet", "nqs.retaining", "nqs.rail", "nqs.post"
STRIPE, EDGE = "nqs.white", "nqs.yellow"
JOINTS = (78, 106, 138, 170, 192)
UP = np.array([0.0, 1.0, 0.0])
COLORS = {
    "nqs.blade": (105, 134, 57),
    "nqs.flower": (135, 125, 225),
    "bridge.foliage": (72, 103, 54),
    BLACK: (32, 31, 31),
    JOINT_STEEL: (173, 166, 152),
    RAIL: (224, 165, 49),
    POLE: (102, 102, 98),
    STRIPE: (254, 254, 254),
    EDGE: (255, 204, 41),
}


def xyz(p, y):
    return np.array([p[0], y, p[1]])


def smooth(s, a, b):
    t = min(1.0, max(0.0, (s - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def pt(line, distance):
    return np.asarray(line.interpolate(max(distance, 0.0)).coords[0])


def join(ways, keys, reverse=False):
    return sh.LineString([p for k in keys for p in list(ways[k].coords)[:: -1 if reverse else 1]])


class Deck:
    def __init__(self, ways, ground, road):
        self.ways, self.ground, self.road = ways, ground, road
        self.paint = Paint()
        self.colliders = []
        self.axis = join(ways, BUS_S)
        self.start = ways[BUS_S[0]].length
        # Round the surveyed polyline vertices over a bus wheelbase. Connecting
        # independent offsets to the raw nodes creates cracks on the outside.
        nodes = np.arange(-140.0, 431.0, 12.0)
        self.curve = CubicSpline(nodes, [pt(self.axis, self.start + s) for s in nodes])
        self.direction = self.curve.derivative()
        self.spread = PchipInterpolator(
            [-120, -90, -50, -15, 20, 90, 160, 230, 260, 290, 320, 350, 380, 410],
            [11.9, 9.95, 7.1, 6.1, 5.1, 4.55, 4.36, 4.55, 4.55, 5.55, 7.7, 10.2, 12.6, 16.3],
        )
        self.north_end, self.south_end = -112, 400
        # Fit a crest above the outermost through lanes of Calle 26. The
        # abutments must be off the lower pavement, including the two busways.
        self.top = (
            max(ground(self.xy(s, u)) for s in range(108, 171, 3) for u in (-17.0, -10.0, 0.0, 7.0, 13.0))
            + 6.12
        )
        self.grade = CubicHermiteSpline(
            [-112.0, -76.0, 30.0, 114.0, 150.0, 186.0, 244.0],
            [
                ground(self.xy(-112.0)) + 0.07,
                ground(self.xy(-76.0)) + 0.76,
                self.top - 4.85,
                self.top,
                self.top - 0.1,
                self.top - 2.28,
                ground(self.xy(244.0)) + 0.07,
            ],
            [0.04, 0.077, 0.081, 0.004, -0.021, -0.077, 0.002],
        )
        self.loop = ways[LOOP]
        self.walk = sh.union_all([ways[k] for k in WALKS + STAIRS])
        self.cross = sh.union_all(
            [
                ways[k].buffer(3.0 if k in (1510576145, 1510576147) else 2.45 if k == 1565640646 else 5.8)
                for k in LOWER
            ]
        )
        self.mouth = {}
        self.strips = []
        self.previous_light = None

    @lru_cache(maxsize=4096)
    def frame(self, s):
        return self.curve(s), normal2(unit(self.direction(s)))

    def xy(self, s, u=0.0):
        p, n = self.frame(s)
        return p + n * u

    def along(self, p):
        s = self.axis.project(sh.Point(p)) - self.start
        if s < -130.0 or s > 415.0:
            return s
        # Project onto the fitted curve, including the bends at the abutments.
        for _ in range(3):
            q, n = self.frame(s)
            s += (q - p) @ normal2(n)
        return s

    def level(self, s, u=0.0):
        ground = self.ground(self.xy(s, u))
        if s >= 244.0 or s <= -112.0:
            return ground + 0.07
        blend = smooth(s, -112.0, -66.0) * smooth(s, 244.0, 214.0)
        return max(ground + 0.07, self.grade(s) * blend + (1 - blend) * (ground + 0.07))

    def at(self, s, u=0.0, lift=0.0):
        return xyz(self.xy(s, u), self.level(s, u) + lift)

    @lru_cache(maxsize=2048)
    def widths(self, s, side):
        # A jersey median, a transit lane either side, low delineators and
        # three through lanes in each direction as seen from the CAD approach.
        gap = float(self.spread(s))
        offset = 0.0 if side > 0 else gap
        inner = offset + 2.08
        outer = inner + 10.35
        if side > 0:
            outer += 2.05 * smooth(s, -45.0, -112.0) + 1.65 * smooth(s, 282.0, 335.0)
        else:
            outer += 1.1 * smooth(s, -35.0, -105.0) + 1.65 * smooth(s, 255.0, 310.0)
        return offset, inner, outer

    def quad(self, material, a, b, c, d, both=False):
        for points in ((a, b, c, d), (d, c, b, a)) if both else ((a, b, c, d),):
            start = len(self.paint.parts[material])
            self.paint.quad(material, *points)
            if material in (CURB, SLAB):
                for face in self.paint.parts[material][start:]:
                    if abs(face[0, 4]) < 0.7:
                        face[:, 6:] = np.column_stack(
                            (face[:, 0] * face[0, 5] - face[:, 2] * face[0, 3], face[:, 1])
                        )

    def mapped(self, material, corners, uv, both=False):
        # Keep the metre coordinates continuous around curves, even at a
        # triangular exit taper where one of the two faces degenerates.
        for indices in ((0, 1, 2), (0, 2, 3)):
            for face in (indices, indices[::-1]) if both else (indices,):
                batch = self.paint.parts[material]
                first = len(batch)
                self.paint.triangle(material, *(corners[i] for i in face))
                if len(batch) > first:
                    batch[-1][:, 6:] = [uv[i] for i in face]

    def strip(self, material, a, b, lo, hi, lo1, hi1, lift=0.0):
        p, q, r, t = self.at(a, lo, lift), self.at(a, hi, lift), self.at(b, hi1, lift), self.at(b, lo1, lift)
        if material in (BUS, ASPHALT):
            # One track per busway. The general lanes take three tracks.
            # Offset the two directions so cracks never mirror across
            # the median or reappear in the adjacent traffic stream.
            side = -1 if lo + hi < -float(self.spread(a)) else 1

            def uv(s, v):
                offset, inner, edge = self.widths(s, side)
                if material == BUS:
                    track = (v + offset + 1.9) * (3.45 / 3.98)
                    return (track if side > 0 else track + 6.90, 1.13 * s + 6.4 * side)
                return ((abs(v) - inner) * 10.35 / (edge - inner), s if side > 0 else s * 0.94 + 11.6)

            self.mapped(material, (p, q, r, t), [uv(a, lo), uv(a, hi), uv(b, hi1), uv(b, lo1)])
        else:
            self.quad(material, p, q, r, t)
        if material in (ASPHALT, BUS, CURB, "ground.grass"):
            self.strips.append(sh.Polygon(np.array([p, q, r, t])[:, PLAN]))

    def stripe(self, material, a, b, u, v, width=0.15):
        # No paint on the steel or the patched header.
        du = (v - u) / (b - a)
        if a in JOINTS:
            a, u = a + 0.31, u + 0.31 * du
        if b in JOINTS:
            b, v = b - 0.31, v - 0.31 * du
        self.strip(material, a, b, u - width / 2, u + width / 2, v - width / 2, v + width / 2, 0.016)

    def collision(self, kind, a, b, radius, bottom, top):
        d = (b - a)[PLAN]
        if np.linalg.norm(d) < 0.05 or top <= bottom:
            return
        c = (a + b) * 0.5
        c[1] = (bottom + top) * 0.5
        self.colliders.append(
            (kind, c, [radius, (top - bottom) * 0.5, np.linalg.norm(d) * 0.5], math.atan2(*d))
        )

    def beam(self, material, a, b, radius, sides=6):
        d = unit(b - a)
        n = unit(np.cross(d, UP if abs(d[1]) < 0.98 else [1.0, 0.0, 0.0]))
        m = np.cross(d, n)
        rings = [radius * (n * math.cos(t) + m * math.sin(t)) for t in np.arange(sides) * math.tau / sides]
        for x, y in zip(rings, rings[1:] + rings[:1]):
            self.quad(material, a + x, a + y, b + y, b + x)

    def barrier(
        self, a, b, station, end, hazard=False, center=False, cap_start=False, cap_end=False, normals=None
    ):
        # Three profiles in the same texture. Keep the stripe phase along
        # the curve and use shared endpoint normals so the caps meet.
        n, n_end = normals or (xyz(self.frame(station)[1], 0), xyz(self.frame(end)[1], 0))
        base = 0.1 + (0 if hazard else 1 if center else 2) * 1.125
        section = [
            (-0.29, -0.03),
            (-0.29, 0.17),
            (-0.16, 0.47),
            (-0.13, 0.91),
            (0.13, 0.91),
            (0.16, 0.47),
            (0.29, 0.17),
            (0.29, -0.03),
        ]
        for (u, y), (v, z) in zip(section, section[1:]):
            p, q = a + v * n + z * UP, b + v * n_end + z * UP
            r, t = b + u * n_end + y * UP, a + u * n + y * UP
            if y == z:
                self.quad(CURB, p, q, r, t)
            else:
                self.mapped(
                    PARAPET,
                    (p, q, r, t),
                    [(station, base + z), (end, base + z), (end, base + y), (station, base + y)],
                )
        for p, cap, direction in ((a, cap_start, n), (b, cap_end, n_end)):
            if cap:
                for (u, y), (v, z) in zip(section[:3], section[1:4]):
                    self.quad(
                        CURB,
                        p + u * direction + UP * y,
                        p - u * direction + UP * y,
                        p - v * direction + UP * z,
                        p + v * direction + UP * z,
                        True,
                    )
        self.collision("separator", a, b, 0.275, min(a[1], b[1]) - 0.05, max(a[1], b[1]) + 0.9)

    def expansion(self, s, left, right):
        # Preserve the continuous collision slab. The rubber strip sits
        # between two proud steel nosings in the lighter patching concrete.
        edges = [
            (-0.29, 0.019),
            (-0.105, 0.021),
            (-0.087, 0.028),
            (-0.048, 0.028),
            (-0.041, 0.018),
            (0.041, 0.018),
            (0.048, 0.028),
            (0.087, 0.028),
            (0.105, 0.021),
            (0.29, 0.019),
        ]
        for mat, (x, y), (z, h) in zip(
            (SLAB, POLE, JOINT_STEEL, POLE, BLACK, POLE, JOINT_STEEL, POLE, SLAB), edges, edges[1:]
        ):
            self.quad(
                mat,
                self.at(s + x, left, y),
                self.at(s + x, right, y),
                self.at(s + z, right, h),
                self.at(s + z, left, h),
            )
        for x in (-0.068, 0.068):
            for u in np.arange(left + 0.2, right - 0.1, 0.48):
                self.strip(
                    BLACK, s + x - 0.012, s + x + 0.012, u - 0.012, u + 0.012, u - 0.012, u + 0.012, 0.031
                )

    def girder(self, a, b, c, d, low=False):
        # Ordered across, then along. The underside faces the lower road.
        thick = 0.58 if low else 0.96
        self.quad(SLAB, d - UP * thick, c - UP * thick, b - UP * thick, a - UP * thick)
        for p, q in ((a, d), (c, b)):
            self.quad(CURB, p, q, q - UP * 0.29, p - UP * 0.29, True)
            self.quad(SLAB, p - UP * 0.29, q - UP * 0.29, q - UP * thick, p - UP * thick, True)

    def wall(self, a, b, station=0.0, end=None):
        ga, gb = self.ground(a[PLAN]), self.ground(b[PLAN])
        if max(a[1] - ga, b[1] - gb) < 0:
            return
        if end is None:
            end = station + np.linalg.norm(b - a)
        ga, gb = min(ga, a[1]), min(gb, b[1])
        self.mapped(
            WALL,
            (a, b, xyz(b[PLAN], gb - 0.25), xyz(a[PLAN], ga - 0.25)),
            [(station, a[1] - ga + 0.25), (end, b[1] - gb + 0.25), (end, 0), (station, 0)],
            True,
        )

    def lamp(self, p, n, double=True):
        top = p + UP * 9.3
        self.beam(POLE, p, p + UP * 1.4, 0.115, 8)
        self.beam(POLE, p + UP * 1.4, top, 0.078, 8)
        for side in (1, -1) if double else (1,):
            tip = top + side * n * 2.85 + UP * 0.84
            self.beam(POLE, top - UP * 0.38, tip, 0.043)
            self.beam(POLE, top - UP * 0.95, top + side * n * 1.15 + UP * 0.11, 0.024, 4)
            self.beam(BLACK, tip - side * n * 0.28, tip + side * n * 0.55, 0.108)
            self.beam(STEEL, tip - side * n * 0.18 - UP * 0.08, tip + side * n * 0.46 - UP * 0.08, 0.069)
        if double:
            if self.previous_light is not None:
                last = self.previous_light
                for t in np.linspace(0, 1, 7)[1:]:
                    v = self.previous_light * (1 - t) + top * t - UP * (2.9 * t * (1 - t))
                    self.beam(BLACK, last, v, 0.016, 4)
                    last = v
            self.previous_light = top

    def divider(self, a, b, n, station):
        # Low, separated lane blocks with gaps for drainage.
        p = a + (b - a) * (0.17 if station in JOINTS else 0.10)
        q = b - (b - a) * (0.17 if station + 2 in JOINTS else 0.10)
        for sign in (-1, 1):
            self.quad(
                CURB,
                p + n * 0.14 * sign,
                q + n * 0.14 * sign,
                q + n * 0.09 * sign + UP * 0.13,
                p + n * 0.09 * sign + UP * 0.13,
                True,
            )
        if station % 4 == 0:
            for t, shift in ((p, 0.027), (q, -0.027)):
                c = t + unit(q - p) * shift + UP * 0.135
                v = unit(q - p) * 0.026
                self.quad(EDGE, c - n * 0.059 - v, c + n * 0.059 - v, c + n * 0.059 + v, c - n * 0.059 + v)
        for t in (p, q):
            self.quad(
                CURB, t - n * 0.14, t + n * 0.14, t + n * 0.09 + UP * 0.13, t - n * 0.09 + UP * 0.13, True
            )
        self.quad(
            CURB,
            p - n * 0.09 + UP * 0.13,
            p + n * 0.09 + UP * 0.13,
            q + n * 0.09 + UP * 0.13,
            q - n * 0.09 + UP * 0.13,
        )

    def median_slab(self):
        # Both BRT lanes and the median share the structural slab. The curb
        # and grass meshes alone cannot support wheels at the inside of a bend.
        for a in range(self.north_end, self.south_end, 2):
            b = a + 2
            ca, cb = -float(self.spread(a)) * 0.5, -float(self.spread(b)) * 0.5
            self.strip(BUS, a, b, 2 * ca + 1.9, ca, 2 * cb + 1.9, cb)
            self.strip(BUS, a, b, ca, -1.9, cb, -1.9)

    def carriageway(self):
        self.median_slab()
        for a in range(self.north_end, self.south_end, 2):
            b = a + 2
            n = xyz(self.frame(a + 1)[1], 0.0)
            ca, cb = -float(self.spread(a)) * 0.5, -float(self.spread(b)) * 0.5
            # Fill the widening median on the approaches, kept below the caps.
            for side in (1, -1):
                bus, inner, edge = self.widths(a, side)
                bus1, inner1, edge1 = self.widths(b, side)
                end, end1 = -ca - 1.9, -cb - 1.9
                lo, lo1 = side * ca + end, side * cb + end1

                def band(mat, u, v, w, x, h=0.0):
                    if side > 0:
                        self.strip(mat, a, b, u, v, w, x, h)
                    else:
                        self.strip(mat, a, b, -v, -u, -x, -w, h)

                band(BUS, lo, inner, lo1, inner1)
                if a < 322:
                    band(ASPHALT, inner, edge, inner1, edge1)
                if min(end, end1) > 1.24:
                    band("ground.grass", side * ca, lo - 0.18, side * cb, lo1 - 0.18, 0.14)
                    band(CURB, lo - 0.18, lo, lo1 - 0.18, lo1, 0.16)
                    p, q = self.at(a, side * lo), self.at(b, side * lo1)
                    self.quad(CURB, p, q, q + UP * 0.16, p + UP * 0.16, True)
                else:
                    band(CURB, side * ca, lo, side * cb, lo1, 0.06)
                self.stripe(EDGE, a, b, side * (inner + 0.18), side * (inner1 + 0.18), 0.12)
                self.divider(self.at(a, side * inner), self.at(b, side * inner1), n, a)
                if 322 <= a:
                    continue
                if (a + 112) % 10 < 4:
                    for lane in (1, 2):
                        f = lane / 3
                        self.stripe(
                            STRIPE,
                            a,
                            b,
                            side * (inner + (edge - inner) * f),
                            side * (inner1 + (edge1 - inner1) * f),
                        )
                mouth = side > 0 and (146 <= a < 182 or 224 <= a < 282)
                if not mouth:
                    self.stripe(STRIPE, a, b, side * (edge - 0.63), side * (edge1 - 0.63))
                    if -62 <= a < 240:
                        self.barrier(
                            self.at(a, side * (edge - 0.28)),
                            self.at(b, side * (edge1 - 0.28)),
                            a,
                            b,
                            cap_start=a == -62 or side > 0 and a == 182,
                            cap_end=b == 240 or side > 0 and b in (146, 224),
                        )
                if -110 <= a < 242:
                    p, q = self.at(a, side * edge), self.at(b, side * edge1)
                    if a < 74 or a >= 194:
                        self.wall(p - 0.96 * UP, q - 0.96 * UP, a, b)
            if a < 388:
                self.barrier(
                    self.at(a, ca),
                    self.at(b, cb),
                    a,
                    b,
                    center=True,
                    cap_start=a == self.north_end,
                    cap_end=b == 388,
                )
            if (a + 74) % 38 == 0:
                self.lamp(self.at(a, ca), n)
            if -100 <= a < 240:
                left, right = -self.widths(a, -1)[2], self.widths(a, 1)[2]
                left1, right1 = -self.widths(b, -1)[2], self.widths(b, 1)[2]
                self.girder(self.at(a, left), self.at(a, right), self.at(b, right1), self.at(b, left1))
                if a in (74, 194):
                    self.wall(self.at(a, left), self.at(a, right))
                if a in JOINTS:
                    for side in (1, -1):
                        edge = self.widths(a, side)[2]
                        u, v = sorted((ca, side * edge))
                        self.expansion(a, u, v)

    def exit(self, wid):
        loop = wid == LOOP
        line = self.ways[wid]
        start, fork, run, half = (146, 182, 25.0, 3.55) if loop else (224, 282, 40.0, 3.4)
        width = 8.7 if loop else 7.5
        outside = (
            PchipInterpolator([146, 158, 168, 176, 182], [0.0, 0.78, 3.0, 5.8, width])
            if loop
            else (PchipInterpolator([224, 240, 258, 270, 282], [0.0, 0.8, 2.9, 5.1, width]))
        )

        def flank(s):
            return self.widths(s, 1)[2] + outside(s)

        traffic = []
        for a in range(start, fork, 2):
            b = a + 2
            edge = self.widths(a, 1)[2]
            edge1 = self.widths(b, 1)[2]
            u, v = flank(a), flank(b)
            self.strip(ASPHALT, a, b, edge, u, edge1, v)
            if a in JOINTS:
                self.expansion(a, edge, u)
            self.stripe(STRIPE, a, b, u - 0.6, v - 0.6)
            if a >= fork - 14:
                self.stripe(STRIPE, a, b, edge - 0.63, edge1 - 0.63)
            elif u - edge > 0.75 and (a - start) % 6 == 0:
                self.stripe(STRIPE, a, b, edge - 0.6, edge1 - 0.6)
            if not loop and fork - 6 <= a < fork - 2:
                # The second lane develops at the fork.
                self.stripe(STRIPE, a, b, (u + edge) / 2, (v + edge1) / 2)
            if loop:
                self.girder(self.at(a, edge), self.at(a, u), self.at(b, v), self.at(b, edge1), True)
                self.barrier(self.at(a, u - 0.27), self.at(b, v - 0.27), a, b, a >= 166)
            traffic.append(self.at(a, u - 2.25 if loop else u - 2.0))
        # Steer from the outer lane into the mapped exit before the concrete
        # nose. Keep the two sides at the same grade throughout the gore.
        self.mouth[wid] = traffic
        first = self.widths(fork, 1)[2]
        initial = self.at(fork, first + width * 0.5)
        height = (
            CubicHermiteSpline(
                [run, line.length - 12.0, line.length],
                [
                    initial[1],
                    self.ground(pt(line, line.length - 12.0)) + 0.38,
                    self.ground(pt(line, line.length)) + 0.06,
                ],
                [-0.068, -0.052, 0.0],
            )
            if loop
            else None
        )

        def vertex(d, u):
            pos = pt(line, d)
            n = normal2(unit(pt(line, d + 3) - pt(line, d - 3)))
            f = smooth(d, run, run + 15)
            p = pos + n * (u * (half * f + width * 0.5 * (1.0 - f)))
            p += (initial[PLAN] - pt(line, run)) * (1.0 - f)
            p += (self.frame(fork)[1] - n) * (u * width * 0.5) * (1.0 - f)
            y = height(d) if loop else self.ground(p) + 0.07
            return xyz(p, y)

        length = line.length - run
        distances = np.linspace(run, line.length, 1 + math.ceil(length / 1.8))
        for i, (a, b) in enumerate(zip(distances, distances[1:])):
            p, q, r, t = vertex(a, -1), vertex(a, 1), vertex(b, 1), vertex(b, -1)
            self.mapped(ASPHALT, (p, q, r, t), [(0, a), (6.90, a), (6.90, b), (0, b)])
            self.strips.append(sh.Polygon(np.array([p, q, r, t])[:, PLAN]))
            traffic.append(vertex(a, 0.47 * smooth(a, line.length, line.length - 19.0)))

            def mark(u, v):
                dy = UP * 0.019
                self.quad(
                    STRIPE,
                    vertex(a, u - 0.02) + dy,
                    vertex(a, u + 0.02) + dy,
                    vertex(b, v + 0.02) + dy,
                    vertex(b, v - 0.02) + dy,
                )

            if loop:
                self.girder(p, q, r, t, True)
                mark(0.0, 0.0)
                if i % 4 == 0 and a < line.length - 10:
                    dy = UP * 0.021
                    self.quad(
                        STRIPE,
                        vertex(a, -0.83) + dy,
                        vertex(a + 2.3, -0.022) + dy,
                        vertex(a + 3.68, -0.022) + dy,
                        vertex(a + 1.38, -0.83) + dy,
                    )
                # A continuous yellow handrail follows the raised side of
                # the loop alongside the pedestrian descent.
                if a < line.length - 3:
                    start_post, end_post = vertex(a, 0.92), vertex(b, 0.92)
                    self.beam(RAIL, start_post + UP * 1.13, end_post + UP * 1.13, 0.043)
                    self.beam(RAIL, start_post + UP * 0.90, start_post + UP * 1.13, 0.031, 4)
                    if b >= line.length - 3:
                        self.beam(RAIL, end_post + UP * 0.90, end_post + UP * 1.13, 0.031, 4)
                if i % 17 == 0 and a < line.length - 18:
                    self.lamp(vertex(a, 0.92), unit(p - q), False)
                for side in (-1, 1):
                    if a < line.length - 3:
                        self.barrier(
                            vertex(a, 0.92 * side),
                            vertex(b, 0.92 * side),
                            fork + a - run,
                            fork + b - run,
                            hazard=True,
                            normals=(unit(q - p), unit(r - t)),
                            cap_start=i == 0,
                            cap_end=b >= line.length - 3,
                        )
                    self.wall(vertex(a, side) - 0.58 * UP, vertex(b, side) - 0.58 * UP, a, b)
            else:
                # Give the fork a single taper running out from the nose.
                if i >= 4:
                    mark(-0.94, -0.94)
                if 2 <= i % 5 < 4:
                    mark(0.0, 0.0)
                if a < line.length - 9:
                    mark(0.94, 0.94)
        traffic.append(vertex(line.length, 0.0))
        if loop:
            # The slip road continues at grade over a marked crossing, then
            # merges onto Calle 26. The tagged bridge ends before that node.
            tail = self.ways[1565640646]

            def join_point(d, u):
                pos = pt(tail, d)
                n = normal2(unit(pt(tail, d + 2.0) - pt(tail, d - 2.0)))
                p = pos + n * u * (half - 1.1 * smooth(d, 0.0, 20.0))
                return xyz(p, self.ground(p) + 0.056)

            a, b = vertex(line.length, -1.0), vertex(line.length, 1.0)
            for d in np.linspace(0.0, tail.length, 22)[1:]:
                c, e = join_point(d, 1.0), join_point(d, -1.0)
                self.quad(ASPHALT, a, b, c, e)
                self.strips.append(sh.Polygon(np.array([a, b, c, e])[:, PLAN]))
                a, b = e, c
            for u in np.linspace(-0.85, 0.85, 7):
                self.quad(
                    STRIPE,
                    *(
                        join_point(d, v) + UP * 0.019
                        for d, v in ((8.0, u - 0.075), (8.0, u + 0.075), (11.0, u + 0.075), (11.0, u - 0.075))
                    ),
                )

    def support(self, s, u, span):
        base = self.xy(s, u)
        g = self.ground(base)
        y = self.level(s, u)
        n = xyz(self.frame(s)[1], 0.0)
        d = xyz(normal2(self.frame(s)[1]), 0.0)
        if self.cross.distance(sh.Point(base)) < 1.6:
            raise ValueError(f"Footing inside lower carriageway {s} {u}")
        # Oblong tapered hammerheads with a bearing plate under the girder.
        center = xyz(base, y)
        self.beam(SLAB, xyz(base, g - 0.21), center - 1.42 * UP, 0.8, 12)
        self.collision("pier", center - 0.76 * d, center + 0.76 * d, 0.79, g - 0.2, y - 1.42)
        for side in (1, -1):
            a = center + side * d * 0.75
            for x1, x2, bottom1, bottom2 in (
                (-span, -1.05, 1.51, 2.19),
                (-1.05, 1.05, 2.19, 2.19),
                (1.05, span, 2.19, 1.51),
            ):
                self.quad(
                    CURB,
                    a + x1 * n - UP * bottom1,
                    a + x2 * n - UP * bottom2,
                    a + x2 * n - UP * 0.95,
                    a + x1 * n - UP * 0.95,
                    True,
                )
                self.quad(
                    SLAB,
                    center + x1 * n - UP * bottom1 - d * 0.75,
                    center + x2 * n - UP * bottom2 - d * 0.75,
                    center + x2 * n - UP * bottom2 + d * 0.75,
                    center + x1 * n - UP * bottom1 + d * 0.75,
                    True,
                )
            tip = center + side * span * n
            self.quad(
                CURB,
                tip - d * 0.75 - UP * 1.51,
                tip + d * 0.75 - UP * 1.51,
                tip + d * 0.75 - UP * 0.95,
                tip - d * 0.75 - UP * 0.95,
                True,
            )

    def supports(self):
        for s in (80, 105, 176, 190):
            for u in (-12.0, -2.0, 7.0):
                self.support(s, u, 4.45)
        for u in (-12.0, -2.0, 7.0):
            for s in range(136, 150):
                point = self.xy(s, u)
                if self.cross.distance(sh.Point(point)) > 2.2 and not len(self.road.heights(point)):
                    self.support(s, u, 4.25)
                    break

    def pedestrians(self):
        # The park paths, loop and stairs are tagged as bridges even on the
        # ground. The ends actually return to path nodes on each side.
        profiles_by_id = {}
        for wid in WALKS + STAIRS:
            path = self.ways[wid]
            dist, points = profiles(np.asarray(path.coords), 2.25)
            ground = np.array([self.ground(p) + 0.17 for p in points])
            length = path.length
            if wid in WALKS:
                low, high = 0.0, length
                if wid == 553430713:
                    low, high = 109.0, length - 121.0
                elif wid == 183679480:
                    low, high = 0.0, length - 125.0
                elif wid == 183679482:
                    low, high = length - 22.0, length
                if wid == 532774628:
                    y = ground[0] + (ground[-1] - ground[0]) * dist / length
                    y += (self.top - 0.62 - ground[0]) * (1.0 - dist / length)
                else:
                    y = np.interp(
                        dist,
                        [0.0, low, high, length],
                        [ground[0], self.top - 0.62, self.top - 0.62, ground[-1]],
                    )
                    if low == 0.0:
                        y[0] = self.top - 0.62
                    if high == length:
                        y[-1] = self.top - 0.62
                h = np.maximum(ground, y)
                profiles_by_id[wid] = (dist, h)
                if wid == WALKS[0]:
                    self.foot_profile = dist, h
            else:
                h = ground.copy()
                for i in [0, -1]:
                    for main, (s, levels) in profiles_by_id.items():
                        path2 = self.ways[main]
                        if path2.distance(sh.Point(points[i])) < 0.12:
                            h[i] = np.interp(path2.project(sh.Point(points[i])), s, levels)
                count = max(1, math.ceil(abs(h[-1] - h[0]) / 0.16))
                steps = np.linspace(0.0, length, count + 1)
                v = np.linspace(h[0], h[-1], count + 1)
                for i, (a, b) in enumerate(zip(steps, steps[1:])):
                    p, q = pt(path, a), pt(path, b)
                    n = normal2(unit(q - p)) * 0.925
                    self.quad(
                        "bridge.footdeck",
                        xyz(p - n, v[i]),
                        xyz(p + n, v[i]),
                        xyz(q + n, v[i]),
                        xyz(q - n, v[i]),
                    )
                    self.quad(
                        CURB,
                        xyz(q - n, v[i]),
                        xyz(q + n, v[i]),
                        xyz(q + n, v[i + 1]),
                        xyz(q - n, v[i + 1]),
                        True,
                    )
                h = np.interp(dist, [0.0, length], [h[0], h[-1]])
            width = 0.92 if wid in STAIRS else 1.21
            sections = deck_strip(points, h, np.full(len(h), width))
            if wid not in STAIRS:
                add_deck(self.paint, sections)
            for i, (a, b) in enumerate(zip(sections, sections[1:])):
                for side in (0, 1):
                    p, q = a[side], b[side]
                    # Provide openings for the mapped connecting stairs.
                    if wid in WALKS:
                        other = sh.Point(((p + q) * 0.5)[PLAN])
                        if any(
                            self.ways[k].distance(other) < 1.23 for k in STAIRS + (532774628,) if k != wid
                        ):
                            continue
                    lower = UP * 0.29
                    inward = unit(a[1 - side] - p) * 0.11
                    inward_end = unit(b[1 - side] - q) * 0.11
                    self.quad(CURB, p - lower, q - lower, q + UP * 0.11, p + UP * 0.11, True)
                    x, y = p + inward, q + inward_end
                    self.quad(CURB, p + UP * 0.11, q + UP * 0.11, y + UP * 0.11, x + UP * 0.11, True)
                    self.quad(CURB, x, y, y + UP * 0.11, x + UP * 0.11, True)
                    for height, radius in ((1.09, 0.048), (0.85, 0.031), (0.56, 0.031)):
                        self.beam(RAIL, p + UP * height, q + UP * height, radius, 5)
                    self.beam(POLE, p + UP * 0.10, p + UP * 1.09, 0.048, 5)
                    if i == len(sections) - 2:
                        self.beam(POLE, q + UP * 0.10, q + UP * 1.09, 0.048, 5)
                    for x, z in [(p, q), (q, p)]:
                        self.quad(POLE, x + UP * 0.19, z + UP * 0.77, z + UP * 0.80, x + UP * 0.22, True)
                if i % 6 == 2 and h[i] - ground[i] > 0.7:
                    p = points[i]
                    if self.cross.distance(sh.Point(p)) > 0.6 and not len(self.road.heights(p)):
                        add_pier(self.paint, p, ground[i] - 0.24, h[i] - 0.15)

    def landscaping(self, osm, project):
        # Both mapped planting beds sit in the loop. The adjacent pedestrian
        # area overlaps the inner bed. Give the turf a curb and precedence.
        crown = source_module("tree_geometry").build_tree_crown
        beds = sh.union_all([sh.Polygon(self.ways[k].coords) for k in BEDS])
        beds = beds.difference(self.walk.buffer(1.3)).difference(self.loop.buffer(3.75))

        # The narrow planting bed climbs with the curved ramp. Grade it
        # back down towards the plaza instead of placing trees in midair.
        path = self.ways[WALKS[0]]

        def top(p):
            spot = sh.Point(p)
            station = path.project(spot)
            base = self.ground(p) + 0.265
            level = np.interp(station, *self.foot_profile) - 0.45
            weight = smooth(self.loop.distance(spot), 10.5, 5.2) * smooth(station, 25, 39)
            return xyz(p, base + max(0, level - base) * weight)

        faces = []
        for tri in triangles(beds, 1.25):
            a, b, c = map(top, tri)
            if np.cross(b - a, c - a)[1] < 0:
                b, c = c, b
            faces.append([a, b, c])
        # Weld the lighting normals across the subdivided hillside.
        surface = np.asarray(faces)
        unique, ix = np.unique(surface.reshape(-1, 3), axis=0, return_inverse=True)
        ix = ix.reshape(-1, 3)
        normal = np.cross(surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0])
        smooth_normals = np.zeros_like(unique)
        for corner in ix.T:
            np.add.at(smooth_normals, corner, normal)
        smooth_normals /= np.maximum(1e-10, np.linalg.norm(smooth_normals, axis=1, keepdims=True))
        vertices = np.column_stack([unique, smooth_normals, unique[:, PLAN]])
        self.paint.parts["ground.grass"].extend(vertices[ix])
        soil = SurfaceIndex()
        soil.add(surface)
        soil.finalize()

        def planted(p):
            # Sample the actual triangles, especially on the steep side
            # where interpolating the unmeshed profile can float a root.
            return xyz(p, max(soil.heights(p)))

        for poly in sh.get_parts(beds):
            rim = poly.exterior.segmentize(1.0)
            pts = np.array(rim.coords)
            station = 0.0
            for p, q in zip(pts, pts[1:]):
                a, b = top(p), top(q)
                nxt = station + np.linalg.norm(q - p)
                self.quad(CURB, a, b, b - UP * 0.21, a - UP * 0.21, True)
                self.wall(a - UP * 0.21, b - UP * 0.21, station, nxt)
                station = nxt
        self.shrubs(beds, planted, crown)
        for n in ET.parse(osm).findall("node"):
            if n.find("tag[@k='natural'][@v='tree']") is None:
                continue
            p = project([float(n.get("lon")), float(n.get("lat"))])
            if not beds.contains(sh.Point(p)):
                continue
            base = planted(p)
            radius = min(2.85, self.walk.distance(sh.Point(p)) - 1.55, self.loop.distance(sh.Point(p)) - 4.0)
            radius /= math.sqrt(2)
            if radius < 1.0:
                continue
            trunk = base + 3.1 * UP
            self.beam("ground.dirt", base - 0.12 * UP, trunk, 0.135, 8)
            leaves = crown(
                base, trunk, [base + [-radius, 2.4, -radius], base + [radius, 7.3, radius]], n.get("id")
            )
            self.leaves(leaves)

    def leaves(self, mesh):
        # Project onto the dominant face plane to avoid vertical streaks on
        # the flanks. Normals stay welded across texture coordinates.
        verts = np.column_stack([mesh.positions, mesh.normals, mesh.positions[:, PLAN]])
        self.foliage_faces(verts[mesh.triangles])

    def foliage_faces(self, faces):
        faces[:, :, 6:] = faces[:, :, PLAN]
        axis = np.argmax(abs(faces[:, :, 3:6].mean(axis=1)), axis=1)
        for side, plane in ((0, [2, 1]), (2, [0, 1])):
            faces[axis == side, :, 6:] = faces[axis == side][:, :, plane]
        self.paint.parts["bridge.foliage"].extend(faces)

    def shrubs(self, beds, top, crown):
        # Keep the entire crown, not just its trunk, inside the clipped
        # bed. The stair, sidewalk and carriageway envelopes are excluded.
        rng = np.random.default_rng(24157166)
        centres = []
        bounds = np.array(beds.bounds).reshape(2, 2)
        for p in rng.uniform(*bounds, size=(4200, 2)):
            spot = sh.Point(p)
            if not beds.contains(spot):
                continue
            if self.walk.distance(spot) > 3.8 and self.loop.distance(spot) > 9.5:
                continue
            clearance = beds.boundary.distance(spot)
            r = min(clearance / math.sqrt(2), rng.uniform(0.47, 1.06))
            if r < 0.29 or any(np.linalg.norm(p - q) < 0.66 * (r + radius) for q, radius in centres):
                continue
            base = top(p)
            centres.append((p, r))
            h = r * rng.uniform(0.83, 1.55)
            bush = crown(
                base - UP * 0.2,
                base + UP * 0.10,
                [base + [-r, -0.24, -r], base + [r, h, r]],
                f"nqs-{len(centres)}",
            )
            self.leaves(bush)
            if len(centres) == 103:
                break

        # Strappy leaves and violet flower heads beside the inside rail.
        for p in rng.uniform(*bounds, size=(6100, 2)):
            spot = sh.Point(p)
            if not beds.contains(spot) or beds.boundary.distance(spot) < 0.40:
                continue
            if min(self.loop.distance(spot) - 3.75, self.walk.distance(spot) - 1.3) > 1.65:
                continue
            root = top(p) - 0.07 * UP
            for angle in rng.uniform(0, math.tau, 7):
                axis = np.array([math.cos(angle), 0.0, math.sin(angle)])
                edge = np.cross(axis, UP) * rng.uniform(0.03, 0.065)
                mid = root + UP * rng.uniform(0.32, 0.55) + axis * 0.13
                tip = mid + axis * 0.22 + UP * rng.uniform(-0.11, 0.13)
                self.paint.triangle("nqs.blade", root, mid - edge, mid + edge)
                self.paint.triangle("nqs.blade", mid + edge, mid - edge, tip)
            if rng.random() < 0.18:
                flower = root + UP * rng.uniform(0.64, 0.89)
                self.beam("nqs.blade", root, flower, 0.011, 4)
                for angle in np.linspace(0, math.tau, 7)[:-1]:
                    axis = np.array([math.cos(angle), 0.0, math.sin(angle)])
                    edge = np.cross(axis, UP) * 0.043
                    tip = flower + axis * 0.106
                    self.paint.triangle("nqs.flower", flower, tip - edge, tip + edge + UP * 0.09)

    def lamps(self, packet, offset):
        # Two pre-existing highway fixtures sat on the expanded turn lane.
        # Move the placement and hence its runtime collision body together.
        edge = sh.union_all(self.strips)
        keep_out = edge.buffer(0.7)
        for fixture in packet["placements"]:
            if fixture["asset"] != "utility.pole":
                continue
            p = np.array(fixture["localPosition"])[PLAN] + offset
            s = self.along(p)
            if not 228.0 < s < 323.0 or not keep_out.contains(sh.Point(p)):
                continue
            _, n = self.frame(s)
            for gap in np.arange(1.0, 9.0, 0.25):
                pos = p + gap * n
                if edge.distance(sh.Point(pos)) > 0.9 and not len(self.road.heights(pos)):
                    fixture["localPosition"] = xyz(pos - offset, self.ground(pos) + 0.08).round(3).tolist()
                    break
            else:
                raise ValueError(f"No clear verge for fixture {fixture['id']}")

    def lanes(self, packet, offset, manifest):
        # Put the bus and each direction's general traffic on the same fitted
        # vertical profile. Preserve original graph nodes outside the tie-ins.
        extras = []
        branches = {LOOP: 1008972712, SPLIT: 1154793488}

        def way_key(key):
            return int(re.search(r"-way-(\d+)-", key)[1])

        def sideline(key, j):
            return key + f"-parallel{j}"

        def by_way(wid):
            return next(l for l in packet["lanes"] if f"-way-{wid}-" in l["id"])

        chains = {
            wid: (side, chain)
            for side, chain in [(1, BUS_S), (-1, BUS_N), (1, SOUTH), (-1, NORTH)]
            for wid in chain
        }

        def local(points):
            return (np.asarray(points) - xyz(offset, 0.0)).round(4).tolist()

        for lane in packet["lanes"]:
            match = re.search(r"-way-(\d+)-", lane["id"])
            if not match:
                continue
            wid = int(match[1])
            if wid in self.mouth:
                start = self.along(pt(self.ways[branches[wid]], self.ways[branches[wid]].length))
                _, inner, edge = self.widths(start, 1)
                first = self.at(start, inner + (edge - inner) * 5 / 6, 0.045)
                turn = [first]
                for p in self.mouth[wid]:
                    s = self.along(p[PLAN])
                    if s > start + 1.0 or wid == LOOP and p[0] < -245:
                        if s < start + 8 and (wid == SPLIT or p[0] > -245):
                            _, lo, hi = self.widths(s, 1)
                            q = self.at(s, lo + (hi - lo) * 5 / 6, 0.045)
                            p = q + (p - q) * smooth(s, start, start + 8)
                        turn.append(p)
                lane["localCenterline"] = local(turn)
                lane.pop("trafficCenterline", None)
                continue
            if wid not in chains:
                continue
            side, chain = chains[wid]
            bus = chain in (BUS_N, BUS_S)
            coords = np.array(lane["localCenterline"]) + xyz(offset, 0.0)
            stations = np.array([self.along(p[PLAN]) for p in coords])
            if np.any(np.diff(stations) * side <= -0.01):
                raise ValueError(f"Check lane direction on {wid}")
            s0, s1 = min(stations), max(stations)
            seq = np.unique(np.r_[s0, np.arange(math.ceil(s0 / 2) * 2, s1, 2), s1])[::side]
            if side < 0:
                coords, stations = coords[::-1], stations[::-1]

            def path(j):
                result = []
                for s in seq:
                    blend = (
                        smooth(s, -120.0, -74.0) * smooth(s, 389.0, 363.0)
                        if bus
                        else smooth(s, -116.0, -70.0) * smooth(s, 327.0, 296.0)
                    )
                    if side < 0 and not bus:
                        blend *= smooth(s, -85.0, -55.0)
                    p = np.array([np.interp(s, stations, axis) for axis in coords.T])
                    if blend:
                        offset_bus, inner, edge = self.widths(s, side)
                        u = offset_bus if bus else inner + (edge - inner) * (j + 0.5) / 3.0
                        target = self.at(s, side * u, 0.0 if bus else 0.045)
                        p = p * (1.0 - blend) + target * blend
                    # Follow the same profile at a shared expansion node, even
                    # where the vehicle has not yet moved out to its own lane.
                    if not bus and -116.0 <= s <= 322.0:
                        q, n = self.frame(s)
                        p[1] = self.level(s, (p[PLAN] - q) @ n) + 0.045
                    elif not bus and (s > 322.0 or -148.0 < s < -116.0):
                        height = self.ground(p[PLAN])
                        if height is not None:
                            p[1] = (
                                height
                                + 0.045
                                + 0.07 * (smooth(s, 328.0, 322.0) if s > 0 else smooth(s, -145.0, -116.0))
                            )
                    elif bus and 0.0 < blend < 1.0:
                        p[1] = max(p[1] if s < 0 else 0.0, self.ground(p[PLAN]) + 0.08)
                    result.append(p)
                return local(result)

            lane["localCenterline"] = path(1)
            lane.pop("trafficCenterline", None)
            if bus:
                continue
            # Retain exactly one upstream link at the map edge. Branch
            # when the road expands and merge before the next junction.
            paths = [path(0), lane["localCenterline"], path(2)]
            split = wid in (NORTH[-1], SOUTH[0])
            exit_link = wid == SOUTH[-1]
            if split or exit_link:
                boundary = -116.0 if wid == SOUTH[0] else 328.0
                i = int(np.argmin(abs(seq - boundary)))
                if abs(seq[i] - boundary) > 0.01:
                    raise ValueError(f"Check lane transition {wid}")
                common_id = f"nqs26-approach-{wid}"
                if split:
                    feed = dict(
                        lane,
                        id=common_id,
                        localCenterline=paths[1][: i + 1],
                        ports=[lane["ports"][0], None],
                        nextInTile=[lane["id"], sideline(lane["id"], 0), sideline(lane["id"], 2)],
                    )
                    for other in packet["lanes"]:
                        if lane["id"] in other["nextInTile"]:
                            other["nextInTile"] = [
                                common_id if key == lane["id"] else key for key in other["nextInTile"]
                            ]
                    paths = [p[i:] for p in paths]
                else:
                    feed = dict(
                        lane, id=common_id, localCenterline=paths[1][i:], ports=[None, lane["ports"][1]]
                    )
                    paths = [p[: i + 1] for p in paths]
                extras.append(feed)
                lane["ports"] = [None, None]
                lane["localCenterline"] = paths[1]
            for j in (0, 2):
                new = dict(lane, id=sideline(lane["id"], j), localCenterline=paths[j], ports=[None, None])
                new["nextInTile"] = (
                    [common_id]
                    if exit_link
                    else [
                        sideline(key, j) if way_key(key) in chain else key
                        for key in lane["nextInTile"]
                        if j == 2 or way_key(key) not in branches
                    ]
                )
                extras.append(new)
            lane["nextInTile"] = (
                [common_id]
                if exit_link
                else [key for key in lane["nextInTile"] if way_key(key) not in branches]
            )
        # At the northern fork, tie the receiving lanes into the same node.
        node = by_way(24157164)["localCenterline"][-1]
        for wid in (89725071, 188699717):
            lane = by_way(wid)
            lane["localCenterline"][0] = node
            lane.pop("trafficCenterline", None)
        for wid in (LOOP, SPLIT):
            lane = by_way(wid)
            next_lane = by_way(way_key(lane["nextInTile"][0]))
            lane["localCenterline"][-1] = next_lane["localCenterline"][0]
        packet["lanes"].extend(extras)
        for name, side in (("route", 1), ("reverseRoute", -1)):
            route = np.asarray(manifest[name])
            for i in np.flatnonzero(
                (route[:, 0] > -430) & (route[:, 0] < -50) & (route[:, 1] > 785) & (route[:, 1] < 1305)
            ):
                s = self.along(route[i])
                blend = smooth(s, -140.0, -95.0) * smooth(s, 421.0, 377.0)
                if blend:
                    new = self.xy(s, 0 if side > 0 else -self.spread(s))
                    if np.linalg.norm(route[i] - new) < 13.0:
                        route[i] += blend * (new - route[i])
            manifest[name] = route.tolist()

    def export(self, doc, raw, path, offset, add_accessor, write_glb):
        node = doc["nodes"][0]
        origin, scale = map(np.asarray, (node["translation"], node["scale"]))
        parts = doc["meshes"][node["mesh"]]["primitives"]
        draws = len(parts)
        delta = 0
        data = bytearray(raw)
        materials = {m["name"]: i for i, m in enumerate(doc["materials"])}
        footprint = sh.union_all(self.strips).buffer(0.34)
        # Keep the road and BRT surfaces running underneath the span. Remove
        # the previous parapets, dangling caps and automatic ramp extensions.
        deck_area = substring(self.axis, self.start - 117.0, self.start + 361.0).buffer(
            27.0, cap_style="flat"
        )
        bus_ends = substring(self.axis, self.start + 310.0, self.start + self.south_end).buffer(
            18.0, cap_style="flat"
        )
        passage = self.loop.buffer(6.0).union(self.ways[1565640646].buffer(4.0))
        paths = self.walk.buffer(2.7)
        for wid in WALKS + STAIRS:
            pts = np.array(self.ways[wid].coords)
            for chain in (pts, pts[::-1]):
                p = chain[0]
                paths = paths.union(sh.LineString([p, p + unit(p - chain[1]) * 14.3]).buffer(2.0))
        area = sh.union_all([deck_area, bus_ends, passage, paths, footprint.buffer(1.0)])
        # The next crossing is over the busway tie-in. Keep its railings,
        # shafts and abutments when removing the preceding road ramp walls.
        adjacent = self.ways[NEXT_WALK].buffer(3.4)
        tail = self.ways[1565640646].buffer(3.35, cap_style="flat")
        paving_cut = footprint.difference(self.cross.difference(tail))
        for shape in (area, footprint, self.cross, paths, paving_cut):
            sh.prepare(shape)
        for part in list(parts):
            name = doc["materials"][part["material"]]["name"]
            if name == "tree.leaves":
                points, ix = mesh_arrays(doc, raw, part, scale, origin)
                # The corridor tree exporter emits one 240-face group per
                # surveyed crown. Change only the ones next to this interchange.
                if len(ix) % 240:
                    continue
                groups = ix.reshape(-1, 240, 3)
                centre = points[groups, :3].mean(axis=(1, 2))[:, PLAN] + offset
                mask = sh.contains_xy(area.buffer(8), *centre.T)
                if mask.any():
                    faces = points[groups[mask].reshape(-1, 3)]
                    faces[:, :, PLAN] += offset
                    self.foliage_faces(faces)
                    delta -= len(faces)
                    if mask.all():
                        parts.remove(part)
                    else:
                        kept = np.ascontiguousarray(groups[~mask].ravel())
                        part["indices"] = add_accessor(
                            doc, data, kept, 5123 if kept.itemsize == 2 else 5125, len(kept), "SCALAR", 34963
                        )
                continue
            if name not in (
                SLAB,
                CURB,
                STEEL,
                "bridge.deck",
                "bridge.footdeck",
                "station.yellow",
                WHITE,
                YELLOW,
                "road.marking",
                "ground.sidewalk",
                "ground.brickPavers",
                "ground.grass",
            ):
                continue
            v, ix = mesh_arrays(doc, raw, part, scale, origin)
            faces = v[ix]
            if name in ("ground.sidewalk", "ground.brickPavers", "ground.grass"):
                kept = cut_faces(faces, paving_cut, offset, lambda x, z: self.ground([x, z]))
                if kept is not None:
                    delta += len(kept) - len(faces)
                    if len(kept):
                        append_geometry(doc, data, part, kept.reshape(-1, 8), origin, scale, add_accessor)
                    else:
                        parts.remove(part)
                continue
            center = faces[:, :, :3].mean(axis=1)
            pts = center[:, PLAN] + offset
            x, z = pts.T
            candidates = sh.contains_xy(area, x, z)
            if name == "bridge.deck":
                remove = candidates
            elif name in ("bridge.footdeck", "station.yellow"):
                remove = sh.contains_xy(paths, x, z)
            else:
                ids = np.flatnonzero(candidates)
                if not len(ids):
                    continue
                h = np.array([self.ground(p) for p in pts[ids]])
                top = faces[ids, :, 1].max(axis=1) - h
                on = sh.contains_xy(footprint, x[ids], z[ids])
                crossing = sh.contains_xy(self.cross, x[ids], z[ids]) & ~sh.contains_xy(tail, x[ids], z[ids])
                walk = sh.contains_xy(paths, x[ids], z[ids])
                remove = np.zeros(len(ix), dtype=bool)
                if name in (WHITE, YELLOW, "road.marking"):
                    remove[ids] = (top > 0.7) | (on & ~crossing)
                elif name in (SLAB, CURB, STEEL):
                    old = (top > 0.54) & (center[ids, 1] < 21.0) | ((on | walk) & ~crossing)
                    protected = sh.contains_xy(adjacent, x[ids], z[ids]) & (top > 0.52)
                    remove[ids] = old & ~protected
            if not np.any(remove):
                continue
            delta -= int(remove.sum())
            if np.all(remove):
                parts.remove(part)
            else:
                indices = np.ascontiguousarray(ix[~remove].ravel())
                part["indices"] = add_accessor(
                    doc, data, indices, 5123 if indices.itemsize == 2 else 5125, len(indices), "SCALAR", 34963
                )
        for name, tris in self.paint.parts.items():
            if not len(tris):
                continue
            if name not in materials:
                materials[name] = len(doc["materials"])
                color = linear(COLORS.get(name, (200, 200, 200)))
                doc["materials"].append(
                    {
                        "name": name,
                        "pbrMetallicRoughness": {
                            "baseColorFactor": [*color, 1.0],
                            "metallicFactor": 0.0,
                            "roughnessFactor": 0.88,
                        },
                    }
                )
            material = doc["materials"][materials[name]]
            if name in (ASPHALT, BUS):
                material.setdefault("extras", {})["corridorSurface"] = (
                    "nqs.busway" if name == BUS else "nqs.asphalt"
                )
            if name in ("nqs.blade", "nqs.flower"):
                material["doubleSided"] = True
            if name == JOINT_STEEL:
                material["pbrMetallicRoughness"].update(metallicFactor=0.48, roughnessFactor=0.42)
            part = {"material": materials[name], "mode": 4}
            vertices = np.concatenate(tris)
            vertices[:, PLAN] -= offset
            if (
                not np.isfinite(vertices).all()
                or vertices[:, PLAN].min() < 0
                or vertices[:, PLAN].max() > 640
            ):
                raise ValueError(f"Invalid interchange geometry in {name}")
            append_geometry(doc, data, part, vertices, origin, scale, add_accessor)
            parts.append(part)
            delta += len(tris)
        doc.setdefault("extras", {})[MARKER] = dict(ways=sorted(self.ways), crest=float(self.top))
        # Count each face in every 80 m cell touched by its bounds. A
        # whole-interchange delta counts railings 500 m apart in one cell.
        counts = np.zeros((8, 8), dtype=np.int64)
        for part in parts:
            points, ix = mesh_arrays(doc, data, part, scale, origin)
            cells = np.clip((points[:, PLAN] // 80).astype(int), 0, 7)[ix]
            lo, hi = cells.min(axis=1), cells.max(axis=1)
            np.add.at(counts, tuple(lo.T), 1)
            for i in np.flatnonzero((lo != hi).any(axis=1)):
                x, z = lo[i]
                counts[x : hi[i, 0] + 1, z : hi[i, 1] + 1] += 1
                counts[x, z] -= 1
        write_glb(path, doc, compact_views(doc, data))
        return delta, len(parts) - draws, int(counts.max())


def apply(output, manifest, packets, osm_dir, project, add_accessor, write_glb):
    if TILE not in packets:
        return
    size, step = manifest["tileSize"], manifest["groundStep"]
    spec = manifest["tiles"][TILE]
    packet = packets[TILE]
    path = output / spec["mesh"]
    doc, raw = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return
    bake(output / "textures")
    ways = surveyed_paths(osm_dir / f"candelaria_{TILE}.osm", set(map(str, SURVEY)), project)
    if set(map(int, ways)) != set(SURVEY):
        raise ValueError("NQS bridge survey changed")
    offset = np.array([-size, size])
    road = SurfaceIndex()
    read_surfaces(
        path,
        xyz(offset, 0.0),
        {name: road for name in ("road.trunk", "road.busway", "road.asphalt", "road.busway.asphalt")},
    )
    road.finalize()
    bridge = Deck({int(k): v for k, v in ways.items()}, lambda p: ground_at(packets, size, step, *p), road)
    bridge.carriageway()
    bridge.exit(LOOP)
    bridge.exit(SPLIT)
    bridge.supports()
    bridge.pedestrians()
    bridge.landscaping(osm_dir / f"candelaria_{TILE}.osm", project)
    bridge.lamps(packet, offset)
    bridge.lanes(packet, offset, manifest)
    packet["physics"] = [
        c
        for c in packet["physics"]
        if not (
            c["kind"] in ("pier", "separator")
            and bridge.axis.distance(sh.Point(np.array(c["localCenter"])[PLAN] + offset)) < 30.0
            and 827 < c["localCenter"][2] + offset[1] < 1230
        )
    ]
    for i, (kind, center, half, yaw) in enumerate(bridge.colliders):
        ident = f"nqs26-{kind}-{i}"
        packet["physics"].append(
            dict(
                id="col-" + ident,
                feature=ident,
                kind=kind,
                localCenter=(center - xyz(offset, 0.0)).round(4).tolist(),
                halfExtents=np.round(half, 4).tolist(),
                rotationYXZ=[0.0, round(yaw, 6), 0.0],
            )
        )
    # Keep surveyed positions traceable to their replacement supports. The
    # earlier survey records refer to individual decks removed by this pass.
    active = {b["id"] for b in packet["physics"]}
    replacements = [b for b in packet["physics"] if b["id"].startswith("col-nqs26-pier-")]
    for key in ("bridgeSupportsClearOfLanes", "surveyedBridgeSupportRefits", "additionalBridgeSupportRefits"):
        for repair in doc.get("extras", {}).get(key, ()):
            if repair["pier"] in active:
                continue
            previous = np.asarray(repair["newXZ"])
            body = min(
                replacements, key=lambda b: np.linalg.norm(np.array(b["localCenter"])[PLAN] - previous)
            )
            replacements.remove(body)
            repair.update(pier=body["id"], newXZ=np.asarray(body["localCenter"])[PLAN].tolist())
    delta, draws, peak = bridge.export(doc, raw, path, offset, add_accessor, write_glb)
    spec["triangles"] += delta
    spec["draws"] += draws
    spec["peakCellTriangles"] = max(spec["peakCellTriangles"], peak)
    bridge.frame.cache_clear()
    bridge.widths.cache_clear()
