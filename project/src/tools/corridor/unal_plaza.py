"""Both approaches of OSM footbridge 188699718 at Avenida Carrera 30."""

import math
from itertools import pairwise

import numpy as np
import shapely as sh
import unal_square as sq
from unal_sidewalk import (
    CONCRETE,
    DARK,
    IRON,
    LEAVES,
    METAL,
    PAVING,
    REPEAT_M,
    Model,
    tree_geometry,
    triangles,
)
from unal_square import EAST, RANGES, WEST, street

PLAZA = "ground.unalPlaza"
STEEL = np.array([0.48, 0.494, 0.515])
ZINC = np.array([0.69, 0.706, 0.721])
CLAY = np.array([0.72, 0.399, 0.318])
SAND = np.array([0.86, 0.755, 0.63])
GRAY = np.array([0.60, 0.616, 0.61])


def tube(m, a, b, r, color=STEEL, n=8, material=METAL):
    a, b = np.asarray(a), np.asarray(b)
    axis = b - a
    axis /= np.linalg.norm(axis)
    s = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    s /= np.linalg.norm(s)
    t = np.cross(axis, s)
    angles = np.arange(n) * math.tau / n
    normal = np.cos(angles[:, None]) * s + np.sin(angles[:, None]) * t
    p = a + r * normal
    q = b + r * normal
    for i in range(n):
        m.face(
            material,
            color,
            [p[i - 1], p[i], q[i], q[i - 1]],
            normals=normal[[i - 1, i, i, i - 1]],
        )
    m.face(material, color, q)
    m.face(material, color, p[::-1])


def stripe(m, a, b, width, bottom, top, color, mat=CONCRETE):
    # A thin extruded border following a street segment.
    a, b = np.asarray(a), np.asarray(b)
    dx, dz = b - a
    offset = np.array([dz, -dx]) * (width / 2 / math.hypot(dx, dz))
    base = [a - offset, a + offset, b + offset, b - offset]
    p = [[x, bottom, z] for x, z in base]
    q = [[x, top, z] for x, z in base]
    m.face(mat, color, q[::-1])
    for i in range(4):
        m.face(mat, color, [p[i], p[i - 1], q[i - 1], q[i]])


class Plaza(Model):
    def __init__(self, survey, cell, tier):
        super().__init__(survey, tier)
        self.cell = cell
        self.east = cell != WEST
        self.start, self.end = RANGES[cell]
        self.sign = 1 if self.east else -1
        self.bodies = []
        self.trees = []
        self.holes = []
        for code, x, z, height in survey.data["trees"]:
            if not self.start < z < self.end or self.east != (x > 0):
                continue
            # The old five-lane mesh lies about 1.5 m beyond the mapped
            # planting strip. Preserve chainage and inset the wells from traffic.
            if self.east:
                # Keep the trunk clear of the utility pole at z = -96.
                if code == "13021504000108":
                    z += 1.36
                z = min(self.end - 0.72, max(self.start + 0.72, z))
                x = min(sq.side(z) - 1.28, max(self.edge(z) + 1.04, x))
                # Two closely spaced census pairs share the same planting
                # strip. Keep the wells separate and clear of trunk sockets.
                if any(math.hypot(x - u, z - v) < 1.42 for u, v, _, _ in self.trees):
                    x -= 1.55
            else:
                x = self.edge(z) - 1.04
            self.trees.append((x, z, height, code))
            if tier < 2:
                self.holes.append(sh.box(x - 0.61, z - 0.61, x + 0.61, z + 0.61))
        if cell == EAST and tier < 2:
            for z in (-111.55, -127.6):
                x = sum(street(z)) / 2
                self.holes.append(sh.Point(x, z).buffer(0.395, quad_segs=8))
        self.voids = sh.union_all(self.holes)

    def edge(self, z):
        return self.s.edge(self.cell, z)

    def grade(self, z, y=0.34):
        if self.east:
            return self.s.height(self.edge(z), z) + sq.grade(z, y)
        h = 0.2 if y > 0.17 else 0.14
        return (
            self.s.height(self.edge(z), z)
            + h
            + (y - h) * min(1, (z - self.start) * 0.5, (self.end - z) * 0.5)
        )

    def obstacle(self, name, x, z, w, length, top, yaw=0, bottom=0.125):
        self.bodies.append(
            {
                "name": "UNAL " + name,
                "translation": [x, (top + bottom) / 2, z],
                "scale": [w / 2, (top - bottom) / 2, length / 2],
                "rotation": [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)],
                "extras": {"data": "physics", "type": "box", "unalCrossing": True},
            }
        )

    def stone(self, left, right, material, tint, top=0.34):
        a, b = left
        c, d = right
        if self.sign > 0:
            p = np.array([a, c, d, b])
        else:
            p = np.array([a, b, d, c])
        if self.tier < 2 and self.voids.intersects(sh.Polygon(p)):
            faces = triangles(sh.Polygon(p).difference(self.voids))
        else:
            faces = [p]
        for plan in faces:
            if sh.is_ccw(sh.LinearRing(plan)):
                plan = plan[::-1]
            colors = []
            for x, z in plan:
                ambient = 0.90 + 0.064 * math.sin(1.7 * x - 0.86 * z) + 0.045 * math.cos(2.84 * z + 2.7 * x)
                ramp = max(
                    0,
                    min(
                        1,
                        (z + 144) / 3,
                        (-114 - z) / 3,
                        (4.7 - abs(x - (39.13 - (z + 117) * 0.118))) / 2.8,
                    ),
                )
                ambient *= 1 - 0.42 * ramp
                if top == 0.17:
                    dx = x - sum(street(z)) / 2
                    ambient *= 1 - 0.27 * math.exp(-(((abs(dx) - 0.93) / 0.44) ** 2))
                color = np.array(tint)
                if self.east:
                    if top == 0.17:
                        # Worn edges where the laid blocks reach the asphalt.
                        t = sq.ease(min(z - sq.PAVED[0], sq.PAVED[1] - z) / 5)
                        ambient *= 0.48 + 0.52 * t
                    else:
                        # Carry warmer, darker clay into the older footway.
                        weather = sq.ease((z + 78) / 120)
                        color = color * (1 - 0.19 * weather) + weather * np.array([0.012, 0.01, 0.008])
                        if self.tier == 0:
                            d = min(max(abs(x - u), abs(z - v)) for u, v, _, _ in self.trees)
                            ambient *= 0.74 + 0.26 * sq.ease((d - 0.58) / 1.07)
                            # The Calle 47A footway crosses the forecourt at
                            # the same skew as the mapped side street.
                            if x < sq.side(z):
                                path = abs(z + 51.05 - (x - 28.4) * 0.177)
                                color = color + (SAND * 0.93 - color) * sq.ease((1.7 - path) / 0.7)
                        mix = sq.ease((z - 55) / 25)
                        color = color * (1 - mix) + mix * np.array([0.42, 0.214, 0.157])
                colors.append(color * ambient)
            uv = np.column_stack((plan[:, 1], plan[:, 0] + 0.157 * plan[:, 1])) / REPEAT_M
            self.face(material, colors, [(x, self.grade(z, top), z) for x, z in plan], uv)

    def curb(self, a, b, index):
        """Sweep bevelled stones around the main walk and both street returns."""
        edge = (self.edge, sq.side, sq.frontage)[index]
        facing = self.sign if index == 0 else (-1 if index == 1 else 1)
        route = [(0, 0.11), (0, 0.33), (0.022, 0.355), (0.194, 0.355), (0.22, 0.34)]
        if self.tier == 2:
            route = [(0, 0.11), (0, 0.355), (0.22, 0.34)]

        def profile(z, joint=0):
            x = edge(z)
            span = sq.inset(z) if index == 1 else 1
            return [
                (
                    x + facing * (u * span + joint),
                    self.grade(z, y) - joint if y > 0.2 else self.s.height(x, z) + y,
                    z,
                )
                for u, y in route
            ]

        sections = [profile(a), profile(b)]
        if self.tier == 0 and b - a > 0.04:
            joint = 0.014 / (sq.inset(a) if index == 1 else 1)
            sections = [
                profile(a, 0.006),
                profile(a + joint),
                profile(b - joint),
                profile(b, 0.006),
            ]
        for p, q in pairwise(sections):
            for i in range(len(p) - 1):
                intensity = (0.39 if i == 0 else 0.79) * (
                    0.61 if len(sections) > 2 and (p is sections[0] or q is sections[-1]) else 1.0
                )
                tint = GRAY * intensity * (1 + 0.07 * math.sin(a * 7))
                face = [p[i], q[i], q[i + 1], p[i + 1]]
                self.face(CONCRETE, tint, face if facing > 0 else face[::-1])

    def courses(self, z):
        x = self.edge(z)
        if not self.east:
            return [x - 0.22, x - 0.47, x - 1.6, x - 1.79, x - 4.1]
        l, r = x + 0.22, sq.side(z) - 0.22 * sq.inset(z)
        if self.tier == 2:
            return [l, r]
        # Hold the main promenade width along the NQS and fan the borders
        # together only as the island narrows at its two rounded ends.
        scale = min(1.0, (r - l) / 6.36)
        return [
            l,
            l + 0.2 * scale,
            l + 1.57 * scale,
            l + 1.75 * scale,
            l + 4.08 * scale,
            l + 4.28 * scale,
            r - 1.28 * scale,
            r - 0.21 * scale,
            r,
        ]

    def road_courses(self, z):
        a, b = sq.side(z), sq.frontage(z)
        if self.tier == 2:
            return [a, b]
        mid = (a + b) / 2
        return [a, a + 0.26, mid - 1.02, mid, mid + 1.02, b - 0.26, b]

    def front_courses(self, z):
        a, b = sq.frontage(z) + 0.22, sq.back(z)
        if self.tier == 2:
            return [a, b]
        return [a, a + 0.29, a + (b - a) * 0.61, b]

    def surface(self, z, q, courses, colors, stripe=False, road=False):
        a, b = courses(z), courses(q)
        for i in range(len(a) - 1):
            color = colors[i] if self.tier < 2 else colors[len(colors) // 2]
            self.stone(
                [(a[i], z), (a[i + 1], z)],
                [(b[i], q), (b[i + 1], q)],
                PLAZA if self.east else PAVING,
                GRAY * 0.77 if stripe else color,
                0.17 if road else 0.34,
            )
        if courses == self.front_courses or not self.east:
            l, r = a[-1], b[-1]
            face = [
                (l, 0.01, z),
                (l, self.grade(z), z),
                (r, self.grade(q), q),
                (r, 0.01, q),
            ]
            self.face(CONCRETE, GRAY, face if self.east else face[::-1])

    def paving(self):
        points = (
            sq.cuts(self.start, self.end, self.tier)
            if self.east
            else list(range(self.start, self.end + 1, 1 if self.tier < 2 else 4))
        )
        for a, b in pairwise(points):
            self.curb(a, b, 0)
            if self.east:
                self.curb(a, b, 1)
                if sq.PAVED[0] <= a < sq.PAVED[1]:
                    self.curb(a, b, 2)

        walk = [
            CLAY,
            SAND * 0.89,
            CLAY,
            SAND * 0.89,
            CLAY,
            CLAY,
            CLAY * 0.94,
            SAND * 0.85,
        ]
        if not self.east:
            walk = [CLAY, CLAY * 1.13, CLAY, CLAY * 1.13]
            points.extend((self.start + 2, self.end - 2))
        concrete = (0.77, 0.83, 0.872)
        road = [GRAY * 0.82, concrete, concrete, concrete, concrete, GRAY * 0.82]
        bands = set()
        if self.tier == 0:
            # One continuous four-metre grid across the two old cut lines
            # and both cell boundaries. Follow the Calle 47A footway.
            bands = {
                z for z in range(max(-156, self.start), min(72, self.end), 4) if self.east or z != self.start
            }
            points.extend(z + 0.18 for z in bands)
        for z, q in pairwise(sorted(set(points))):
            self.surface(z, q, self.courses, walk, z in bands)
            if not self.east:
                continue
            if sq.PAVED[0] <= z < sq.PAVED[1]:
                self.surface(z, q, self.road_courses, road, road=True)
                self.surface(z, q, self.front_courses, [CLAY, CLAY, SAND * 0.89], z in bands)
        if self.east:
            self.junctions()
        self.physics()

    def junctions(self):
        # Fill just the uncovered wedges of the two intersections. Use
        # the exact m5 world UV phase and grade of the adjoining asphalt.
        if self.cell == sq.SOUTH:
            return
        north = self.cell == EAST
        anchor = sq.PAVED[0 if north else 1]
        corners = sq.cuts(self.start, self.end, self.tier)
        if north:
            arc = [(sq.side(z), z) for z in corners if z <= anchor]
            outline = [
                *arc,
                (sq.frontage(anchor), anchor),
                (70.65, -156.2),
                (70, -160.8),
                (35.21, -165.5),
                (self.edge(-160), -160),
            ]
        else:
            arc = [(sq.side(z), z) for z in corners if anchor <= z <= -41]
            outline = [*arc, (45, -41), (47.935, -51.136), (sq.frontage(anchor), anchor)]
        for plan in triangles(sh.Polygon(outline).difference(self.s.asphalt), grid=12):
            if sh.is_ccw(sh.LinearRing(plan)):
                plan = plan[::-1]
            self.face(
                "m5", (1, 1, 1), [(x, self.s.height(x, z) + 0.14, z) for x, z in plan], plan * [1 / 6, -1 / 6]
            )

        # Close the chamfer against the older, lower cross-street walk.
        x0, x1 = sq.frontage(anchor), sq.back(anchor)
        z = anchor
        end = [(x0, 0.105, z), (x0, self.grade(z, 0.34), z), (x1, self.grade(z, 0.34), z), (x1, 0.105, z)]
        self.face(CONCRETE, GRAY * 0.74, end if north else end[::-1])
        if north and self.tier < 2:
            # Crossing 1276259069 is marked. Short paired marks flank
            # the path without putting a raised obstacle across the road.
            for z in np.arange(-168.55, -161.7, 0.91):
                x = 36.88 - 0.05 * (z + 165)
                for side in (-1, 1):
                    self.block("m9", (1, 1, 1), x + side * 1.12, z, 0.36, 0.48, 0.141, 0.148)

    def physics(self):
        # Follow each arc with short chords. Use the actual longitudinal
        # tangent of each strip so a wide plaza cannot stick into the street.
        edges = [self.edge]
        if self.east:
            edges.extend([sq.side, sq.frontage])
        cuts = sq.cuts(self.start, self.end, 1) if self.east else range(self.start, self.end + 1, 2)
        for a, b in pairwise(cuts):
            z = (a + b) / 2
            paved = self.east and sq.PAVED[0] <= z < sq.PAVED[1]
            for i, edge in enumerate(edges):
                if i == 2 and not paved:
                    continue
                x, x2 = edge(a), edge(b)
                yaw = math.atan2(x2 - x, b - a)
                facing = self.sign if i == 0 else (-1 if i == 1 else 1)
                self.obstacle(
                    "stone curb",
                    (x + x2) / 2 + facing * 0.11 * math.cos(yaw),
                    z - facing * 0.11 * math.sin(yaw),
                    0.22,
                    math.hypot(x2 - x, b - a),
                    self.grade(z, 0.355),
                    yaw,
                )
            l, r = self.edge(z), sq.side(z) if self.east else self.edge(z) - 4.1
            # These slabs are sliced across world z. Bound them by the
            # innermost edge at both ends of the interval.
            bands = [(l, r, 0.34)]
            if self.east:
                bands = [(self.edge(a), min(sq.side(a), sq.side(b)), 0.34)]
                if paved:
                    bands += [
                        (sq.side(z), sq.frontage(z), 0.17),
                        (
                            max(sq.frontage(a), sq.frontage(b)),
                            min(sq.back(a), sq.back(b)),
                            0.34,
                        ),
                    ]
            for left, right, h in bands:
                self.obstacle(
                    "forecourt" if h > 0.17 else "service road",
                    (left + right) / 2,
                    z,
                    abs(right - left),
                    b - a + 0.002,
                    self.grade(z, h),
                )

    def lid(self, z):
        x = sum(street(z)) / 2
        y = self.grade(z, 0.17)
        p = np.array([x, y, z])
        self.turn(CONCRETE, GRAY, p, [(-0.07, 0.395), (0.002, 0.395), (0.002, 0.342)], 32)
        self.turn(
            METAL,
            IRON,
            p,
            [
                (-0.03, 0.342),
                (0.003, 0.342),
                (0.003, 0.315),
                (-0.003, 0.305),
                (-0.003, 0),
            ],
            32,
        )
        if self.tier == 0:
            for k in range(-5, 6):
                w = 2 * math.sqrt(0.294**2 - (k * 0.052) ** 2)
                self.block(
                    METAL,
                    STEEL * 0.52,
                    x,
                    z + k * 0.052,
                    w,
                    0.012,
                    y - 0.003,
                    y + 0.001,
                )

    def tree(self, x, z, height, code):
        y = self.grade(z)
        west = x < 0
        # Saplings in the west curb guards and mature crowns on the plaza.
        h = height
        if self.tier < 2:
            for s in (-1, 1):
                self.block(CONCRETE, GRAY, x + s * 0.56, z, 0.1, 1.22, y - 0.09, y + 0.038)
                self.block(CONCRETE, GRAY, x, z + s * 0.56, 1.02, 0.1, y - 0.09, y + 0.038)
            self.block(CONCRETE, (0.18, 0.106, 0.065), x, z, 1.02, 1.02, 0.085, y - 0.048)
            if west and self.tier == 0:
                for angle in (0, 0.5 * math.pi):
                    pts = [
                        [
                            x + 0.43 * math.cos(angle) * math.cos(a),
                            y + 0.06 + 0.86 * math.sin(a),
                            z + 0.43 * math.sin(angle) * math.cos(a),
                        ]
                        for a in np.linspace(0, math.pi, 15)
                    ]
                    for a, b in pairwise(pts):
                        tube(self, a, b, 0.032, DARK, 6)
        radius = 0.054 if west else 0.112
        self.obstacle("tree", x, z, 2 * radius, 2 * radius, y + h * 0.63)
        self.turn(
            CONCRETE,
            (0.27, 0.17, 0.114),
            (x, y, z),
            [(-0.09, radius * 1.8), (0.14, radius), (h * 0.66, radius * 0.61)],
            6 if self.tier == 2 else 8,
        )
        count = 4 if self.tier == 0 else 1
        for j in range(count):
            angle = j * 2.09 + z
            rad = h * (0.375 if not j else 0.229)
            dx, dz = (0.0, 0.0) if not j else (rad * 0.76 * math.cos(angle), rad * 0.76 * math.sin(angle))
            center = np.array([x + dx, y, z + dz])
            a = center + [-rad, h * (0.42 if not j else 0.39), -rad]
            b = center + [rad, h * (1 if not j else 0.83 + 0.105 * math.sin(j)), rad]
            if j:
                tube(
                    self,
                    [x, y + h * 0.34, z],
                    [x + dx, y + h * 0.62, z + dz],
                    radius * 0.38,
                    (0.27, 0.18, 0.12),
                    6,
                    CONCRETE,
                )
            crown = tree_geometry.build_tree_crown([x, y, z], [x, y + h * 0.59, z], [a, b], (code, j))
            colors = crown.colors * (1.66 if j else 1.79)
            # Project the foliage texture onto each triangle's dominant
            # plane. Keep the welded normals across changes of projection.
            pts = crown.positions[crown.triangles]
            normals = crown.normals[crown.triangles]
            axis = np.argmax(abs(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])), axis=1)
            uv = np.take_along_axis(pts, ((axis[:, None, None] + [1, 2]) % 3), axis=2) / 2.45
            self.parts[LEAVES].extend(np.concatenate((pts, normals, uv, colors[crown.triangles]), axis=2))

    def hedge(self, a, b):
        # A clipped hedge has a rounded shoulder, dark lower growth and
        # a broken top edge. Share sections so no gaps open at oblique views.
        length = math.dist(a, b)
        direction = (b - a) / length
        normal = np.array([direction[1], -direction[0]])
        n = math.ceil(length / (0.15 if self.tier == 0 else 0.7))
        rng = np.random.default_rng(int(100 * a[0]))
        profile = [
            (-0.213, 0.73, 0.47),
            (-0.28, 0.92, 0.79),
            (-0.252, 1.121, 0.92),
            (-0.164, 1.183, 1.0),
            (0.167, 1.19, 1.12),
            (0.25, 1.105, 0.97),
            (0.27, 0.93, 0.74),
            (0.21, 0.73, 0.46),
        ]
        last = None
        for i in range(n + 1):
            t = i * length / n
            center = a + t * direction
            ring = []
            for offset, h, shade in profile:
                x, z = center + normal * (offset + rng.normal() * 0.014)
                y = h + rng.normal() * 0.022
                if i in (0, n):
                    y -= 0.061
                ring.append([x, y, z])
            color = np.array([0.128, 0.223, 0.037]) * (0.94 + 0.14 * rng.random())
            if last:
                for j, (_, _, shade) in enumerate(profile[:-1]):
                    self.face(
                        LEAVES,
                        color * shade,
                        [last[j], ring[j], ring[j + 1], last[j + 1]],
                        [
                            [k * 0.8, b]
                            for k, b in (
                                (t - length / n, j * 0.124),
                                (t, j * 0.124),
                                (t, (j + 1) * 0.124),
                                (t - length / n, (j + 1) * 0.124),
                            )
                        ],
                    )
            if i in (0, n):
                self.face(LEAVES, color * 0.64, ring)
            last = ring

    def furniture(self):
        for tree in self.trees:
            self.tree(*tree)
        if self.cell != EAST or self.tier == 2:
            return
        for z in (-111.55, -127.6):
            self.lid(z)
        for i in range(21):
            z = -143.8 + i * 2.68
            x = street(z)[0] - 0.67
            if min(math.hypot(x - a, z - b) for a, b, _, _ in self.trees) < 1.02:
                continue
            base = (x, 0.34, z)
            self.turn(
                METAL,
                (0.26, 0.265, 0.26),
                base,
                [
                    (-0.015, 0.084),
                    (0.051, 0.084),
                    (0.08, 0.069),
                    (0.72, 0.058),
                    (0.78, 0.037),
                    (0.78, 0),
                ],
                10 if self.tier == 0 else 6,
            )
            if self.tier == 0:
                self.turn(METAL, ZINC, base, [(0.546, 0.067), (0.59, 0.067)], 10)
                self.turn(METAL, IRON, base, [(0.38, 0.074), (0.413, 0.074)], 10)
            self.obstacle("bollard", x, z, 0.145, 0.145, 1.115)
        # Planted low walls and stairs run up to the recessed entrances.
        for block in self.s.fronts:
            if block.lot not in (10, 11):
                continue
            for u, v in [(0.23, 3.54), (7.7, block.length - 0.45)]:
                a, b = [np.array(block.pt(k, -1.04, 0))[::2] for k in (u, v)]
                stripe(self, a, b, 0.64, 0.27, 0.68, GRAY)
                stripe(self, a, b, 0.69, 0.66, 0.733, WHITE_TRIM)
                self.hedge(a, b)
                self.obstacle(
                    "planter",
                    *(a + b) / 2,
                    0.64,
                    math.dist(a, b),
                    0.727,
                    math.atan2(*(b - a)),
                )
            if block.lot == 10:
                for j in range(3):
                    a, b = [np.array(block.pt(k, -0.76 + 0.312 * j, 0))[::2] for k in (3.94, 7.1)]
                    stripe(self, a, b, 0.313, 0.316, 0.38 + j * 0.04, GRAY)
                for u in (3.92, 7.08):
                    for d in (-0.87, 0.14):
                        tube(
                            self,
                            block.pt(u, d, 0.34),
                            block.pt(u, d, 1.26 + d * 0.12),
                            0.026,
                            IRON,
                        )
                    tube(
                        self,
                        block.pt(u, -0.87, 1.151),
                        block.pt(u, 0.14, 1.28),
                        0.035,
                        IRON,
                    )
        if self.tier == 0:
            # Utility enclosures are set into the raised paving, with a bevel,
            # lifting slots and two flush panels.
            for z in (-109.35, -121.37, -114.13, -104.05):
                x = street(z)[1] + 0.897
                self.block(CONCRETE, GRAY, x, z, 0.88, 0.68, 0.321, 0.344)
                self.block(METAL, IRON, x, z, 0.806, 0.612, 0.344, 0.348)
                for i in (-1, 1):
                    self.block(CONCRETE, SAND, x + i * 0.195, z, 0.382, 0.567, 0.348, 0.35)
                    self.block(METAL, DARK, x + i * 0.315, z, 0.027, 0.093, 0.35, 0.352)
        for z in (-101.1, -124.4):
            x = street(z)[0] - 1.12
            self.turn(
                METAL,
                STEEL,
                (x, 0.34, z),
                [
                    (-0.03, 0.178),
                    (0.17, 0.178),
                    (0.28, 0.122),
                    (6.98, 0.058),
                    (7.04, 0),
                ],
                10,
            )
            tube(self, [x, 7.16, z], [x + 1.73, 7.65, z], 0.05, STEEL)
            self.block(METAL, IRON, x + 1.76, z, 0.81, 0.29, 7.54, 7.68)
            self.block(METAL, (0.89, 0.864, 0.71), x + 1.76, z, 0.61, 0.233, 7.491, 7.54)
            self.obstacle("lamp", x, z, 0.25, 0.25, 7.34)


WHITE_TRIM = (0.88, 0.85, 0.77)
