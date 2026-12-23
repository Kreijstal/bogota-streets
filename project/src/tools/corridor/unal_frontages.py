"""Model the photographed Carrera 30 frontages in their surveyed street frame."""

import math

import numpy as np

WALL = "building.unalRender"
FRAME = "building.unalFrame"
GLASS = "building.glass"
ROOF = "building.roof"
WHITE = np.array([0.965, 0.958, 0.93])
STEEL = np.array([0.43, 0.44, 0.432])
BLACK = np.array([0.066, 0.075, 0.09])
RED = np.array([0.68, 0.105, 0.094])
SHADE = np.array([0.27, 0.26, 0.23])


class Frontage:
    """u runs south along the frontage, d runs into the lot and y is height."""

    def __init__(self, lot, record):
        self.lot = lot
        self.floors = record["levels"]
        self.plate = record["plate"]
        a, b = np.array(record["front"])
        self.origin = a
        self.along = (b - a) / math.dist(a, b)
        self.inside = np.array([self.along[1], -self.along[0]])
        # Retain the rear buildings and party line at the southern edge of the
        # scene. Only replace the street-facing section of each city parcel.
        self.length = math.dist(a, b) - {7: 2.15, 8: 0.21, 9: 0.024, 10: 0.015, 11: 0.20, 27: 0.21}[lot]
        self.depth = {7: 16.15, 8: 13.95, 9: 12.68, 10: 11.83, 11: 8.19, 27: 7.18}[lot]
        self.pitch = 3.02
        self.top = 0.34 + self.pitch * self.floors

    def pt(self, u, d, y):
        x, z = self.origin + self.along * u + self.inside * d
        return [x, y, z]

    def collision(self):
        yaw = math.atan2(self.along[0], self.along[1])
        return {
            "name": "building",
            "translation": self.pt(self.length / 2, self.depth / 2, self.top / 2),
            "rotation": [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)],
            "scale": [self.depth / 2, self.top / 2, self.length / 2],
            "extras": {"data": "physics", "type": "box", "parcel": f"007206009{self.lot:03d}"},
        }

    def face(self, mat, color, pts):
        self.model.face(mat, color, [self.pt(*v) for v in pts])

    def panel(self, mat, color, u, v, d, y, h):
        self.face(mat, color, [(u, d, y), (v, d, y), (v, d, h), (u, d, h)])

    def solid(self, mat, c, u, v, d, e, y, h):
        if v - u < 0.0001 or e - d < 0.0001 or h - y < 0.0001:
            return
        if self.tier == 2 and max(v - u, e - d) < 0.16:
            return
        self.panel(mat, c, u, v, d, y, h)
        self.panel(mat, c, v, u, e, y, h)
        self.face(mat, c, [(u, d, h), (v, d, h), (v, e, h), (u, e, h)])
        self.face(mat, c, [(u, e, y), (v, e, y), (v, d, y), (u, d, y)])
        for a, b, k in ((d, e, u), (e, d, v)):
            self.face(mat, c, [(k, a, y), (k, b, y), (k, b, h), (k, a, h)])

    def window(self, a, b, d, y, h, n, key, trim, ground=False, entrance=False):
        # Recessed glazing, aluminium flashing and different curtains behind
        # individual panes. Darken under the head and the balcony returns.
        self.solid(WALL, WHITE * 0.66, a - 0.065, b + 0.065, d - 0.076, d + 0.19, y - 0.095, y)
        self.solid(FRAME, trim, a, b, d, d + 0.16, h - 0.06, h)
        self.solid(FRAME, trim, a, b, d, d + 0.16, y, y + 0.06)
        palette = np.array(
            [
                [0.26, 0.32, 0.346],
                [0.46, 0.49, 0.5],
                [0.36, 0.41, 0.42],
                [0.112, 0.162, 0.204],
                [0.57, 0.54, 0.477],
                [0.206, 0.259, 0.266],
            ]
        )
        for i in range(n):
            l = a + (b - a) * i / n
            r = a + (b - a) * (i + 1) / n
            col = palette[(i * 7 + key * 11 + i * key) % len(palette)].copy()
            if ground:
                col *= 0.54
            pts = [self.pt(u, d + 0.135, k) for u, k in [(l, y), (r, y), (r, h), (l, h)]]
            tone = np.array([0.48, 0.61, 1.08, 0.90])[:, None]
            self.model.face(GLASS, col * tone, pts)
            if entrance:
                # Kick plates and a push bar below the glazed transom.
                self.solid(FRAME, BLACK, l, r, d, d + 0.115, y + 0.05, y + 0.224)
                self.solid(FRAME, BLACK, l, r, d, d + 0.118, h - 0.42, h - 0.356)
                self.solid(FRAME, STEEL, l, r, d + 0.01, d + 0.129, y + 0.91, y + 1.01)
                if self.tier == 0:
                    u = r - 0.123 if i == 0 else l + 0.123
                    for j in (0.67, 1.32):
                        self.solid(FRAME, STEEL, u, u + 0.034, d - 0.059, d + 0.143, y + j, y + j + 0.028)
                    self.solid(FRAME, STEEL, u, u + 0.034, d - 0.079, d - 0.05, y + 0.63, y + 1.39)
            elif self.tier == 0:
                if (key + i) % 3:
                    width = (r - l) / 9
                    for j in range(8):
                        x = l + j * width
                        self.panel(
                            GLASS,
                            col * (0.78 + 0.18 * math.cos(j * 2.7 + key)),
                            x,
                            x + width * 0.62,
                            d + 0.125,
                            y + 0.08,
                            h - 0.09,
                        )
                else:
                    self.panel(GLASS, col * 0.54, l, r, d + 0.125, h - 0.32, h - 0.066)
                if (key + 2 * i) % 5 == 0:
                    self.solid(FRAME, trim, l, r, d + 0.032, d + 0.128, h - 0.4, h - 0.369)
            self.solid(FRAME, trim, l - 0.025, l + 0.025, d + 0.035, d + 0.165, y, h)
        self.solid(FRAME, trim, b - 0.035, b + 0.025, d + 0.035, d + 0.165, y, h)

    def storey(self, floor, intervals, d):
        low = 0.34 + floor * self.pitch
        high = low + self.pitch
        previous = 0
        for i, (l, r, count) in enumerate(intervals):
            sill = low + (1.02 if floor else 0.12)
            if self.lot == 10 and i == 1 and floor:
                sill = low + 0.11
            head = high - (0.43 if floor else 0.35)
            self.solid(WALL, WHITE, previous, l, d, d + 0.27, low, high)
            self.solid(WALL, WHITE, l, r, d, d + 0.27, low, sill)
            self.solid(WALL, WHITE, l, r, d, d + 0.27, head, high)
            self.window(
                l,
                r,
                d,
                sill,
                head,
                count,
                i * 11 + floor * 5 + self.lot,
                STEEL if floor else BLACK,
                not floor,
                floor == 0 and i == 1 and self.lot in (7, 8, 9, 10, 27),
            )
            if self.lot == 9:
                for x in (l, r):
                    self.solid(WALL, RED, x - 0.058, x + 0.058, d - 0.065, d + 0.04, sill - 0.12, head + 0.1)
                for y in (sill - 0.08, head + 0.04):
                    self.solid(WALL, RED, l - 0.058, r + 0.058, d - 0.065, d + 0.04, y - 0.065, y + 0.065)
            previous = r
        self.solid(WALL, WHITE, previous, self.length, d, d + 0.27, low, high)

    def balcony(self, a, b, d, low, solid=False):
        self.solid(WALL, WHITE, a, b, 0.018, d + 0.08, low, low + 0.155)
        self.solid(WALL, WHITE * 0.72, a, b, 0.02, d, low + 2.88, low + 3.018)
        if solid:
            self.solid(WALL, BLACK, a, b, 0.025, 0.17, low + 0.13, low + 1.01)
        else:
            self.solid(WALL, WHITE, a, b, 0.025, 0.18, low + 0.13, low + 0.87)
            self.solid(FRAME, BLACK, a, b, 0.05, 0.106, low + 1.065, low + 1.115)
            for x in np.linspace(a + 0.07, b - 0.07, 5):
                self.solid(FRAME, BLACK, x - 0.015, x + 0.015, 0.06, 0.10, low + 0.85, low + 1.075)
        if self.tier == 0:
            self.solid(FRAME, BLACK, a + 0.25, b - 0.15, 0.32, 0.68, low + 0.18, low + 0.52)
            for j in range(7):
                x = a + 0.38 + j * (b - a - 0.8) / 6
                self.solid(
                    WALL,
                    (0.18, 0.27, 0.078),
                    x - 0.12,
                    x + 0.11,
                    0.39,
                    0.61,
                    low + 0.52,
                    low + 0.66 + 0.19 * (j % 3),
                )

    def terrace(self, low):
        # Glazed roof-level screen behind the recessed parapet, with projecting
        # steel awning, its rafters, purlins and the balcony rail below it.
        w = self.length
        self.solid(WALL, WHITE, 0, w, 0.04, 1.97, low, low + 0.18)
        self.solid(WALL, WHITE, 0, w, 0.085, 0.29, low + 0.18, low + 0.73)
        self.solid(FRAME, BLACK, 0, w, 0.105, 0.16, low + 0.97, low + 1.04)
        n = 8 if self.tier == 0 else 4
        for i in range(n + 1):
            u = 0.115 + i * (w - 0.23) / n
            self.solid(FRAME, BLACK, u - 0.026, u + 0.026, 0.117, 0.161, low + 0.71, low + 1)
            self.solid(FRAME, STEEL, u - 0.026, u + 0.026, 0.38, 0.45, low + 0.70, low + 2.75)
            self.solid(FRAME, BLACK, u - 0.026, u + 0.026, 0.10, 2.1, low + 2.72, low + 2.81)
            if i < n:
                self.solid(
                    GLASS,
                    (0.462, 0.528, 0.529),
                    u,
                    u + (w - 0.23) / n - 0.017,
                    0.12,
                    2.0,
                    low + 2.81,
                    low + 2.84,
                )
        for d in (0.12, 0.98, 1.78):
            self.solid(FRAME, STEEL, 0.045, w - 0.05, d, d + 0.045, low + 2.8, low + 2.89)

    def corner(self):
        """Continue the block to Calle 47A and Calle 48 along the surveyed party walls."""
        w, depth = self.length, self.depth
        north = self.lot == 27
        # The four-storey section of lot 27 sits against the taller neighbour.
        # Lot 8 has two successive setbacks above its three-storey street wall.
        paint = {7: (0.77, 0.735, 0.642), 8: (0.85, 0.87, 0.855), 27: (0.87, 0.83, 0.75)}[self.lot]
        trim = {7: (0.34, 0.21, 0.142), 8: (0.156, 0.214, 0.249), 27: (0.29, 0.34, 0.278)}[self.lot]
        self.panel(WALL, SHADE, 0, w, 0.05, -2.2, 0.34)
        for floor in range(self.floors):
            y = 0.34 + floor * self.pitch
            top = y + self.pitch
            start = w - 5.94 if north and floor == 3 else 0
            setback = {7: (0.58, 0.76), 8: (0.81, 0.16, 0.16, 0.99, 2.52), 27: (0.3, 0.12, 0.12, 0.26)}[
                self.lot
            ][floor]
            low = y if floor else -2.2
            # The short street-facing walls meet the solid core behind the bays.
            self.panel(WALL, paint, w, start, depth, low, top)
            for u, a, b in [(start, setback, depth), (w, depth, setback)]:
                self.face(WALL, paint, [(u, a, low), (u, b, low), (u, b, top), (u, a, top)])
            if floor:
                self.face(
                    ROOF,
                    SHADE,
                    [(start, 0.04, y), (w, 0.04, y), (w, setback + 0.3, y), (start, setback + 0.3, y)],
                )
            if top >= self.top - 0.01 or (north and floor == 2):
                end = w - 5.94 if north and floor == 2 else w
                self.face(
                    ROOF,
                    (0.58, 0.55, 0.49),
                    [(start, setback, top), (end, setback, top), (end, depth, top), (start, depth, top)],
                )
            if self.tier == 2 or (north and self.tier == 1):
                self.panel(WALL, paint, start, w, setback, y, top)
                for k in range(2 if self.tier == 2 else 4):
                    width = (w - start) / (2 if self.tier == 2 else 4)
                    l = start + k * width + 0.31
                    self.panel(
                        GLASS,
                        (0.135, 0.176, 0.201),
                        l,
                        l + width - 0.62,
                        setback - 0.02,
                        y + (0.89 if floor else 0.19),
                        top - 0.47,
                    )
                if self.tier == 2:
                    continue
            elif not floor:
                self.storey(
                    0,
                    [(0.32, 3.54, 4), (3.86, 5.83, 2), (6.22, w * 0.72, 4), (w * 0.72 + 0.36, w - 0.36, 4)],
                    setback,
                )
                for u in (0, 3.58, 5.91, w * 0.72 + 0.04, w - 0.27):
                    self.solid(WALL, paint, u, u + 0.27, 0.04, setback + 0.13, y, top)
                self.solid(WALL, paint, 0, w, 0.04, setback + 0.15, top - 0.49, top)
            else:
                count = 2 if start else (5 if self.lot == 8 else 4)
                stride = (w - start) / count
                for j in range(count):
                    l = start + stride * j
                    a, b = l + 0.25, l + stride - 0.25
                    self.solid(WALL, paint, l, a, setback, setback + 0.23, y, top)
                    self.solid(WALL, paint, b, l + stride, setback, setback + 0.23, y, top)
                    self.solid(WALL, paint, a, b, setback, setback + 0.23, y, y + 0.88)
                    self.solid(WALL, paint, a, b, setback, setback + 0.23, top - 0.42, top)
                    self.window(a, b, setback, y + 0.88, top - 0.42, 3, 11 * floor + j + self.lot, trim)
            self.solid(FRAME, trim, start, w, setback - 0.10, setback + 0.085, top - 0.152, top - 0.038)
            if self.lot in (7, 27):
                # Recessed returns on the exposed cross-street elevation.
                u, sign = (0, -1) if north else (w, 1)
                if not start:
                    for j in range(2 if north else 4):
                        d = 1.07 + 3.02 * j
                        l, h = y + (0.92 if floor else 0.29), top - 0.49
                        self.solid(
                            FRAME, trim, min(u, u + sign * 0.085), max(u, u + sign * 0.085), d, d + 2.18, l, h
                        )
                        for k in range(3):
                            x = u + sign * 0.095
                            a = d + 0.067 + k * 0.692
                            self.face(
                                GLASS,
                                (0.167 + 0.042 * k, 0.225 + 0.023 * j, 0.268),
                                [
                                    (x, a, l + 0.08),
                                    (x, a + 0.627, l + 0.08),
                                    (x, a + 0.627, h - 0.07),
                                    (x, a, h - 0.07),
                                ],
                            )
                        self.solid(WALL, WHITE, u - 0.16, u + 0.16, d - 0.09, d + 2.27, l - 0.118, l)
            if not floor:
                if self.tier == 0:
                    from unal_steel import letters

                    self.solid(FRAME, BLACK, 4.35, 5.27, -0.014, 0.055, 2.94, 3.19)
                    for tri in letters(self.plate):
                        self.face(
                            FRAME, WHITE, [(4.81 + a * 0.735, -0.018, 3.065 + b * 0.18) for a, b in tri]
                        )
                # Deep shop lintel, projecting metal drip and folded valance.
                self.solid(FRAME, trim, 0.08, w - 0.08, -0.29, 0.21, 2.76, 2.88)
                self.solid(FRAME, trim, 0.08, w - 0.08, -0.31, -0.27, 2.63, 2.81)
        if self.tier < 2:
            start = w - 5.94 if north else 0
            self.solid(WALL, paint, start, w, setback, setback + 0.2, self.top, self.top + 0.29)
            self.solid(WALL, paint, start, w, depth - 0.18, depth, self.top, self.top + 0.29)
            for u in (start, w - 0.15):
                self.solid(WALL, paint, u, u + 0.15, setback + 0.2, depth - 0.18, self.top, self.top + 0.29)

    def build(self, m):
        self.model = m
        self.tier = m.tier
        if self.lot in (7, 8, 27):
            self.corner()
            return
        w = self.length
        depth = self.depth
        # A continuous roof is also the footprint used by the damage solver.
        self.face(
            ROOF,
            (0.68, 0.675, 0.655),
            [(0, 1.85, self.top), (w, 1.85, self.top), (w, depth, self.top), (0, depth, self.top)],
        )
        self.panel(WALL, WHITE * 0.82, w, 0, depth, -2.2, self.top)
        self.panel(WALL, SHADE, 0, w, 0.05, -2.2, 0.34)
        for a, b, u in ((0.05, depth, 0), (depth, 0.05, w)):
            self.face(
                WALL,
                WHITE,
                [(u, a, -2.2), (u, b, -2.2), (u, b, self.top - self.pitch), (u, a, self.top - self.pitch)],
            )
            a = max(a, 1.85)
            b = max(b, 1.85)
            self.face(
                WALL,
                WHITE,
                [
                    (u, a, self.top - self.pitch),
                    (u, b, self.top - self.pitch),
                    (u, b, self.top),
                    (u, a, self.top),
                ],
            )
        for f in range(self.floors):
            y = 0.34 + f * self.pitch
            penthouse = f == self.floors - 1
            if self.tier == 2:
                depth = 1.85 if penthouse else 0.2
                self.panel(WALL, WHITE, 0, w, depth, y, y + self.pitch)
                for l, r in [(1, w * 0.51), (w * 0.58, w - 0.8)]:
                    self.panel(GLASS, (0.23, 0.27, 0.3), l, r, depth - 0.025, y + 0.92, y + 2.5)
                if self.lot == 10 and not penthouse:
                    self.panel(FRAME, BLACK, 3.8, 6.1, 0, y, y + 0.93)
                if self.lot == 9:
                    self.panel(FRAME, RED, 0.1, w - 0.1, depth - 0.036, y + 0.7, y + 0.92)
                if penthouse:
                    self.solid(WALL, WHITE, 0, w, 0.1, 1.88, y, y + 0.65)
                continue
            if penthouse:
                self.storey(f, [(0.45, 5.25, 4), (5.62, w - 0.45, 6)], 1.85)
                self.terrace(y)
            elif self.lot == 10:
                if f:
                    self.storey(
                        f, [(0.54, 3.49, 3), (4.03, 5.84, 2), (6.88, 8.24, 2), (9.05, w - 0.45, 9)], 0.31
                    )
                    self.balcony(3.84, 6.09, 0.31, y, True)
                    self.solid(FRAME, STEEL * 0.65, 8.76, w - 0.18, 0.16, 0.35, y + 0.89, y + 0.96)
                else:
                    self.storey(0, [(0.68, 3.34, 3), (4.41, 6.52, 2), (7.7, w - 0.58, 8)], 1.07)
                    for x in (0, 3.8, 7.23, w - 0.34):
                        self.solid(WALL, WHITE, x, x + 0.34, 0.23, 1.09, 0.34, 3.34)
                    self.solid(WALL, WHITE, 3.73, 7.41, 0.03, 1.12, 2.66, 3.343)
                    self.solid(WALL, WHITE * 0.75, 0, w, 0.18, 1.35, 0.27, 0.46)
            elif self.lot == 9:
                self.storey(
                    f,
                    [(0.49, 3.33, 3), (3.86, 6.09, 2), (6.63, 9.28, 3), (9.79, w - 0.5, 3)],
                    0.20 if f else 0.9,
                )
                if not f:
                    self.solid(WALL, WHITE, 0.03, w, 0.05, 0.98, 2.99, 3.34)
                    for x in (0, 3.45, 6.21, 9.38, w - 0.25):
                        self.solid(WALL, WHITE, x, x + 0.25, 0.065, 0.97, 0.34, 3.1)
            else:
                self.storey(f, [(0.5, 4.86, 4), (5.26, 9.45, 4), (10.1, w - 0.53, 6)], 0.95)
                self.balcony(0.05, 9.87, 0.95, y)
                self.solid(WALL, WHITE, 0.04, 0.35, 0.025, 0.96, y, y + self.pitch)
                self.solid(WALL, WHITE, 9.7, 10.05, 0.025, 0.96, y, y + self.pitch)
                self.solid(WALL, BLACK, 4.84, 5.19, 0.04, 0.98, y, y + self.pitch)
            if f:
                self.solid(FRAME, STEEL, 0, w, 0.118, 0.24, y - 0.083, y - 0.044)
        if self.tier < 2:
            for a, b in ((1.85, 1.99), (self.depth - 0.16, self.depth)):
                self.solid(WALL, WHITE, 0, w, a, b, self.top, self.top + 0.18)
            for u in (0.09, w - 0.125):
                self.solid(WALL, WHITE, u, u + 0.07, 1.86, self.depth, self.top, self.top + 0.18)
            if self.tier == 0:
                from unal_steel import letters

                # The primary street plates come from PDOTEXTO on each parcel.
                u = {9: 3.58, 10: 5.63, 11: 9.88}[self.lot]
                d = {9: 0.051, 10: 0.022, 11: 0.017}[self.lot]
                y = 2.927 if self.lot == 10 else 1.94
                self.solid(FRAME, BLACK, u - 0.276, u + 0.276, d, d + 0.109, y - 0.105, y + 0.105)
                for tri in letters(self.plate):
                    self.face(FRAME, WHITE, [(u + a * 0.471, d - 0.004, y + b * 0.126) for a, b in tri])
                # Downpipe, collars, and aerials along the roofline.
                self.solid(FRAME, STEEL, 0.17, 0.248, 0.085, 0.17, 0.34, self.top - 3)
                for f in range(self.floors - 1):
                    y = 2 + f * self.pitch
                    self.solid(FRAME, BLACK, 0.166, 0.251, 0.079, 0.18, y, y + 0.063)
                for u in (w * 0.29, w * 0.68):
                    self.solid(FRAME, BLACK, u, u + 0.028, 2.8, 2.83, self.top, self.top + 1.42)
                    self.solid(FRAME, BLACK, u - 0.38, u + 0.36, 2.8, 2.83, self.top + 1.36, self.top + 1.39)
