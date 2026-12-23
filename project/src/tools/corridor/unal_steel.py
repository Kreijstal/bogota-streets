"""Steel frames, foot plates and the temporary truck-exit sign at the west curb."""

import math
from itertools import pairwise

import numpy as np
from unal_plaza import CONCRETE, IRON, METAL, STEEL, WEST, ZINC, tube
from unal_ramp import beam

# Outer channels follow the packed m17 edge vertices at the switchbacks.
FACES = {
    WEST: [
        [
            (-38.53, 5.57, -156.15),
            (-37.73, 3.72, -138.85),
            (-37.46, 3.26, -133.03),
            (-31.69, 2.96, -133.30),
            (-31.99, 2.47, -139.41),
            (-32.88, 0.50, -157.84),
        ]
    ],
    "0_-2": [
        [
            (38.31, 0.46, -134.51),
            (36.84, 1.82, -121.84),
            (36.17, 2.28, -116.06),
            (41.57, 2.53, -115.70),
            (42.29, 3.03, -121.68),
            (43.96, 4.50, -135.39),
            (44.65, 5.0, -141.10),
        ]
    ],
}
# Axis and seat elevation of the active structural piers.
SEATS = {
    WEST: [(-36.661, -148.244, 4.215), (-33.692, -134.71, 2.505), (-33.684, -143.488, 1.522)],
    "0_-2": [(39.584, -117.334, 1.959), (42.095, -132.512, 3.669), (35.312, -143.261, 5.379)],
}


def fittings(m, cell):
    if m.tier == 2:
        return
    for line in FACES[cell]:
        for start, end in pairwise(line):
            p, q = np.asarray(start), np.asarray(end)
            center = np.array([-34.9, 0, -142.0]) if cell == WEST else np.array([40.0, 0, -125.0])
            dx, _, dz = q - p
            out = np.array([dz, 0.0, -dx]) / math.hypot(dx, dz)
            if np.dot(out, p - center) < 0:
                out = -out
            for y, width, h, tint in [(-0.54, 0.145, 0.07, STEEL), (-0.088, 0.141, 0.064, ZINC)]:
                offset = out * 0.032 + [0, y, 0]
                beam(m, p + offset, q + offset, width, h, tint)
            points = np.linspace(p, q, max(2, round(math.dist(p, q) / 1.07)) + 1)
            for i, (a, b) in enumerate(pairwise(points)):
                # Underfloor crossbeams tie the two edge channels together.
                if abs(out[0]) > 0.90 and i % 2 == 0 and a[1] > 0.8:
                    foot = a - [0, 0.245, 0]
                    beam(m, foot, foot - 2.94 * out, 0.095, 0.203, STEEL)
                    beam(m, a - [0, 0.40, 0], foot - 1.42 * out, 0.062, 0.105, IRON)

                a = a + 0.052 * out
                b = b + 0.052 * out
                u, v = (a, b) if i % 2 else (b, a)
                beam(m, u - [0, 0.5, 0], v - [0, 0.11, 0], 0.047, 0.062, STEEL)
                if m.tier == 0:
                    m.block(METAL, ZINC, a[0], a[2], 0.094, 0.088, a[1] - 0.54, a[1] - 0.075)
                    for h in (0.151, 0.436):
                        x = a - [0, h, 0]
                        tube(m, x + 0.038 * out, x + 0.064 * out, 0.021, IRON, 6)
    for x, z, h in SEATS[cell]:
        if cell != WEST:
            m.block(CONCRETE, (0.66, 0.645, 0.609), x, z, 0.81, 0.81, 0.316, 0.48)
            m.block(METAL, IRON, x, z, 0.71, 0.71, 0.48, 0.53)
        m.block(METAL, STEEL, x, z, 0.65, 0.65, h - 0.205, h - 0.103)
        m.block(METAL, IRON, x, z, 0.89, 0.73, h - 0.112, h + 0.053)
        if h < 1.6:
            continue
        # The switchback rests on a splayed transverse frame below the deck.
        turn = abs(z + 134.71) < 0.02 or abs(z + 117.334) < 0.02
        spread = 1.36 if turn else 0.926
        if cell == WEST and turn:
            x -= 0.94
        if cell != WEST and turn:
            x -= 0.54
        for sign in (-1, 1):
            u = x + sign * spread
            v = z + sign * 0.074
            m.block(CONCRETE, (0.70, 0.69, 0.65), u, v, 0.427, 0.47, 0.29, 0.474)
            m.block(METAL, IRON, u, v, 0.40, 0.414, 0.474, 0.532)
            base = np.array([u, 0.532, v])
            seat = np.array([u + sign * 0.396, h - 0.045, v])
            tube(m, base, seat, 0.11, STEEL, 10)
            tube(m, base, base + [0, 0.135, 0], 0.151, ZINC)
            tube(m, seat - [0, 0.081, 0], seat + [0, 0.032, 0], 0.139, IRON)
            tube(
                m,
                base + [0, 0.091, 0.14 * sign],
                [x - sign * spread, h - 0.086, v + sign * 0.14],
                0.052,
                STEEL,
                6,
            )
            if m.tier == 0:
                for dx in (-0.148, 0.148):
                    for dz in (-0.154, 0.154):
                        m.turn(
                            METAL, STEEL, (u + dx, 0.531, v + dz), [(0, 0.023), (0.041, 0.023), (0.041, 0)], 6
                        )
        for u in (x - spread, x, x + spread):
            # Bearing stool beneath the shallow deck plate.
            m.block(METAL, STEEL, u, z, 0.145, 0.186, h - 0.053, h + 0.368)
        for y in (0.80, h - 0.096):
            beam(
                m,
                np.array([x - spread, y, z - 0.074]),
                np.array([x + spread, y, z + 0.074]),
                0.126,
                0.135,
                STEEL,
            )


def west_sign(m):
    # Viewed looking south. The sign and its offset precede the hydrant.
    x = m.s.edge(WEST, -138.87) - 0.58
    z = -138.87
    m.obstacle("warning sign", x, z, 0.069, 0.069, 2.831)
    m.turn(METAL, STEEL, (x, 0.34, z), [(0, 0.072), (0.05, 0.072), (0.06, 0.033), (2.486, 0.031)], 8)
    m.block(METAL, IRON, x, z, 1.086, 0.072, 2.212, 2.879)
    m.block(METAL, (0.98, 0.239, 0.026), x, z - 0.043, 1.054, 0.02, 2.23, 2.861)
    if m.tier == 2:
        return
    for y in (2.34, 2.71):
        m.block(METAL, STEEL, x, z + 0.061, 0.94, 0.055, y, y + 0.051)
        for offset in (-0.481, 0.481):
            tube(m, [x + offset, y, z - 0.053], [x + offset, y, z - 0.063], 0.012, IRON, 6)
    if m.tier == 0:
        for text, width, y in (("SALIDA DE", 0.72, 2.675), ("VOLQUETAS", 0.915, 2.467)):
            for tri in letters(text):
                m.face(
                    METAL, (0.018, 0.016, 0.014), [[x - width * u, y + 0.128 * v, z - 0.055] for u, v in tri]
                )
        x = m.s.edge(WEST, -139.43) - 0.668
        m.block(CONCRETE, (0.545, 0.517, 0.467), x, -139.43, 0.67, 0.614, 0.316, 0.345)
        m.block(METAL, IRON, x, -139.43, 0.345, 0.328, 0.345, 0.349)
        m.block(METAL, (0.097, 0.329, 0.33), x, -139.43, 0.305, 0.282, 0.346, 0.353)


def rail_details(model, caps, cell):
    # The handrail instances give the exact tangent and slope of each run.
    # Fit the safety rods beneath the yellow grip without changing its height.
    if model.tier > 1:
        return
    for v in caps:
        if (v[12] < 0) != (cell == WEST):
            continue
        axis = v[8:11] * 0.5
        for offset in (-0.413, -0.623) if model.tier == 0 else (-0.56,):
            c = v[12:15] + [0, offset, 0]
            beam(model, c - axis, c + axis, 0.031, 0.034, STEEL)
        c = v[12:15] + [0, 0.045, 0]
        beam(model, c - axis, c + axis, 0.159, 0.044, STEEL)


def plate_sides(points):
    # Both triangles of a side share the same end vertices, but one triangle
    # only includes the lower vertex at an end. Use the whole channel profile.
    p = points.copy()
    top = {}
    for x, y, z in points[:, :, :3].reshape(-1, 3):
        top[x, z] = max(top.get((x, z), -10), y)
    for tri in p:
        for i, (x, y, z) in enumerate(tri[:, :3]):
            at_landing = (x < -30 and z > -157.93) or (x > 35 and z > -140.35)
            if at_landing and y < top[x, z] - 0.50:
                tri[i, 1] += 0.40
    return p


def letters(text):
    """Project the bundled vector font as normalized, triangulated outlines."""
    import shapely as sh
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    from tunnel_calle26 import triangles

    font = FontProperties(family="DejaVu Sans", weight="bold")
    path = TextPath((0, 0), text, prop=font, size=1)
    bounds = path.get_extents()
    ink = sh.Polygon()
    for contour in path.to_polygons():
        ink = ink.symmetric_difference(sh.Polygon(contour))
    for tri in triangles(ink):
        yield (tri - [bounds.x0, bounds.y0]) / [bounds.width, bounds.height] - 0.5
