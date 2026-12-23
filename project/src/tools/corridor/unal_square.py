"""Plan and levels of the pedestrian island along Carrera 30 (OSM 1565653822)."""

import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline

EAST, CENTRAL, SOUTH, WEST = "0_-2", "0_-1", "0_0", "-1_-2"
RANGES = {EAST: (-160, -80), CENTRAL: (-80, 0), SOUTH: (0, 80), WEST: (-128, -108)}
# The original long road triangles and sidewalks sometimes belong to an adjoining cell.
NORTH = "0_-3"
PAVED = (-156, -52)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def street(z):
    """Two lanes of way 188699723, narrowing at the surveyed façades."""
    mid = 40.365 + (-46.755 - z) * 0.18384
    blend = ease(min((z + 156) / 18, (-54 - z) / 34))
    return mid - 3.445 - blend * 1.04, mid + 3.445 - blend * 2.15


def approach(z):
    # The asphalt edge follows the existing offset of OSM way 89759875.
    return 36.042 - 0.15736 * (z - 1.476)


# Tangent joins fitted to the mapped corners and the extant NQS road shoulders.
# z, x and dx/dz. The cross streets meet the plaza at a skew angle.
_CORNERS = (
    (
        [-160, -158.16, -157.5, -156.5, -154],
        [39.4, 53.0, 55.35, 56.35, street(-154)[0]],
        [7.4, 6.7, 1.65, 0.55, -0.218],
    ),
    (
        [-54, -51, -49, -47, -45.36, -43.75, -41],
        [street(-54)[0], 37.83, 37.89, 38.6, 40.39, 42.35, approach(-41)],
        [-0.18384, -0.07, 0.15, 0.65, 1.69, 0.55, -0.15736],
    ),
    (
        [64, 67, 69, 71, 72.9, 76, 80],
        [approach(64), 25.76, 25.87, 25.19, 23.27, 21.64, 21.21],
        [-0.15736, -0.05, 0.02, -0.8, -0.96, -0.20, -0.0675],
    ),
)
CURVES = tuple(CubicHermiteSpline(z, x, slope) for z, x, slope in _CORNERS)


def side(z):
    """Outside of the plaza curb, including the return at Calle 47A."""
    for curve in CURVES:
        if curve.x[0] <= z <= curve.x[-1]:
            return float(curve(z))
    return street(z)[0] if z < -54 else approach(z)


def frontage(z):
    """Flare the opposite curb into Calle 48 and Calle 47A."""
    # Circular returns start tangent to the street and finish facing
    # the cross street. Sample the arc most densely near the tangent.
    radius = 2.45 if z < -100 else 1.12
    dist = max(0, min(z - PAVED[0], PAVED[1] - z))
    t = max(0, 1 - dist / radius)
    return street(z)[1] + radius * (1 - math.sqrt(1 - t * t))


def back(z):
    # Run the paving under the recessed shop doors, including the two
    # staggered parcels at the ends. Open out onto Calle 48 at the north.
    north = ease((-145 - z) / 4)
    wall = 69.12 + 0.147 * (-128 - z)
    behind = 49.75 - 0.166 * (z + 52.56)
    return behind * (1 - north) + wall * north


def grade(z, y):
    if y <= 0.17:
        # Keep a small lip above the packed 14 cm asphalt where the pavers end.
        return 0.144 + (y - 0.144) * ease(min((z - PAVED[0]) / 2, (PAVED[1] - z) / 2))
    # Shallow approach to the cycle crossing on Calle 48. At the far end
    # taper into the narrower existing NQS sidewalk, beyond the last corner.
    return 0.2 + (y - 0.2) * ease(min((z + 160) / 3, (80 - z) / 8))


def cuts(start, end, tier):
    """Preserve the corner tangents at all three draw distances."""
    step = (1, 2, 4)[tier]
    points = set(range(start, end + 1, step))
    for curve in CURVES:
        for a, b in zip(curve.x[:-1], curve.x[1:], strict=True):
            length = math.hypot(b - a, curve(b) - curve(a))
            n = math.ceil(length / step)
            points.update(np.linspace(a, b, n + 1))
    if tier < 2:
        for d in (0.04, 0.14, 0.36, 0.66):
            points.update((PAVED[0] + d, PAVED[1] - d))
    points.update((*PAVED, -156, -154, -56, -54, -50, -46, -44, -42, -40, 72, 76))
    return sorted(float(z) for z in points if start <= z <= end)


def inset(z):
    # Project the 22 cm curb width onto a constant-z section even where
    # the north return runs almost east-west.
    slope = (side(z + 0.002) - side(z - 0.002)) / 0.004 if -160 < z < 80 else (7.4 if z <= -160 else -0.0675)
    return math.hypot(1, slope)
