"""Build a welded, smooth canopy within a surveyed tree's existing envelope."""

from dataclasses import dataclass
from hashlib import blake2b
from math import pi

import numpy as np


# Match the greens authored for the corridor benchmark in scene_game.html.
FOLIAGE_PALETTE = (0x34502C, 0x3F5A30, 0x4B6535, 0x2C4428, 0x566B38, 0x3A5433)
CROWN_RINGS = 8
CROWN_SIDES = 15


@dataclass(frozen=True)
class TreeCrown:
    positions: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    colors: np.ndarray


def _sphere(phase):
    azimuth = np.arange(CROWN_SIDES) * 2 * pi / CROWN_SIDES + phase
    points = [(0., -1., 0.)]
    triangles = []
    for ring in range(CROWN_RINGS):
        angle = azimuth + (ring % 2 - .5) * pi / CROWN_SIDES
        latitude = (ring + 1) * pi / (CROWN_RINGS + 1)
        # Stagger the neighboring rings and take the edge off straight bands.
        y = -np.cos(latitude + .045 * np.sin(angle * 3 + ring))
        width = np.sqrt(1 - y * y)
        points.extend(zip(np.cos(angle) * width, y, np.sin(angle) * width))
    points.append((0., 1., 0.))
    north = len(points) - 1
    for side in range(CROWN_SIDES):
        other = (side + 1) % CROWN_SIDES
        triangles.append((0, other + 1, side + 1))
        triangles.append((north, north - CROWN_SIDES + side, north - CROWN_SIDES + other))
        for ring in range(CROWN_RINGS - 1):
            a = 1 + ring * CROWN_SIDES
            b = a + CROWN_SIDES
            if ring % 2:
                triangles.extend(((a + side, a + other, b + side), (a + other, b + other, b + side)))
            else:
                triangles.extend(((a + side, a + other, b + other), (a + side, b + other, b + side)))
    return np.asarray(points), np.asarray(triangles)


def _linear_rgb(color):
    rgb = np.array([(color >> shift) & 255 for shift in (16, 8, 0)]) / 255
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def build_tree_crown(root, trunk_top, prior_bounds, stable_key, *, spread=1.):
    """Return a smooth closed leaf mesh with a shared index at every vertex.

    Inputs and the resulting positions use the caller's metre frame. The root
    and the top of the original trunk centerline pin the lower crown. The
    canopy remains inside its previous bounds, with optional lateral inset
    around the trunk for bridge and lane clearance.
    """
    min_corner, max_corner = np.asarray(prior_bounds, dtype=float)
    root = np.asarray(root, dtype=float)
    trunk_top = np.asarray(trunk_top, dtype=float)
    if not 0 < spread <= 1 or np.any(max_corner <= min_corner):
        raise ValueError('invalid canopy envelope or spread')
    if not np.all((min_corner < trunk_top) & (trunk_top < max_corner)):
        raise ValueError('trunk top must meet the existing crown envelope')

    seed = int.from_bytes(blake2b(str(stable_key).encode(), digest_size=8).digest(), 'little')
    rng = np.random.default_rng(seed)
    directions, triangles = _sphere(rng.uniform(0, 2 * pi))
    # Spread the main masses around the branch axes, with uneven widths and
    # heights so the common crown topology never becomes horizontal tiers.
    azimuth = np.linspace(0, 2 * pi, 5, endpoint=False) + rng.uniform(-.44, .44, 5)
    elevation = rng.uniform(-.55, .78, 5)
    width = np.sqrt(1 - elevation**2)
    lobe_axes = np.column_stack((np.cos(azimuth) * width, elevation, np.sin(azimuth) * width))
    local_lobes = np.clip(directions @ lobe_axes.T, 0, 1) ** rng.uniform(4.5, 7.5, 5)
    strengths = rng.uniform(.26, .62, 5)
    phase = rng.uniform(0, 2 * pi, 3)
    volume = 1 + local_lobes @ strengths
    volume += .13 * np.sin(directions @ np.array([3.2, 4.7, 2.4]) + phase[0])
    volume += .06 * np.cos(directions @ np.array([-6.1, 2.6, 5.2]) + phase[1])
    shape = directions * volume[:, None]
    shape -= shape.min(axis=0)
    shape /= np.ptp(shape, axis=0)

    positions = min_corner + shape * (max_corner - min_corner)
    horizontal = (0, 2)
    # Keep a lean up high while pinning the lowest vertex to the trunk's axis.
    anchor = root[list(horizontal)] * .15 + trunk_top[list(horizontal)] * .85
    lower = directions[:, 1]
    towards_axis = np.clip((-.25 - lower) / .75, 0, 1) ** 1.9
    xz = positions[:, horizontal]
    xz = anchor + (xz - anchor) * (1 - towards_axis[:, None]) * spread
    positions[:, horizontal] = np.clip(xz, min_corner[list(horizontal)], max_corner[list(horizontal)])

    a, b, c = positions[triangles].transpose(1, 0, 2)
    face_normals = np.cross(b - a, c - a)
    if np.einsum('ij,ij->', a - positions.mean(axis=0), face_normals) < 0:
        triangles = triangles[:, [0, 2, 1]]
        face_normals *= -1
    normals = np.zeros_like(positions)
    for corner in triangles.T:
        np.add.at(normals, corner, face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    base = _linear_rgb(FOLIAGE_PALETTE[rng.integers(len(FOLIAGE_PALETTE))])
    variation = 1.12 + .10 * lower + .18 * (local_lobes @ strengths)
    variation += .10 * np.sin(directions @ np.array([4.3, -1.7, 3.9]) + phase[2])
    return TreeCrown(positions, triangles, normals, np.clip(base * variation[:, None], 0, 1))
