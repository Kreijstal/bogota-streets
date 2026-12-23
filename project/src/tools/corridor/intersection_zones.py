"""Locate places where surveyed traffic lanes meet at the same grade."""
from collections import defaultdict
import math
import re

import numpy as np

from roadside_fixtures import cross

LANES = {'traffic-lane', 'bus-lane'}
CELL = 16
END_TOLERANCE = 2.8
ZONE_RADIUS = 12


def cells(lo, hi, step):
    x, z = (math.floor(v / step) for v in lo)
    end_x, end_z = (math.floor(v / step) for v in hi)
    return ((i, j) for i in range(x, end_x + 1) for j in range(z, end_z + 1))


def intersection_zones(packets, size):
    roads, segments = [], []
    for tile, packet in packets.items():
        x, z = (int(value) * size for value in tile.split('_'))
        for lane in packet['lanes']:
            if lane['kind'] not in LANES:
                continue
            way = re.search(r'way-([0-9]+)', lane['id'])
            road = way.group(1) if way else lane['id']
            points = np.asarray(lane['localCenterline']) + (x, 0, z)
            for a, b in zip(points, points[1:]):
                roads.append(road)
                segments.append((a, b))
    if not segments:
        return {}

    a, b = np.asarray(segments).transpose(1, 0, 2)
    flat = a[:, [0, 2]]
    directions = (b - a)[:, [0, 2]]
    lengths = np.linalg.norm(directions, axis=1)
    lo = np.minimum(flat, b[:, [0, 2]]) - END_TOLERANCE
    hi = np.maximum(flat, b[:, [0, 2]]) + END_TOLERANCE
    grid, centers = defaultdict(list), {}
    roads = np.asarray(roads)

    for i, (low, high) in enumerate(zip(lo, hi)):
        if lengths[i] < .3:
            continue
        keys = list(cells(low, high, CELL))
        others = np.fromiter({j for key in keys for j in grid[key]}, dtype=int)
        for key in keys:
            grid[key].append(i)
        determinant = cross(directions[i], directions[others])
        meets = ((roads[i] != roads[others])
                 & (abs(determinant) > .5 * lengths[i] * lengths[others]))
        others, determinant = others[meets], determinant[meets]
        if not len(others):
            continue
        offset = flat[others] - flat[i]
        t = cross(offset, directions[others]) / determinant
        u = cross(offset, directions[i]) / determinant
        limit = END_TOLERANCE / lengths[others]
        grade_a = a[i, 1] + t * (b[i, 1] - a[i, 1])
        grade_b = a[others, 1] + u * (b[others, 1] - a[others, 1])
        meets = ((abs(t - .5) <= .5 + END_TOLERANCE / lengths[i])
                 & (abs(u - .5) <= .5 + limit) & (abs(grade_a - grade_b) < .85))
        for (x, z), y in zip(flat[i] + t[meets, None] * directions[i], (grade_a[meets] + grade_b[meets]) / 2):
            centers.setdefault((math.floor(x / 4), math.floor(z / 4), math.floor(y / 2)), (x, y, z))

    zones = defaultdict(list)
    for x, y, z in centers.values():
        for i, j in cells((x - ZONE_RADIUS, z - ZONE_RADIUS), (x + ZONE_RADIUS, z + ZONE_RADIUS), size):
            zones[f'{i}_{j}'].append((x - i * size, y, z - j * size))
    return zones
