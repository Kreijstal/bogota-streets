"""Restore a surveyed bridge approach omitted by the old render-cell clipper."""

import math
import numpy as np

from roadside_fixtures import read_glb
from station_grades import ground_height


TILE = '0_-4'
# Tile-local endpoints of the surviving deck and ramp near 7 de Agosto.
# The inner points are the original deck's cuts at the render-cell lines.
DECK_EDGE = [(159.58, -2.28, 239.34), (160.0, -2.28, 239.76),
             (160.24, -2.28, 240.0), (164.78, -2.21, 244.60)]
RAMP_EDGE = [(165.27, -3.96, 233.72), (170.48, -3.81, 238.98)]


def repair_bridge_approach(path, packets, size, step, add_accessor, write_glb):
    doc, old = read_glb(path)
    if doc.get('extras', {}).get('sevenAugustApproach'):
        return 0, 0
    payload = bytearray(old)
    node = doc['nodes'][0]
    mesh = doc['meshes'][node['mesh']]
    material = {row['name']: i for i, row in enumerate(doc['materials'])}
    scale = np.asarray(node['scale'])
    origin = np.asarray(node['translation'])
    groups = {}

    def quad(key, a, b, c, d, both=False, vertical=False):
        for corners in [(a, b, c), (a, c, d)]:
            p, q, r = np.asarray(corners)
            n = np.cross(q - p, r - p)
            n /= np.linalg.norm(n)
            uvs = [(x, y if vertical else z) for x, y, z in corners]
            out = groups.setdefault(key, [])
            out.extend((point, n, uv) for point, uv in zip(corners, uvs))
            if both:
                out.extend((point, -n, uv) for point, uv in zip(reversed(corners), reversed(uvs)))

    distance = math.dist(DECK_EDGE[0], DECK_EDGE[-1])
    start, end = map(np.asarray, RAMP_EDGE)
    lower = [start + (end - start) * (math.dist(DECK_EDGE[0], point) / distance) for point in DECK_EDGE]
    for i in range(len(DECK_EDGE) - 1):
        quad('bridge.deck', DECK_EDGE[i], DECK_EDGE[i+1], lower[i+1], lower[i])
    for a, b in [(DECK_EDGE[0], lower[0]), (DECK_EDGE[-1], lower[-1])]:
        ax, ay, az = a
        bx, by, bz = b
        ga = ground_height(packets, size, step, ax, az - 4 * size)
        gb = ground_height(packets, size, step, bx, bz - 4 * size)
        quad('road.separator', (ax, ga, az), (bx, gb, bz), b, a, both=True, vertical=True)
        quad('road.curb', a, b, (bx, by + .92, bz), (ax, ay + .95, az), both=True, vertical=True)

    for name, vertices in groups.items():
        p, n, uv = map(np.asarray, zip(*vertices))
        p = np.ascontiguousarray((p - origin) / scale, dtype=np.float32)
        n = np.ascontiguousarray(n, dtype=np.float32)
        uv = np.ascontiguousarray(uv, dtype=np.float32)
        attrs = {
            'POSITION': add_accessor(doc, payload, p, 5126, len(p), 'VEC3', 34962,
                                     [p.min(axis=0).tolist(), p.max(axis=0).tolist()]),
            'NORMAL': add_accessor(doc, payload, n, 5126, len(n), 'VEC3', 34962),
            'TEXCOORD_0': add_accessor(doc, payload, uv, 5126, len(uv), 'VEC2', 34962),
        }
        idx = np.arange(len(p), dtype=np.uint16)
        index = add_accessor(doc, payload, idx, 5123, len(idx), 'SCALAR', 34963)
        mesh['primitives'].append({'attributes': attrs, 'indices': index, 'material': material[name], 'mode': 4})

    doc.setdefault('extras', {})['sevenAugustApproach'] = True
    write_glb(path, doc, payload)
    return sum(len(rows) // 3 for rows in groups.values()), len(groups)
