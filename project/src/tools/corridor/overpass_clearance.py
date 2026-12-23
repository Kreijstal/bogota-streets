"""Fit the pedestrian span over the General Santander road decks."""

import numpy as np

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb


SANTANDER = '-8_7'
PARTS = {'bridge.footdeck', 'station.steel', 'station.yellow'}


def smooth_rise(value, start, end):
    fraction = np.clip((value - start) / (end - start), 0., 1.)
    return fraction**2 * (3 - 2 * fraction)


def fit_santander_footbridge(path, size, add_accessor, write_glb):
    if path.name.split('.')[0] != SANTANDER:
        return 0
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('santanderFootbridgeClearance'):
        return 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    offset_x, offset_z = -8 * size, 7 * size
    payload = bytearray(data)
    total = 0
    for part in mesh['primitives']:
        material = doc['materials'][part['material']]['name']
        if material not in PARTS and material != 'road.curb':
            continue
        vertices, indices = mesh_arrays(doc, data, part, scale, origin)
        x, y, z = vertices[:, :3].T
        x = x + offset_x
        z = z + offset_z
        # The crossing and its access branches share this rise. The approach
        # toes remain on the surveyed terrain while the span clears both roads.
        along = smooth_rise(z, 4720., 4746.) * smooth_rise(z, 4814., 4787.)
        across = smooth_rise(x, -5106., -5088.) * smooth_rise(x, -5018., -5055.)
        land = 2.45 + .035 * (z - 4720.)
        height = smooth_rise(y - land, 0., 4.)
        lift = 5.6 * along * across * height
        if material == 'road.curb':
            # The pedestrian span also carries a concrete edge. Select its
            # transverse faces without moving the parallel vehicle parapets.
            width = np.ptp(x[indices], axis=1)
            length = np.ptp(z[indices], axis=1)
            transverse = length > 2.4 * width
            edge = np.abs(x - (-5075. + .258 * (z - 4740.))) < 3.2
            attached = transverse & edge[indices].all(axis=1) & (y[indices].min(axis=1) > 8.)
            lifted = np.zeros(len(x), dtype=bool)
            lifted[indices[attached]] = True
            lift = np.where(lifted, lift, 0.)
        affected = (lift[indices] > .0001).any(axis=1)
        if not affected.any():
            continue
        total += int(affected.sum())
        vertices[:, 1] += lift
        faces = vertices[indices]
        points = faces[affected, :, :3]
        normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        faces[affected, :, 3:6] = (normal / np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-8))[:, None, :]
        append_geometry(doc, payload, part, faces.reshape(-1, 8), origin, scale, add_accessor)
    if total:
        doc.setdefault('extras', {})['santanderFootbridgeClearance'] = total
        write_glb(path, doc, compact_views(doc, payload))
    return total
