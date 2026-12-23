"""Correct the orientation of packed street surfaces before using them as road decks."""

import numpy as np

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb


PAVEMENT = frozenset(('road.asphalt', 'road.trunk', 'road.busway', 'road.marking'))
DECKS = frozenset(('bridge.deck', 'bridge.footdeck'))


def orient_road_surfaces(path, add_accessor, write_glb):
    doc, data = read_glb(path)
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    payload = bytearray(data)
    corrected = 0
    primitives = doc['meshes'][node['mesh']]['primitives']
    materials = {row['name']: idx for idx, row in enumerate(doc['materials'])}
    soffits = []
    for part in primitives:
        name = doc['materials'][part['material']]['name']
        if name not in DECKS | PAVEMENT:
            continue
        vertices, indices = mesh_arrays(doc, data, part, scale, origin)
        corners = vertices[indices, :3]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        length = np.linalg.norm(normal, axis=1)
        reversed_top = normal[:, 1] < -.70 * length
        if name in PAVEMENT:
            # Clipping can reverse a small face without changing its authored
            # normal. Paving also includes bevels that really do face down.
            reversed_top &= (vertices[indices, 4] > .55).all(axis=1)
        if name == 'bridge.footdeck':
            # Keep horizontal undersides. The backwards faces on the stairs
            # are the continuous sloped surfaces between the handrails.
            reversed_top &= np.linalg.norm(normal[:, [0, 2]], axis=1) > .10 * length
        if not reversed_top.any():
            continue
        corrected += int(reversed_top.sum())
        flipped = indices.copy()
        flipped[reversed_top] = indices[reversed_top][:, [0, 2, 1]]
        if name in DECKS:
            # The level span already has a soffit. Close the restored ramp
            # slopes too, using a downward-facing surface under each tread.
            ramp = vertices[indices[reversed_top]]
            ramp[:, :, 1] -= .34 if name == 'bridge.deck' else .18
            soffits.append(ramp)
            faces = vertices[flipped]
            faces[reversed_top, :, 3:6] = (-normal[reversed_top] / length[reversed_top, None])[:, None, :]
            append_geometry(doc, payload, part, faces.reshape(-1, 8), origin, scale, add_accessor)
        else:
            indices = np.ascontiguousarray(flipped.ravel())
            part['indices'] = add_accessor(doc, payload, indices, 5123 if indices.itemsize == 2 else 5125,
                                           len(indices), 'SCALAR', 34963)
    added = 0
    draws = 0
    if soffits and 'road.separator' in materials:
        added = sum(len(part) for part in soffits)
        part = {'material': materials['road.separator'], 'mode': 4}
        append_geometry(doc, payload, part, np.concatenate(soffits).reshape(-1, 8), origin, scale, add_accessor)
        primitives.append(part)
        draws = 1
    if corrected:
        doc.setdefault('extras', {})['correctedRoadWinding'] = corrected
        write_glb(path, doc, compact_views(doc, payload))
    return corrected, added, draws
