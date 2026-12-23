"""Keep painted road markings on the surveyed surface they belong to."""

import numpy as np

from clean_mesh import packed_array
from roadside_fixtures import ROAD, SurfaceIndex, read_glb


def finish_road_markings(path, write_glb):
    doc, data = read_glb(path)
    binary = bytearray(data)
    if settle_road_markings(doc, binary):
        write_glb(path, doc, binary)


def settle_road_markings(doc, binary):
    adjustments = 0
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        primitives = doc['meshes'][node['mesh']]['primitives']
        markings = [p for p in primitives if doc['materials'][p['material']]['name'] == 'road.marking']
        if not markings:
            continue
        scale = np.asarray(node.get('scale', [1., 1., 1.]))
        translation = np.asarray(node.get('translation', [0., 0., 0.]))
        surfaces = SurfaceIndex()
        for p in primitives:
            if doc['materials'][p['material']]['name'] in ROAD:
                position = packed_array(doc, binary, p['attributes']['POSITION']) * scale + translation
                indices = packed_array(doc, binary, p['indices']).reshape(-1, 3)
                surfaces.add(position[indices])
        surfaces.finalize()
        for p in markings:
            raw = packed_array(doc, binary, p['attributes']['POSITION'])
            positions = raw * scale + translation
            indices = packed_array(doc, binary, p['indices']).reshape(-1, 3)
            faces = positions[indices]
            edge = faces[:, 1:] - faces[:, :1]
            normals = np.cross(edge[:, 0], edge[:, 1])
            flat = normals[:, 1] > .92 * np.linalg.norm(normals, axis=1)
            painted = indices[flat]
            for i in np.unique(painted):
                x, y, z = positions[i]
                support = surfaces.heights((x, z))
                # The highest same-grade surface occludes paint on any lower
                # underlying mesh. Keep paint on its original level at overpasses.
                nearby = max((value for value in support if y + .003 < value <= y + .15), default=None)
                if nearby is not None:
                    level = (nearby + .016 - translation[1]) / scale[1]
                    raw[i, 1] = round(level) if raw.dtype.kind == 'u' else level
                    adjustments += 1
            # A large triangle can bridge a small bump even if all of its
            # corners clear the pavement. Check the center of the painted face.
            lifts = np.zeros(len(raw))
            for face in painted:
                x, y, z = (raw[face] * scale + translation).mean(axis=0)
                support = surfaces.heights((x, z))
                nearby = max((value for value in support if y + .012 < value <= y + .15), default=None)
                if nearby is not None:
                    rise = (nearby - y + .016) / scale[1]
                    np.maximum.at(lifts, face, rise)
            raw[:, 1] += (np.rint(lifts) if raw.dtype.kind == 'u' else lifts).astype(raw.dtype)
            adjustments += np.count_nonzero(lifts)
            if len(raw):
                accessor = doc['accessors'][p['attributes']['POSITION']]
                accessor['min'] = raw.min(axis=0).tolist()
                accessor['max'] = raw.max(axis=0).tolist()
    return adjustments
