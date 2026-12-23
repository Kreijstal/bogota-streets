"""Remove repeated same-facing surfaces and collapsed triangles in packed tiles."""

import numpy as np


def packed_array(doc, payload, index):
    accessor = doc['accessors'][index]
    view = doc['bufferViews'][accessor['bufferView']]
    dtype = np.dtype({5123: '<u2', 5125: '<u4', 5126: '<f4'}[accessor['componentType']])
    width = {'VEC3': 3, 'SCALAR': 1}[accessor['type']]
    start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    return np.ndarray((accessor['count'], width), dtype, payload, start,
                      (view.get('byteStride', width * dtype.itemsize), dtype.itemsize))


def clean_tile_mesh(doc, payload):
    """Keep opposite-facing surfaces used by the single-sided curb materials."""
    dropped_duplicates = 0
    dropped_degenerate = 0
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            position = packed_array(doc, payload, primitive['attributes']['POSITION'])
            indices = packed_array(doc, payload, primitive['indices']).reshape(-1, 3)
            vertices = position[indices].astype(np.float64)
            order = np.lexsort(np.moveaxis(vertices, 2, 0)[::-1], axis=1)
            sorted_vertices = np.take_along_axis(vertices, order[:, :, None], axis=1)
            inversions = ((order[:, 0] > order[:, 1]).astype(np.int8)
                          + (order[:, 0] > order[:, 2]) + (order[:, 1] > order[:, 2]))
            keys = np.column_stack((sorted_vertices.reshape(-1, 9), inversions & 1))
            _, first = np.unique(keys, axis=0, return_index=True)
            selected = np.zeros(len(indices), dtype=bool)
            selected[first] = True
            edges = vertices[:, 1:] - vertices[:, :1]
            area = np.cross(edges[:, 0], edges[:, 1])
            collapsed = (area == 0).all(axis=1)
            dropped_degenerate += np.count_nonzero(collapsed)
            dropped_duplicates += np.count_nonzero(~selected & ~collapsed)
            keep = indices[selected & ~collapsed]
            if len(keep) == len(indices):
                continue
            accessor = doc['accessors'][primitive['indices']]
            view = doc['bufferViews'][accessor['bufferView']]
            indices[:len(keep)] = keep
            # Remove unreachable index data from the compressed stream.
            indices[len(keep):] = 0
            accessor['count'] = keep.size
            view['byteLength'] = keep.nbytes
    return int(dropped_duplicates), int(dropped_degenerate)
