"""Clear stray divider faces at graded lane splits and merges."""

import numpy as np

from intersection_surfaces import area, bins, compact_views, intersection, lane_masks, mesh_arrays, remove_covered
from collision_footprints import PlanarGeometry
from roadside_fixtures import read_glb


DIVIDERS = {'road.separator', 'road.curb'}
# At these mapped lane splits, dividers from the through carriageway
# extend into the shared area between the branches.
MERGES = ((-3724., 4478., 28.), (3215., -10051., 48.), (3139., -9550., 25.))


def append_geometry(doc, payload, part, geometry, origin, scale, add_accessor):
    unique, inverse = np.unique(geometry.astype(np.float32), axis=0, return_inverse=True)
    positions = np.ascontiguousarray((unique[:, :3] - origin) / scale, dtype=np.float32)
    normals = unique[:, 3:6]
    normals = np.ascontiguousarray(normals / np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-8),
                                 dtype=np.float32)
    uv = np.ascontiguousarray(unique[:, 6:], dtype=np.float32)
    part['attributes'] = {
        'POSITION': add_accessor(doc, payload, positions, 5126, len(positions), 'VEC3', 34962,
                                 [positions.min(axis=0).tolist(), positions.max(axis=0).tolist()]),
        'NORMAL': add_accessor(doc, payload, normals, 5126, len(normals), 'VEC3', 34962),
        'TEXCOORD_0': add_accessor(doc, payload, uv, 5126, len(uv), 'VEC2', 34962),
    }
    indices = inverse.astype(np.uint16 if len(positions) <= 65536 else np.uint32)
    part['indices'] = add_accessor(doc, payload, indices, 5123 if indices.itemsize == 2 else 5125,
                                   len(indices), 'SCALAR', 34963)


def finish_lanes(path, lanes, size, add_accessor, write_glb):
    if not lanes:
        return 0, 0, 0
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('finishedLaneFaces'):
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    tile = np.asarray([int(v) * size for v in path.name.split('.')[0].split('_')])
    merges = [(np.array([x, z]) - tile, radius) for x, z, radius in MERGES
              if np.all(tile - radius <= [x, z]) and np.all(tile + size + radius >= [x, z])]
    occupied = set()
    for lane in lanes:
        points = np.asarray(lane['localCenterline'])[:, [0, 2]]
        occupied.update(bins(points.min(axis=0) - 2, points.max(axis=0) + 2))
    prisms, grid = lane_masks(lanes, occupied, half_width=1.69, height=.96, depth=.22)
    merge_prisms, merge_grid = lane_masks(lanes, occupied, half_width=2.8, height=1.35, depth=.22) if merges else ([], {})
    changed, delta, draws = 0, 0, len(mesh['primitives'])
    payload = bytearray(data)
    geos = PlanarGeometry()
    for part in mesh['primitives'][:]:
        material = doc['materials'][part['material']]['name']
        if material not in DIVIDERS:
            continue
        vertices, indices = mesh_arrays(doc, data, part, scale, origin)
        faces = vertices[indices]
        midpoint = faces.mean(axis=1)
        affected = np.zeros(len(faces), dtype=bool)
        pieces = []
        # Clip against the graded lane itself. A fragment can sit between
        # two pavement meshes, so intersecting only the paving misses it.
        for i, face in enumerate(faces):
            xz = face[:, [0, 2]]
            cells = list(bins(xz.min(axis=0), xz.max(axis=0)))
            merge = any(np.linalg.norm(midpoint[i, [0, 2]] - c) < radius for c, radius in merges)
            active_prisms, active_grid = (merge_prisms, merge_grid) if merge else (prisms, grid)
            candidates = {j for key in cells for j in active_grid.get(key, ())}
            covered = [hit for j in sorted(candidates) if area(hit := intersection(face, active_prisms[j])) > .0008]
            if not covered:
                continue
            fragments = remove_covered(geos, face, covered)
            if fragments is None:
                continue
            affected[i] = True
            pieces.extend(tri for tri in fragments if area(tri) > .0004)
            faces[i] = np.nan
        if not affected.any():
            continue
        changed += int(affected.sum())
        survivors = faces[np.isfinite(faces[:, 0, 0])]
        final = np.concatenate((survivors, np.asarray(pieces).reshape(-1, 3, 8)))
        delta += len(final) - len(indices)
        if len(final):
            append_geometry(doc, payload, part, final.reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
    if changed:
        doc.setdefault('extras', {})['finishedLaneFaces'] = changed
        write_glb(path, doc, compact_views(doc, payload))
    return changed, delta, len(mesh['primitives']) - draws
