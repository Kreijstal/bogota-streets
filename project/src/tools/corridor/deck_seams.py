"""Join matching ramp edges where a packed render cell omitted the crossing strip."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from deck_surfaces import DECKS
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb, SurfaceIndex


def boundary_edges(corners):
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    magnitude = np.linalg.norm(n, axis=1)
    upward = n[:, 1] > .7 * magnitude
    surface = corners[upward]
    normals = n[upward] / magnitude[upward, None]
    _, remap = np.unique(np.rint(surface.reshape(-1, 3) * 100).astype(np.int32), axis=0, return_inverse=True)
    faces = remap.reshape(-1, 3)
    edges = np.sort(np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel())), axis=1)
    _, ids, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    loose = ids[counts == 1]
    points = surface[loose // 3]
    positions = np.arange(len(loose)), loose % 3
    left = points[positions]
    right = points[positions[0], (positions[1] + 1) % 3]
    return surface, (left, right, points.mean(axis=1), normals[loose // 3])


def match_edges(corners, is_footbridge):
    surface, (left, right, inside, normals) = boundary_edges(corners)
    edge = (right - left)[:, [0, 2]]
    lengths = np.linalg.norm(edge, axis=1)
    keep = (lengths >= 1.1) & (lengths <= (4.8 if is_footbridge else 16.))
    keep &= abs(right[:, 1] - left[:, 1]) < lengths * .14
    left, right, inside, normals, edge, lengths = (values[keep] for values in (left, right, inside, normals, edge, lengths))
    if len(left) < 2:
        return []
    center = (left + right) / 2
    axis = edge / lengths[:, None]
    across = axis[:, ::-1] * [1, -1]
    inward = np.sum((inside - center)[:, [0, 2]] * across, axis=1)
    outward = -np.sign(inward[:, None]) * across
    position = center[:, [0, 2]]
    nearby = cKDTree(position).query_pairs(7.5 if is_footbridge else 10., output_type='ndarray')
    index = SurfaceIndex()
    index.add(surface)
    index.finalize()
    candidates = []
    for i, j in nearby:
        shift = position[j] - position[i]
        distance = np.linalg.norm(shift)
        if distance < .022 or abs(lengths[i] - lengths[j]) > max(.24, .10 * lengths[i]):
            continue
        if min(np.dot(outward[i], shift), np.dot(outward[j], -shift)) < distance * .94:
            continue
        if abs(np.dot(axis[i], axis[j])) < .985 or abs(np.dot(axis[i], shift)) > .48:
            continue
        difference = center[j, 1] - center[i, 1]
        slopes = -(normals[[i, j]][:, [0, 2]] @ shift) / normals[[i, j], 1]
        if max(abs(slopes - difference)) > .18 + distance * .026:
            continue
        if distance > .28 and (abs(difference / distance) < .11 or np.sign(slopes[0]) != np.sign(slopes[1])):
            continue
        midpoint = (center[j] + center[i]) / 2
        if any(abs(h - midpoint[1]) < .16 for h in index.heights(midpoint[[0, 2]])):
            continue
        candidates.append((distance, int(i), int(j)))
    used = set()
    bridges = []
    for _, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        a, b = left[j], right[j]
        if np.dot(axis[i], axis[j]) < 0:
            a, b = b, a
        bridges.append(np.array([left[i], right[i], b, a]))
        used.update((i, j))
    return bridges


def stitch_ramp_edges(path, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('stitchedRampEdges'):
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    primitives = doc['meshes'][node['mesh']]['primitives']
    palette = {m['name']: i for i, m in enumerate(doc['materials'])}
    faces_by_material = defaultdict(list)
    for part in primitives:
        material = doc['materials'][part['material']]['name']
        if material in DECKS:
            vertices, indices = mesh_arrays(doc, data, part, scale, origin)
            faces_by_material[material].append(vertices[indices, :3])
    new_faces = defaultdict(list)
    joined = 0

    def emit(tag, corners, orientation=None):
        for face in (corners[[0, 1, 2]], corners[[0, 2, 3]]):
            n = np.cross(face[1] - face[0], face[2] - face[0])
            norm = np.linalg.norm(n)
            if norm < .00001:
                continue
            if orientation is not None and n[1] * orientation < 0:
                face = face[[0, 2, 1]]
                n = -n
            uv = face[:, [0, 2]] if orientation is not None else np.column_stack((face[:, 0] + face[:, 2], face[:, 1]))
            new_faces[tag].append(np.column_stack((face, np.tile(n / norm, (3, 1)), uv)))

    for name, sections in faces_by_material.items():
        foot = name == 'bridge.footdeck'
        for gap in match_edges(np.concatenate(sections), foot):
            emit(name, gap, 1.)
            joined += 1
            side = 'station.steel' if foot and 'station.steel' in palette else 'road.separator'
            if side not in palette:
                continue
            underside = gap - [0., .18 if foot else .34, 0.]
            emit(side, underside, -1.)
            for i, j in ((0, 3), (2, 1)):
                sidewall = np.array([gap[i], gap[j], underside[j], underside[i]])
                emit(side, sidewall)
                emit(side, sidewall[::-1])
    payload = bytearray(data)
    for name, faces in new_faces.items():
        part = {'material': palette[name], 'mode': 4}
        append_geometry(doc, payload, part, np.concatenate(faces), origin, scale, add_accessor)
        primitives.append(part)
    if joined:
        doc.setdefault('extras', {})['stitchedRampEdges'] = joined
        write_glb(path, doc, compact_views(doc, payload))
    return joined, sum(map(len, new_faces.values())), len(new_faces)
