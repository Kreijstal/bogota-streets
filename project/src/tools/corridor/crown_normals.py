"""Smooth closed tree crowns without modifying adjacent grass or open surfaces."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def faceted_groups(faces, normals):
    # Packed and handoff meshes may duplicate positions at UV or normal seams.
    # Discover closed components by comparing positions at sub-millimetre precision.
    points, packed = np.unique(np.round(faces.reshape(-1, 3), 4), axis=0, return_inverse=True)
    packed = packed.reshape(-1, 3)
    edges = np.stack((packed, np.roll(packed, -1, axis=1)), axis=-1).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False, return_labels=True)
    face_labels = labels[packed[:, 0]]
    order = np.argsort(face_labels, kind='stable')
    boundaries = np.flatnonzero(np.diff(face_labels[order])) + 1
    for group in np.split(order, boundaries):
        if not 20 <= len(group) <= 500:
            continue
        bounds = faces[group].reshape(-1, 3)
        extent = np.ptp(bounds, axis=0)
        if extent[1] < 2. or max(extent[[0, 2]]) > 15. or min(extent[[0, 2]]) < 1.:
            continue
        group_edges = edges.reshape(-1, 3, 2)[group].reshape(-1, 2)
        _, uses = np.unique(np.sort(group_edges, axis=1), return_counts=True, axis=0)
        if not np.all(uses == 2):
            continue
        direction_change = np.ptp(normals[group], axis=1)
        flat = float(np.mean(np.max(np.abs(direction_change), axis=1) < .001))
        if flat >= .8:
            yield group, flat


def smooth_crowns(positions, indices, normals):
    """Average incident face normals at coincident vertices across UV seams."""
    faces = positions[indices]
    count = 0
    for group, _ in faceted_groups(faces, normals[indices]):
        vertices = indices[group].ravel()
        _, welded = np.unique(positions[vertices], axis=0, return_inverse=True)
        directions = np.zeros((welded.max() + 1, 3))
        np.add.at(directions, welded, normals[vertices])
        lengths = np.linalg.norm(directions, axis=1)
        if lengths.min() < 1e-6:
            continue
        normals[vertices] = (directions / lengths[:, None])[welded]
        count += 1
    return count
