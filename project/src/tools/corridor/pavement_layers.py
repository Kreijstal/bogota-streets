"""Remove double surfaces where same-grade carriageways share pavement."""

from collections import defaultdict

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, compact_views, intersection, mesh_arrays, remove_covered, road_masks
from lane_finish import append_geometry
from roadside_fixtures import read_glb


# Prefer the dedicated transit ribbon, then the main carriageway. Approaches
# to flyovers are separate meshes and retain their own vertical profiles.
PRIORITY = {'road.busway': 0, 'road.trunk': 1, 'road.asphalt': 2}
SAME_GRADE = .055
COMPLETE_MARKER = 'mergedCarriagewayPavement'
DECK_MARKER = 'mergedDeckPavement'
DECK = 'bridge.deck'
PLAN = [0, 2]


def merge_carriageway_pavement(path, add_accessor, write_glb):
    """Resolve overlaps between road triangles, including faces in the same draw."""
    return merge_pavement(path, add_accessor, write_glb, COMPLETE_MARKER)


def merge_deck_pavement(path, add_accessor, write_glb):
    """Keep a single deck top at joins and retain the approach outside the deck."""
    return merge_pavement(path, add_accessor, write_glb, DECK_MARKER)


def merge_pavement(path, add_accessor, write_glb, marker):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get(marker):
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    draw_count = len(mesh['primitives'])
    decks = marker == DECK_MARKER
    priorities = {**PRIORITY, DECK: -1} if decks else PRIORITY
    if decks and not any(doc['materials'][p['material']]['name'] == DECK for p in mesh['primitives']):
        return 0, 0, 0
    batches = {}
    for i, part in enumerate(mesh['primitives']):
        name = doc['materials'][part['material']]['name']
        if name not in priorities:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        batches[i] = (priorities[name], vertices[ids])
    replacements = weld_pavement_faces(batches, deck_priority=priorities[DECK] if decks else None)

    binary = bytearray(data)
    delta = 0
    empty = set()
    for i, updates in replacements.items():
        part = mesh['primitives'][i]
        faces = batches[i][1]
        remaining = replace_faces(faces, updates)
        delta += len(remaining) - len(faces)
        if len(remaining):
            append_geometry(doc, binary, part, remaining.reshape(-1, 8), origin, scale, add_accessor)
        else:
            empty.add(i)
    changed = sum(map(len, replacements.values()))
    if changed:
        mesh['primitives'] = [part for i, part in enumerate(mesh['primitives']) if i not in empty]
        doc.setdefault('extras', {})[marker] = changed
        write_glb(path, doc, compact_views(doc, binary))
    return changed, delta, len(mesh['primitives']) - draw_count


def replace_faces(faces, updates):
    remaining = [face for k, face in enumerate(faces) if k not in updates]
    remaining.extend(piece for pieces in updates.values() for piece in pieces)
    return np.asarray(remaining).reshape(-1, 3, 8)


def weld_pavement_faces(batches, *, deck_priority=None):
    ordered = []
    for i, (priority, faces) in batches.items():
        xyz = faces[:, :, :3]
        normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        for k in np.flatnonzero(normal[:, 1] > .8 * np.linalg.norm(normal, axis=1)):
            corners = xyz[k]
            ordered.append((priority, -corners[:, 1].mean(), i, k))

    geos = PlanarGeometry()
    cutters, grid = [], defaultdict(set)
    replacements = defaultdict(dict)
    for priority, _, i, k in sorted(ordered):
        face = batches[i][1][k]
        xyz = face[:, :3]
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        keys = tuple(bins(lo[PLAN], hi[PLAN]))
        peers = {j for key in keys for j in grid[key]}
        covered = []
        for j in sorted(peers):
            low, high, bottom, top, planes = cutters[j]
            if bottom - SAME_GRADE > hi[1] or top + SAME_GRADE < lo[1]:
                continue
            if (high <= lo[PLAN]).any() or (low >= hi[PLAN]).any():
                continue
            hit = intersection(face, planes)
            if area(hit) > .003:
                covered.append(hit)
        remaining = remove_covered(geos, face, covered, min_cut=.004, min_remaining=.00001) if covered else None
        if remaining is not None:
            replacements[i][k] = remaining
        # Index only accepted pavement. An omitted face cannot cover another
        # road at a different grade in the next iteration.
        accepted = [face] if remaining is None else remaining
        if accepted and (deck_priority is None or priority == deck_priority):
            next_cuts, next_grid = road_masks(np.asarray(accepted)[:, :, :3], -SAME_GRADE, SAME_GRADE)
            for key, ids in next_grid.items():
                grid[key].update(len(cutters) + j for j in ids)
            cutters.extend(next_cuts)

    return replacements


def resolve_pavement_layers(path, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('resolvedPavementLayers'):
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    layers = []
    for i, part in enumerate(mesh['primitives']):
        name = doc['materials'][part['material']]['name']
        if name not in PRIORITY:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        layers.append((PRIORITY[name], i, part, vertices[ids]))
    if len(layers) < 2:
        return 0, 0, 0
    geos = PlanarGeometry()
    payload = bytearray(data)
    changed, face_delta, draws = 0, 0, len(mesh['primitives'])
    cutters, grid = [], {}
    for _, _, part, faces in sorted(layers):
        remaining = []
        removed = 0
        for face in faces:
            xyz = face[:, :3]
            normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            if normal[1] < .80 * np.linalg.norm(normal):
                remaining.append(face)
                continue
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            ids = {i for key in bins(lo[[0, 2]], hi[[0, 2]]) for i in grid.get(key, ())}
            covered = []
            for i in ids:
                low, high, bottom, top, planes = cutters[i]
                if bottom - SAME_GRADE > hi[1] or top + SAME_GRADE < lo[1]:
                    continue
                if (high <= lo[[0, 2]]).any() or (low >= hi[[0, 2]]).any():
                    continue
                if len(hit := intersection(face, planes)) >= 3 and area(hit) > .003:
                    covered.append(hit)
            replacement = remove_covered(geos, face, covered) if covered else None
            if replacement is None:
                remaining.append(face)
            else:
                removed += 1
                remaining.extend(replacement)
        if removed:
            changed += removed
            face_delta += len(remaining) - len(faces)
            if remaining:
                append_geometry(doc, payload, part, np.concatenate(remaining), origin, scale, add_accessor)
            else:
                mesh['primitives'].remove(part)
        if remaining:
            next_cuts, next_grid = road_masks(np.asarray(remaining)[:, :, :3],-SAME_GRADE,SAME_GRADE)
            for key, ids in next_grid.items():
                grid.setdefault(key, set()).update(len(cutters) + i for i in ids)
            cutters.extend(next_cuts)
    if changed:
        doc.setdefault('extras', {})['resolvedPavementLayers'] = changed
        write_glb(path, doc, compact_views(doc, payload))
    return changed, face_delta, len(mesh['primitives']) - draws
