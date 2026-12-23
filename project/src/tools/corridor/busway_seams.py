"""Close the narrow seam between the paired General Santander pavements."""

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, compact_views, intersection, mesh_arrays, remove_covered, road_masks
from lane_finish import append_geometry
from roadside_fixtures import read_glb, SurfaceIndex


TILE = '-9_7'
WEST, EAST = -5763., -5703.
MAX_SEAM = .25
LOW_OVERLAYS = {'road.separator', 'road.curb', 'ground.sidewalk'}


def road_slice(faces, x):
    spans = []
    crossing = faces[(faces[:, :, 0].min(axis=1) < x) & (faces[:, :, 0].max(axis=1) >= x)]
    for face in crossing:
        points = []
        for a, b in zip(face, np.roll(face, -1, axis=0)):
            if (a[0] < x) != (b[0] < x):
                points.append(a + (b - a) * ((x - a[0]) / (b[0] - a[0])))
        left, right = sorted(points, key=lambda point: point[2])
        spans.append((left, right))
    covered = []
    for left, right in sorted(spans, key=lambda span: span[0][2]):
        if covered and left[2] <= covered[-1][1][2] + .0005:
            if right[2] > covered[-1][1][2]:
                covered[-1] = (covered[-1][0], right)
        else:
            covered.append((left, right))
    return covered


def seam_edges(faces, local_x, offset):
    target_z = 4763.38 + .141 * (local_x + offset[0] + 5740.) - offset[2]
    spans = road_slice(faces, local_x)
    for (a, left), (right, b) in zip(spans, spans[1:]):
        width = right[2] - left[2]
        middle = (left[2] + right[2]) / 2
        if (width <= MAX_SEAM and abs(middle - target_z) < .65 and abs(left[1] - right[1]) < .09
                and min(left[2] - a[2], b[2] - right[2]) > .8):
            return np.array([left, right])
    return None


def seam_tip(faces, outside, inside, offset):
    edge = seam_edges(faces, inside, offset)
    for _ in range(10):
        middle = (inside + outside) / 2
        found = seam_edges(faces, middle, offset)
        if found is None:
            outside = middle
        else:
            inside, edge = middle, found
    return edge


def smooth_bank_edges(edges, surface):
    banks = edges.copy()
    for i, shift in enumerate((-.38, .38)):
        bank = banks[i]
        z = bank[2] + shift
        heights = surface.heights((bank[0], z))
        nearby = min(heights, key=lambda y: abs(y - bank[1]), default=None)
        if nearby is not None and abs(nearby - bank[1]) < .12:
            bank[1], bank[2] = nearby, z
    return banks


def trim_join(primitives, busway, fill, doc, data, payload, origin, scale, add_accessor):
    pavement = road_masks(fill[:, :, :3], -.18, .18)
    overlays = road_masks(fill[:, :, :3], -.16, .40)
    geos = PlanarGeometry()
    delta = 0
    for part in primitives[:]:
        is_pavement = part['material'] == busway
        if not is_pavement and doc['materials'][part['material']]['name'] not in LOW_OVERLAYS:
            continue
        cutters, grid = pavement if is_pavement else overlays
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        previous = vertices[ids]
        remaining = []
        changed = False
        for face in previous:
            xyz = face[:, :3]
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            candidates = {i for key in bins(lo[[0, 2]], hi[[0, 2]]) for i in grid.get(key, ())}
            covered = []
            for i in sorted(candidates):
                lower, upper, bottom, top, planes = cutters[i]
                if (upper < lo[[0, 2]]).any() or (lower > hi[[0, 2]]).any() or top + .40 < lo[1] or bottom - .18 > hi[1]:
                    continue
                section = intersection(face, planes)
                if area(section) > .00008:
                    covered.append(section)
            pieces = remove_covered(geos, face, covered, min_cut=.00012) if covered else None
            changed |= pieces is not None
            remaining.extend([face] if pieces is None else pieces)
        if changed:
            if remaining:
                append_geometry(doc, payload, part, np.concatenate(remaining), origin, scale, add_accessor)
            else:
                primitives.remove(part)
            delta += len(remaining) - len(previous)
    return delta


def close_santander_seam(path, size, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('santanderPavementSeam'):
        return 0, 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    offset = np.array([-9 * size, 0, 7 * size])
    primitives = doc['meshes'][node['mesh']]['primitives']
    busway = next(i for i, material in enumerate(doc['materials']) if material['name'] == 'road.busway')
    source = []
    for part in primitives:
        if part['material'] == busway:
            vertices, indices = mesh_arrays(doc, data, part, scale, origin)
            source.extend(vertices[indices, :3])
    faces = np.asarray(source)
    low, high = faces.min(axis=1) + offset, faces.max(axis=1) + offset
    n = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    faces = faces[(n[:, 1] > .7 * np.linalg.norm(n, axis=1)) & (low[:, 0] < EAST) & (high[:, 0] > WEST)
                  & (low[:, 2] < 4769.) & (high[:, 2] > 4758.)]
    surface = SurfaceIndex()
    surface.add(faces)
    surface.finalize()
    samples = np.r_[np.arange(WEST, EAST + .1, .25) - offset[0], faces[:, :, 0].ravel()]
    samples = np.unique(samples[(samples + offset[0] >= WEST) & (samples + offset[0] <= EAST)])
    edges = [seam_edges(faces, x, offset) for x in samples]
    fill = []
    for i, (start, end) in enumerate(zip(edges, edges[1:])):
        if start is None and end is None:
            continue
        if start is None:
            start = seam_tip(faces, samples[i], samples[i + 1], offset)
        if end is None:
            end = seam_tip(faces, samples[i + 1], samples[i], offset)
        start, end = smooth_bank_edges(start, surface), smooth_bank_edges(end, surface)
        quad = np.array([start[0], start[1], end[1], end[0]])
        for face in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
            normal = np.cross(face[1] - face[0], face[2] - face[0])
            if normal[1] <= .000005:
                continue
            uv = face[:, [0, 2]] + offset[[0, 2]]
            fill.append(np.column_stack((face, np.tile(normal / np.linalg.norm(normal), (3, 1)), uv)))
    if not fill:
        return 0, 0
    fill = np.asarray(fill)
    payload = bytearray(data)
    draws = len(primitives)
    delta = trim_join(primitives, busway, fill, doc, data, payload, origin, scale, add_accessor)
    part = {'material': busway, 'mode': 4}
    append_geometry(doc, payload, part, np.concatenate(fill), origin, scale, add_accessor)
    primitives.append(part)
    doc.setdefault('extras', {})['santanderPavementSeam'] = len(fill)
    write_glb(path, doc, compact_views(doc, payload))
    return len(fill) + delta, len(primitives) - draws
