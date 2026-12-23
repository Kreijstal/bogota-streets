"""Refit the existing Calle 92 bridge supports to the packed road and deck surfaces."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb, SurfaceIndex
from route_grade import ground_at
from route_piers import segments


TILE = '3_-8'
# Local extent of the Calle 92 interchange in osm/candelaria_3_-8.osm.
# Includes the NQS and Autopista decks (ways 661062293 and 862765603)
# and the lower Calle 92 links, including tunnel way 369685474.
MINIMUM = np.array([325., 385.])
MAXIMUM = np.array([465., 563.])
PLAN = [0, 2]


@dataclass
class Piece:
    part: int
    faces: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @property
    def center(self):
        return (self.low + self.high) * .5


def pieces(vertices, index, bounds=(MINIMUM, MAXIMUM)):
    xyz = vertices[:, :3]
    keys, inverse = np.unique(np.rint(xyz * 100).astype(np.int32), axis=0, return_inverse=True)
    faces = inverse[index]
    row, col = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(row), dtype=bool), (row, col)), shape=(len(keys), len(keys)))
    _, labels = connected_components(graph, directed=False)
    component = labels[faces[:, 0]]
    low = np.full((labels.max() + 1, 3), np.inf)
    high = np.full_like(low, -np.inf)
    corners = xyz[index]
    np.minimum.at(low, component, corners.min(axis=1))
    np.maximum.at(high, component, corners.max(axis=1))
    span = high - low
    centers = (high + np.where(np.isfinite(low), low, 0.)) * .5
    inside = ((centers[:, PLAN] >= bounds[0]) & (centers[:, PLAN] <= bounds[1])).all(axis=1)
    return component, low, high, span, inside


def cap_frame(faces, *, depth_range=(1.2, 2.4), max_width=11.):
    # The longest straight horizontal edge runs across the existing hammerhead.
    edges = np.roll(faces, -1, axis=1) - faces
    delta = edges.reshape(-1, 3)[:, PLAN]
    horizontal = np.abs(edges.reshape(-1, 3)[:, 1]) < .4
    if not horizontal.any():
        return None
    along = delta[horizontal]
    transverse = along[np.argmax(np.linalg.norm(along, axis=1))]
    footprint = faces.reshape(-1, 3)[:, PLAN]
    # The longest edge can be the diagonal of the top. Recover the actual
    # rectangle axes from the non-diagonal edges of its vertical faces.
    vertical = np.abs(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])[:, 1]) < .05
    if vertical.any():
        edges = edges[vertical].reshape(-1, 3)
        along = edges[np.abs(edges[:, 1]) < .4][:, PLAN]
        if len(along):
            transverse = along[np.argmax(np.linalg.norm(along, axis=1))]
    length = np.linalg.norm(transverse)
    if length < 2:
        return None
    transverse /= length
    tangent = transverse[::-1] * [-1, 1]
    across = footprint @ transverse
    along = footprint @ tangent
    if not (2 <= np.ptp(across) <= max_width and depth_range[0] <= np.ptp(along) <= depth_range[1]):
        return None
    return transverse, tangent, np.ptp(across) / 2


def fit_supports(path, packet, size, step, add_accessor, write_glb, *,
                 driven=(), bounds=(MINIMUM, MAXIMUM), headroom=3.65):
    tile = path.name.split('.')[0]
    marker = 'calle92SupportRefit' if tile == TILE else 'bridgeSupportRefit'
    doc, data = read_glb(path)
    if doc.get('extras', {}).get(marker):
        return 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    caps, shafts = [], []
    surfaces = {name: SurfaceIndex() for name in ('bridge.deck', 'station.glass', 'ground.pavement')}
    materials = [material['name'] for material in doc['materials']]
    parts = {}
    for i, part in enumerate(mesh['primitives']):
        name = materials[part['material']]
        if name not in surfaces and name not in ('road.curb', 'road.separator'):
            continue
        vertices, index = mesh_arrays(doc, data, part, scale, origin)
        if name in surfaces:
            surfaces[name].add(vertices[index, :3])
            continue
        component, low, high, span, inside = pieces(vertices, index, bounds)
        width = span[:, PLAN]
        if name == 'road.curb':
            hits = inside & (span[:, 1] > .76) & (span[:, 1] < 1.55)
            hits &= (width > 1.3).all(axis=1) & (width < 11.5).all(axis=1)
            target = caps
        else:
            hits = inside & (span[:, 1] > 1.4) & (span[:, 1] < 11)
            hits &= (width > 1.25).all(axis=1) & (width < 1.52).all(axis=1)
            target = shafts
        for k in np.flatnonzero(hits):
            faces = np.flatnonzero(component == k)
            if 8 <= len(faces) <= 110:
                target.append(Piece(i, faces, low[k], high[k]))
        parts[i] = vertices[index]
    for surface in surfaces.values():
        surface.finalize()

    if not caps or not shafts:
        return 0
    lanes = segments(packet['lanes'] + list(driven))
    start = lanes[:, 0]
    direction = lanes[:, 1] - start
    plan = direction[:, PLAN]
    run = np.sum(plan * plan, axis=1)

    def distances(point, floor, ceiling):
        t = np.clip(np.sum((point - start[:, PLAN]) * plan, axis=1) / np.maximum(run, 1e-8), 0, 1)
        near = start + t[:, None] * direction
        levels = (near[:, 1] >= floor - .65) & (near[:, 1] <= ceiling + .23)
        return np.linalg.norm(near[levels][:, PLAN] - point, axis=1), near[levels, 1]

    ox, oz = (int(value) * size for value in tile.split('_'))

    def ground(point):
        return ground_at({tile: packet}, size, step, ox + point[0], oz + point[1])

    taken = set()
    changed = set()
    colliders = []
    positions = np.array([shaft.center[PLAN] for shaft in shafts])
    count = 0
    for cap in caps:
        cap_faces = parts[cap.part][cap.faces, :, :3]
        frame = cap_frame(cap_faces)
        if frame is None:
            continue
        across, along, half_width = frame
        point = cap.center[PLAN]
        deck = surfaces['bridge.deck'].heights(point)
        if not len(deck):
            continue
        girder_gap = deck - cap.high[1]
        plausible = deck[(girder_gap > .35) & (girder_gap < 1.35)]
        if not len(plausible):
            continue
        deck_y = min(plausible)
        difference = positions - point
        lateral = difference @ across
        longitudinal = difference @ along
        matches = [i for i in np.flatnonzero((abs(lateral) <= half_width + .25) & (abs(longitudinal) <= .36))
                   if i not in taken and abs(shafts[i].high[1] - cap.low[1]) < .31]
        if not matches:
            continue
        # A clipped shaft can have a higher bottom than its real footing.
        # Compare the occupied volume from the DEM up to the cap.
        blocked = []
        for i in matches:
            d, _ = distances(positions[i], ground(positions[i]), shafts[i].high[1])
            if d.min(initial=np.inf) < 2.28:
                blocked.append(i)
        if not blocked:
            continue

        best = None
        for displacement in (0., -2., 2., -4., 4., -6., 6., -8., 8., -10., 10.):
            moved_cap = point + along * displacement
            heights = surfaces['bridge.deck'].heights(moved_cap)
            heights = heights[abs(heights - deck_y) < .5]
            if not len(heights):
                continue
            delta = heights[np.argmin(abs(heights - deck_y))] - deck_y
            # Keep the cap underneath the same span and out of the lower
            # road's vehicle envelope. The section between these probes is
            # the full width of this existing cap beam.
            for probe in np.linspace(-half_width + .3, half_width - .3, 5):
                p = moved_cap + across * probe
                if not any(abs(h - deck_y - delta) < .45 for h in surfaces['bridge.deck'].heights(p)):
                    break
                d, y = distances(p, ground(p), cap.low[1] + delta)
                if np.any((d < 2.08) & (cap.low[1] + delta - y < headroom)):
                    break
            else:
                available = []
                side = max(0., half_width - .77)
                if side < .2:
                    continue
                for offset in np.linspace(-side, side, int(np.ceil(side * 8)) + 1):
                    p = moved_cap + across * offset
                    if len(surfaces['station.glass'].heights(p)):
                        continue
                    floor = ground(p) - .07
                    if len(surfaces['ground.pavement'].heights(p)) == 0:
                        continue
                    d, _ = distances(p, floor, cap.low[1] + delta)
                    if d.min(initial=np.inf) < 2.46:
                        continue
                    clear = [i for i in range(len(shafts)) if i not in matches]
                    if np.any(np.linalg.norm(positions[clear] - p, axis=1) < 1.58):
                        continue
                    available.append((offset, p, floor))
                if not available:
                    continue
                if len(matches) == 1:
                    options = [(candidate,) for candidate in available]
                else:
                    options = [(a, b) for a in available for b in available
                               if b[0] - a[0] >= 1.65 and a[0] <= .35 and b[0] >= -.35]
                    # If the existing footing is a twin, retain both shafts.
                    if len(matches) != 2 or not options:
                        continue
                ordered = sorted(matches, key=lambda i: lateral[i])
                chosen = min(options, key=lambda row: sum((v[0] - lateral[i]) ** 2 for i, v in zip(ordered, row)))
                cost = displacement ** 2 + sum((v[0] - lateral[i]) ** 2 for i, v in zip(ordered, chosen))
                if best is None or cost < best[0]:
                    best = cost, moved_cap, delta, ordered, chosen

        if best is None:
            continue
        _, moved_cap, delta, ordered, chosen = best
        shift = moved_cap - point
        changed.add(cap.part)
        vertices = parts[cap.part][cap.faces]
        vertices[:, :, PLAN] += shift
        vertices[:, :, 1] += delta + .045
        parts[cap.part][cap.faces] = vertices

        for i, (_, p, floor) in zip(ordered, chosen):
            shaft = shafts[i]
            top = cap.low[1] + delta + .135
            vertices = parts[shaft.part][shaft.faces]
            fraction = (vertices[:, :, 1] - shaft.low[1]) / (shaft.high[1] - shaft.low[1])
            vertices[:, :, PLAN] += p - positions[i]
            vertices[:, :, 1] = floor + fraction * (top - floor)
            parts[shaft.part][shaft.faces] = vertices
            positions[i] = p
            changed.add(shaft.part)
            taken.add(i)
            prefix = 'calle92' if tile == TILE else tile
            name = f'{prefix}-pier-{count + 1:02d}-{len(colliders) + 1:02d}'
            colliders.append({
                'id': name, 'feature': name, 'kind': 'pier',
                'localCenter': [round(p[0], 3), round((floor + top) / 2, 3), round(p[1], 3)],
                'halfExtents': [.52, round((top - floor) / 2, 3), .52],
                'rotationYXZ': [0, 0, 0],
            })
        count += 1
    if not count:
        return 0
    payload = bytearray(data)
    for i in sorted(changed):
        append_geometry(doc, payload, mesh['primitives'][i], parts[i].reshape(-1, 8), origin, scale, add_accessor)
    doc.setdefault('extras', {})[marker] = count
    write_glb(path, doc, compact_views(doc, payload))
    packet['physics'].extend(colliders)
    return count
