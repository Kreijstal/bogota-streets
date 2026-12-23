"""Refit the existing supports at the grade-separated NQS crossings."""

from collections import defaultdict

import numpy as np
from scipy.spatial import ConvexHull

from bridge_lane_supports import (
    BODY_HALF_WIDTH, EDGE_MARGIN, HEADROOM, PLAN, TravelPaths,
    building_bounds, collect_bridge_parts, under_existing_deck,
)
from calle92_supports import cap_frame
from intersection_surfaces import compact_views
from lane_finish import append_geometry
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at


MARKER = 'interchangeBridgeSupports'
PAVEMENT = ('road.asphalt', 'road.trunk', 'road.busway')


def find_part(parts, point, center):
    nearest = min(parts, key=lambda part: np.linalg.norm(center(part) - point), default=None)
    if nearest is None or np.linalg.norm(center(nearest) - point) >= .24:
        raise ValueError(f'Original bridge part not found at {point}')
    return nearest


def placed_footing(point, radius, top, ground, surfaces, paths, boxes, neighbors, size):
    base = ground(point)
    if (base is None or top - base < 1.45 or
            not np.all((point >= EDGE_MARGIN) & (point <= size - EDGE_MARGIN))):
        raise ValueError(f'Column has no footing at {point}')
    if paths.near(point, base, top + .27, BODY_HALF_WIDTH + radius + .37, grade_tolerance=.8).size:
        raise ValueError(f'Column still overlaps a traffic path at {point}')
    if any(floor < top and ceiling > base and np.all(point + radius > low) and np.all(point - radius < high)
           for low, high, floor, ceiling in boxes):
        raise ValueError(f'Column overlaps a structure at {point}')
    if any(np.linalg.norm(point - neighbor) < radius + adjacent_radius + .12
           for neighbor, adjacent_radius in neighbors):
        raise ValueError(f'Column overlaps another support at {point}')
    offsets = np.array(((0., 0.), (1., 0.), (-1., 0.), (0., 1.), (0., -1.))) * radius
    for sample in point + offsets:
        if not len(surfaces['ground.pavement'].heights(sample)) or len(surfaces['station.glass'].heights(sample)):
            raise ValueError(f'Column footing lacks dry ground at {point}')
        if any(abs(h - base) < .35 for name in PAVEMENT for h in surfaces[name].heights(sample)):
            raise ValueError(f'Column still cuts through pavement at {point}')
        if any(base + .35 < h < top + .12 for h in surfaces['bridge.deck'].heights(sample)):
            raise ValueError(f'Column still cuts through a lower deck at {point}')
    return base - .07


def fit_cap(faces, frame, center, bearing, feet, radii, rise):
    across, along, half_width = frame
    direction = across.copy()
    if len(feet) == 2:
        direction = feet[1] - feet[0]
        direction /= np.linalg.norm(direction)
        if direction @ across < 0:
            direction *= -1
    tangent = direction[::-1] * [-1., 1.]
    if tangent @ along < 0:
        tangent *= -1

    displacement = (feet - bearing) @ direction
    if np.max(abs((feet - bearing) @ tangent)) > .10:
        raise ValueError('Column centers must line up with the fitted cap')
    left = max(half_width, max(radii - displacement))
    right = max(half_width, max(radii + displacement))
    relative = faces[:, :, PLAN] - center
    cross = relative @ across
    skews = np.where(cross < 0, left, right) / half_width
    faces[:, :, PLAN] = (bearing + (cross * skews)[:, :, None] * direction +
                        (relative @ along)[:, :, None] * tangent)
    faces[:, :, 1] += rise
    normals = faces[:, :, [3, 5]]
    faces[:, :, [3, 5]] = ((normals @ across)[:, :, None] * direction +
                          (normals @ along)[:, :, None] * tangent)
    # The source cap was open underneath. Close it and use the exact same
    # surface to seat the relocated shafts, including on the graded decks.
    points = faces[:, :, :3].reshape(-1, 3)
    outline, keys = np.unique(points[:, PLAN], axis=0, return_inverse=True)
    elevations = np.full(len(outline), np.inf)
    np.minimum.at(elevations, keys, points[:, 1])
    perimeter = ConvexHull(outline).vertices
    bottom = np.column_stack((outline[perimeter, 0], elevations[perimeter], outline[perimeter, 1]))
    indices = [[0, i, i + 1] for i in range(1, len(bottom) - 1)]
    shell = bottom[indices]
    normal = np.cross(shell[:, 1] - shell[:, 0], shell[:, 2] - shell[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    underside = np.concatenate((shell, np.repeat(normal[:, None, :], 3, axis=1), shell[:, :, PLAN]), axis=2)
    seat = SurfaceIndex()
    seat.add(shell)
    seat.finalize()
    return np.concatenate((faces, underside)), seat, direction, tangent, left, right


def apply_interchange_layouts(path, packet, size, step, layouts, add_accessor, write_glb):
    doc, binary = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0
    tile = path.name.split('.')[0]
    offset = np.asarray([int(value) * size for value in tile.split('_')])
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    bounds = (np.full(2, EDGE_MARGIN), np.full(2, size - EDGE_MARGIN))

    def ground(point):
        return ground_at({tile: packet}, size, step, *(point + offset))

    points = [point for layout in layouts for point in layout['columns']]
    parts, surfaces, caps, supports = collect_bridge_parts(doc, binary, node, ground, bounds,
                                                            surveyed=points, cap_height=1.7)
    deck = surfaces['bridge.deck']
    paths = TravelPaths(packet['lanes'])
    boxes = building_bounds(packet['physics'])
    removals, additions = defaultdict(list), defaultdict(list)
    used = set()
    colliders, repairs, placed = [], [], []

    work = []
    for layout in layouts:
        cap = find_part(caps, layout['cap'], lambda item: item.center[PLAN])
        columns = [find_part(supports, point, lambda item: item.point) for point in layout['columns']]
        if id(cap) in used or any(id(column) in used for column in columns):
            raise ValueError(f'{tile}: two layouts address the same support at {layout["cap"]}')
        used.update(map(id, (cap, *columns)))
        work.append((layout, cap, columns))
    neighbors = [(s.point, s.radius) for s in supports if id(s) not in used]

    for layout, cap, columns in work:
        frame = cap_frame(parts[cap.part][cap.faces, :, :3], depth_range=(.65, 2.45), max_width=14.)
        if frame is None:
            raise ValueError(f'{tile}: invalid cap section at {layout["cap"]}')
        center = cap.center[PLAN]
        level = min(deck.heights(center), key=lambda h: abs(h - columns[0].deck_y), default=None)
        if level is None:
            raise ValueError(f'{tile}: cap is outside the deck at {center}')

        removals[cap.part].extend(cap.faces)
        for column in columns:
            removals[column.shaft.part].extend(column.shaft.faces)

        if 'spanEnds' in layout:
            # The original box girder already runs between the bents on either
            # side of Calle 13. Leave the cross street open under that span.
            flank_caps = [find_part(caps, point, lambda item: item.center[PLAN]) for point in layout['spanEnds']]
            ends = np.array([flank.center[PLAN] for flank in flank_caps])
            if not (np.prod((ends - center) @ frame[1]) < 0 and
                    np.linalg.norm(ends[1] - ends[0]) < 46. and
                    all(under_existing_deck(deck, center, end, level) is not None for end in ends) and
                    all(any(np.linalg.norm(s.point - end) < 5.2 and abs(s.deck_y - level) < .7
                            and abs(s.shaft.high[1] - flank.low[1]) < .48 for s in supports)
                        for flank, end in zip(flank_caps, ends))):
                raise ValueError(f'{tile}: unverified adjoining spans at {center}')
            repairs.append({'oldXZ': [column.point.tolist() for column in columns], 'spanEnds': ends.tolist()})
            continue

        bearing = np.asarray(layout['bearing'])
        feet = np.asarray(layout['footings'])
        new_level = under_existing_deck(deck, center, bearing, level)
        if new_level is None:
            raise ValueError(f'{tile}: proposed beam has no deck at {bearing}')
        rise = new_level - level
        templates = columns if len(columns) == len(feet) else [columns[0]] * len(feet)
        radii = np.array([column.radius for column in templates])
        beam, underside, direction, tangent, left, right = fit_cap(
            parts[cap.part][cap.faces].copy(), frame, center, bearing, feet, radii, rise)
        seat = min(frame[2] * .65, 2.4)
        if any(not any(abs(height - new_level) < .40 for height in deck.heights(bearing + direction * x))
               for x in (-seat, 0., seat)):
            raise ValueError(f'{tile}: proposed beam leaves the underside of the deck at {bearing}')
        lowest = beam[:, :, 1].min()
        for x in np.linspace(-left, right, int((left + right) * 2) + 1):
            for dz in (-.7, 0., .7):
                point = bearing + direction * x + tangent * dz
                if any(lowest - y < HEADROOM for y in paths.near(point, -np.inf, lowest, BODY_HALF_WIDTH + .3)):
                    raise ValueError(f'{tile}: proposed beam cuts vehicle headroom at {point}')

        additions[cap.part].append(beam)
        current = []
        for foot, column, radius in zip(feet, templates, radii):
            shaft = column.shaft
            contact = underside.heights(foot)
            if not len(contact):
                raise ValueError(f'{tile}: proposed column misses the beam at {foot}')
            top = max(contact) + .04
            base = placed_footing(foot, radius, top, ground, surfaces, paths, boxes, neighbors + placed, size)
            body = parts[shaft.part][shaft.faces].copy()
            # A clipped source base can have only a few surviving points on
            # the terrain. Bring the full shaft section down to the footing.
            lower = shaft.low[1] + .42
            ratio = np.maximum(0., (body[:, :, 1] - lower) / (shaft.high[1] - lower))
            body[:, :, 1] = base + ratio * (top - base)
            body[:, :, PLAN] += foot - column.point
            additions[shaft.part].append(body)
            placed.append((foot, radius))
            ident = f'interchange-pier-{tile}-{len(colliders) + 1:02d}'
            colliders.append({
                'id': ident, 'feature': ident, 'kind': 'pier',
                'localCenter': [round(float(foot[0]), 3), round(float((base + top) / 2), 3), round(float(foot[1]), 3)],
                'halfExtents': [round(float(radius * .73), 3), round(float((top - base) / 2), 3), round(float(radius * .73), 3)],
                'rotationYXZ': [0, 0, 0],
            })
            current.append(ident)
        repairs.append({'oldXZ': [column.point.tolist() for column in columns],
                        'newXZ': feet.tolist(), 'piers': current})

    payload = bytearray(binary)
    delta = 0
    for part, faces in removals.items():
        keep = np.ones(len(parts[part]), dtype=bool)
        keep[faces] = False
        vertices = np.concatenate([parts[part][keep], *additions.get(part, ())])
        delta += len(vertices) - len(keep)
        append_geometry(doc, payload, mesh['primitives'][part], vertices.reshape(-1, 8), origin, scale, add_accessor)
    doc.setdefault('extras', {})[MARKER] = repairs
    write_glb(path, doc, compact_views(doc, payload))
    packet['physics'].extend(colliders)
    return delta
