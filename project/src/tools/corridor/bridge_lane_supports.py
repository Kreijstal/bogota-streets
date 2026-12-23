"""Fit surveyed bridge supports around the lanes that pass beneath each span."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from calle92_supports import Piece, cap_frame, pieces
from intersection_surfaces import compact_views, driven_lane_paths, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import ROAD, SurfaceIndex, read_glb
from route_grade import ground_at
from route_piers import segments


MARKER = 'bridgeSupportsClearOfLanes'
SURVEY_MARKER = 'surveyedBridgeSupportRefits'
PLAN = [0, 2]
PAVEMENT = ('road.asphalt', 'road.trunk', 'road.busway', 'road.busway.asphalt', 'road.busway.pavers')
DECKS = ('bridge.deck', 'bridge.footdeck')
EDGE_MARGIN = 1.2
BODY_HALF_WIDTH = 1.35
HEADROOM = 3.70
FOOTBRIDGE_OFFSETS = sorted(
    (np.array([x, z]) * .5 for x, z in product(range(-36, 37), repeat=2) if x*x + z*z <= 36**2),
    key=lambda delta: float(delta @ delta))


@dataclass
class Support:
    shaft: Piece
    kind: str
    deck_y: float
    ground_y: float

    @property
    def point(self):
        return self.shaft.center[PLAN]

    @property
    def radius(self):
        return float(max((self.shaft.high - self.shaft.low)[PLAN]) / 2)


class TravelPaths:
    def __init__(self, lanes, *, measured=False):
        lines = segments(driven_lane_paths(lanes, measured=measured))
        self.start = lines[:, 0]
        self.delta = lines[:, 1] - self.start
        self.plan = self.delta[:, PLAN]
        self.run = np.maximum(np.sum(self.plan**2, axis=1), .00001)

    def near(self, point, floor, ceiling, width, *, grade_tolerance=.57):
        relative = point - self.start[:, PLAN]
        select = (np.abs(relative) <= np.abs(self.plan) + width).all(axis=1)
        if not select.any():
            return np.empty(0)
        fraction = np.clip(np.sum(relative[select] * self.plan[select], axis=1) / self.run[select], 0, 1)
        at = self.start[select] + fraction[:, None] * self.delta[select]
        close = ((at[:, 1] >= floor - grade_tolerance) & (at[:, 1] <= ceiling)
                 & (np.linalg.norm(at[:, PLAN] - point, axis=1) < width))
        return at[close, 1]


def collect_bridge_parts(doc, binary, node, ground, bounds, *, surveyed=(), cap_height=1.45, clipped_base=1.43):
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    primitives = doc['meshes'][node['mesh']]['primitives']
    surfaces = {name: SurfaceIndex() for name in (*ROAD, *PAVEMENT, 'bridge.footdeck', 'station.glass', 'ground.pavement')}
    batches, shafts, caps = {}, [], []
    for i, part in enumerate(primitives):
        name = doc['materials'][part['material']]['name']
        if name not in surfaces and name not in ('road.curb', 'road.separator'):
            continue
        vertices, ids = mesh_arrays(doc, binary, part, scale, origin)
        corners = vertices[ids]
        if name in surfaces:
            xyz = corners[:, :, :3]
            if name in (*ROAD, 'bridge.footdeck'):
                normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
                xyz = xyz[normal[:, 1] > .62 * np.linalg.norm(normal, axis=1)]
            surfaces[name].add(xyz)
            continue
        component, low, high, span, inside = pieces(vertices, ids, bounds)
        if name == 'road.curb':
            target = caps
            choose = inside & (span[:, 1] > .23) & (span[:, 1] < cap_height)
            choose &= ((span[:, PLAN] > .65) & (span[:, PLAN] < 11.6)).all(axis=1)
        else:
            target = shafts
            choose = inside & (span[:, 1] > 1.45) & (span[:, 1] < 13.)
            choose &= ((span[:, PLAN] > .56) & (span[:, PLAN] < 1.65)).all(axis=1)
        for component_id in np.flatnonzero(choose):
            faces = np.flatnonzero(component == component_id)
            if 8 <= len(faces) <= 150:
                target.append(Piece(i, faces, low[component_id], high[component_id]))
        batches[i] = corners

    for index in surfaces.values():
        index.finalize()
    supports = []
    for shaft in shafts:
        p = shaft.center[PLAN]
        floor = ground(p)
        # A clipped source component can start above the terrain. Use the
        # surveyed axis to distinguish those shafts from hanging deck pieces.
        upper_base = clipped_base if any(np.linalg.norm(p - target) < .24 for target in surveyed) else .57
        if floor is None or not -.96 < shaft.low[1] - floor < upper_base:
            continue
        width = max((shaft.high - shaft.low)[PLAN])
        category = 'bridge.footdeck' if width < .94 else 'bridge.deck'
        expected = .35 if category == 'bridge.footdeck' else 1.5
        candidates = [h for h in surfaces[category].heights(p) if abs(h - shaft.high[1] - expected) < .44]
        if candidates:
            h = min(candidates, key=lambda value: abs(value - shaft.high[1] - expected))
            supports.append(Support(shaft, category, h, floor))
    return batches, surfaces, caps, supports


def deck_axis(index, point, y):
    faces = index.nearby(point, .4)
    if not len(faces):
        return None
    matches = faces[(faces[:, :, 1].min(axis=1) < y + .24) & (faces[:, :, 1].max(axis=1) > y - .24)]
    if not len(matches):
        return None
    edges = (matches - np.roll(matches, 1, axis=1))[:, :, PLAN].reshape(-1, 2)
    lengths = np.linalg.norm(edges, axis=1)
    j = lengths.argmax()
    return edges[j] / lengths[j] if lengths[j] > 1. else None


def under_existing_deck(index, old, target, deck_y):
    levels = index.heights(target)
    allowed = [h for h in levels if abs(h - deck_y) < .7]
    if not allowed:
        return None
    level = min(allowed, key=lambda y: abs(y - deck_y))
    for t in (.25, .5, .75):
        along = old + (target - old) * t
        expected = deck_y + (level - deck_y) * t
        if not any(abs(h - expected) < .52 for h in index.heights(along)):
            return None
    return float(level)


def building_bounds(physics):
    boxes = []
    for item in physics:
        if item['kind'] not in ('building', 'platform', 'station', 'pier'):
            continue
        x, y, z = item['localCenter']
        hx, hy, hz = item['halfExtents']
        yaw = item.get('rotationYXZ', (0., 0., 0.))[1]
        extents = np.array([hx, hz]) * abs(np.cos(yaw)) + np.array([hz, hx]) * abs(np.sin(yaw))
        boxes.append((np.array([x, z]) - extents, np.array([x, z]) + extents, y - hy, y + hy))
    return boxes


def clear_bridge_supports(path, packet, size, step, add_accessor, write_glb, *, core, surveyed=None, final_pass=False):
    tile = path.name.split('.')[0]
    doc, binary = read_glb(path)
    marker = MARKER if surveyed is None else SURVEY_MARKER
    if final_pass:
        marker = 'additionalBridgeSupportRefits'
    if marker in doc.get('extras', {}):
        return 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    materials = {doc['materials'][part['material']]['name'] for part in mesh['primitives']}
    if not materials.intersection(DECKS):
        return 0, 0
    tile_origin = np.array([int(value) * size for value in tile.split('_')])

    def ground(p):
        return ground_at({tile: packet}, size, step, *(p + tile_origin))

    bounds = (np.full(2, EDGE_MARGIN), np.full(2, size - EDGE_MARGIN))
    parts, surfaces, caps, supports = collect_bridge_parts(doc, binary, node, ground, bounds,
                                                            surveyed=surveyed or ())
    paths = TravelPaths(packet['lanes'])
    boxes = building_bounds(packet['physics'])
    positions = [item.point.copy() for item in supports]
    existing_centers = [np.asarray(c['localCenter'])[PLAN] for c in packet['physics'] if c['kind'] == 'pier']
    protected = {i for i, p in enumerate(positions)
                 if any(np.linalg.norm(center - p) < .25 for center in existing_centers)}
    cap_frames = [(cap, cap_frame(parts[cap.part][cap.faces, :, :3], depth_range=(.65, 2.45),
                                  max_width=14. if surveyed is not None else 11.))
                  for cap in caps]
    moved = set()
    moved_caps = set()
    changed = set()
    previous = sum(item['id'].startswith(f'survey-pier-{tile}-') for item in packet['physics']) if final_pass else 0
    repairs = []
    added = {}

    def visible(p):
        x, z = p + tile_origin
        return not (core[0] <= x <= core[1] and core[2] <= z <= core[3])

    def footing(p, top, radius, exclude, *, paved_margin=0.):
        if not np.all((p >= bounds[0]) & (p <= bounds[1])) or not visible(p):
            return None
        base = ground(p)
        if base is None or top - base < 1.45:
            return None
        if any(floor < top and ceiling > base and np.all(p + radius > low) and np.all(p - radius < high)
               for low, high, floor, ceiling in boxes):
            return None
        if any(np.linalg.norm(p - q) < 1.8 for i, q in enumerate(positions) if i not in exclude):
            return None
        if paths.near(p, base, top + .27, BODY_HALF_WIDTH + radius + .37).size:
            return None
        # A multilane way is often exported as one traffic path. Verify the
        # footprint against the rendered asphalt as well as that axis.
        clearance = radius + (max(.20, paved_margin) if final_pass else paved_margin)
        tolerance = .60 if final_pass else .35
        for dx, dz in ((0, 0), (clearance, 0), (-clearance, 0), (0, clearance), (0, -clearance)):
            sample = p + [dx, dz]
            if not len(surfaces['ground.pavement'].heights(sample)):
                return None
            if len(surfaces['station.glass'].heights(sample)):
                return None
            if any(abs(h - base) < tolerance for key in PAVEMENT
                   for h in surfaces[key].heights(sample)):
                return None
        return base - .07

    for i, support in enumerate(supports):
        p, shaft = positions[i], support.shaft
        if i in moved or i in protected or not visible(p):
            continue
        if surveyed is not None and not any(np.linalg.norm(p - target) < .24 for target in surveyed):
            continue
        margin = .12 if surveyed is not None else 0.
        lane_overlap = paths.near(p, support.ground_y, shaft.high[1] + .2,
                                  BODY_HALF_WIDTH + support.radius + margin,
                                  grade_tolerance=.8 if surveyed is not None else .57).size
        # A surveyed lower lane can be visible under a viaduct whose exported
        # traffic path is on the upper deck. Check the road surface at the base.
        covers_pavement = surveyed is not None and any(
            abs(y - support.ground_y) < .38
            for name in PAVEMENT
            for y in surfaces[name].heights(p))
        if not lane_overlap and not covers_pavement:
            continue
        deck = surfaces[support.kind]
        footbridge = support.kind == 'bridge.footdeck'
        cap_gap = .49 if surveyed is not None and footbridge else .31
        paved_margin = .5 if surveyed is not None and footbridge else 0.
        cap, axis = None, None
        for beam, frame in cap_frames:
            if frame is None or abs(beam.low[1] - shaft.high[1]) > cap_gap:
                continue
            across, along, half_width = frame
            delta = p - beam.center[PLAN]
            if surveyed is not None and footbridge and np.linalg.norm(delta) > .3:
                continue
            if abs(delta @ along) < .42 and abs(delta @ across) <= half_width + .25:
                cap, axis = beam, frame
                break

        if cap:
            if id(cap) in moved_caps:
                continue
            across, along, half_width = axis
            center = cap.center[PLAN]
            companion = [
                j for j, other in enumerate(supports) if j not in moved and other.kind == support.kind
                and abs(other.shaft.high[1] - cap.low[1]) < cap_gap
                and abs((positions[j] - center) @ along) < .42
                and abs((positions[j] - center) @ across) <= half_width + .25]
            if i not in companion or not 1 <= len(companion) <= 2 or protected.intersection(companion):
                continue
            span = max(half_width - .72, .12)
            offsets = np.linspace(-span, span, max(3, int(span * 6)))
        elif support.kind == 'bridge.footdeck':
            center, across, companion, offsets = p, np.zeros(2), [i], [0.]
            along = deck_axis(deck, p, support.deck_y)
            if along is None and surveyed is None:
                continue
        else:
            continue

        deck_level = min(deck.heights(center), key=lambda h: abs(h - support.deck_y), default=None)
        if deck_level is None or abs(deck_level - support.deck_y) > .6:
            continue
        if cap:
            beam_probes = np.linspace(-half_width, half_width, 7)
            seats = beam_probes
            if surveyed is not None:
                # The cap can already extend beyond the deck edge. Preserve
                # the part actually bearing against the original deck.
                seats = [x for x in beam_probes
                         if any(abs(h - deck_level) < .65 for h in deck.heights(center + across * x))]
                if len(seats) < 3:
                    continue
        options = ([0.] + [side * distance for distance in np.arange(.5, 18.5, .5) for side in (-1, 1)]
                   if along is not None else [])
        best = None
        for distance in options:
            if best is not None and distance**2 > best[0]:
                break
            shift = along * distance
            target = center + shift
            level = under_existing_deck(deck, center, target, deck_level)
            if level is None:
                continue
            rise = level - deck_level
            if cap:
                if any(not any(abs(y - level) < .65 for y in deck.heights(target + across * x)) for x in seats):
                    continue
                points = [target + across * x for x in beam_probes]
                if any(any(cap.low[1] + rise - y < HEADROOM
                              for y in paths.near(q, float('-inf'), cap.low[1] + rise, BODY_HALF_WIDTH + .3))
                       for q in points):
                    continue
            else:
                # Without a separate cap, the shaft must meet the actual deck.
                rise += support.deck_y - shaft.high[1]
            candidates = []
            for j in companion:
                other = supports[j]
                top = other.shaft.high[1] + rise
                candidates.append([(q, base) for offset in offsets if (base := footing(
                    q := target + across * offset, top, other.radius, companion, paved_margin=paved_margin)) is not None])
            for choices in product(*candidates):
                if len(choices) == 2 and np.linalg.norm(choices[0][0] - choices[1][0]) < 1.65:
                    continue
                cost = distance ** 2 + sum(np.linalg.norm(q - positions[j])**2 for j, (q, _) in zip(companion, choices))
                if best is None or cost < best[0]:
                    best = (cost, shift, rise, choices, 1., companion)
        if best is None and surveyed is not None and support.kind == 'bridge.footdeck' and len(companion) == 1:
            # A straight offset can leave a bent footbridge before reaching
            # its verge. Search the connected deck footprint at the same grade.
            for shift in FOOTBRIDGE_OFFSETS:
                target = center + shift
                level = under_existing_deck(deck, center, target, deck_level)
                if level is None:
                    continue
                rise = level - deck_level
                base = footing(target, shaft.high[1] + rise, support.radius, companion, paved_margin=paved_margin)
                if base is None:
                    continue
                if cap and not all(any(abs(y - level) < .65 for y in deck.heights(target + across * x))
                                   for x in seats):
                    continue
                best = (float(shift @ shift), shift, rise, [(target, base)], 1., companion)
                break
        # A two-column bent can span the road below when both shoulders are
        # clear. Keep the beam at its existing depth, and seat it under the
        # same deck with a column on each side of the deck's centerline.
        if best is None and support.kind == 'bridge.deck' and cap and (len(companion) == 2 or surveyed is not None):
            for distance in options:
                shift = along * distance
                target = center + shift
                level = under_existing_deck(deck, center, target, deck_level)
                if level is None:
                    continue
                rise = level - deck_level
                beam_bottom = cap.low[1] + rise
                sides = (-1., 1.)
                order = sorted(companion, key=lambda j: (positions[j] - center) @ across)
                if len(order) == 1:
                    order *= 2
                legs = []
                for j, side in zip(order, sides):
                    other = supports[j]
                    top = other.shaft.high[1] + rise
                    for extension in np.arange(0., 6.5 if surveyed is not None else 4.5, .5):
                        arm = span + extension
                        q = target + across * (side * arm)
                        base = footing(q, top, other.radius, companion)
                        if base is not None:
                            legs.append((j, (q, base), arm + other.radius))
                            break
                if len(legs) != 2:
                    continue
                beam_width = max(half_width, *(arm for _, _, arm in legs))
                checks = np.linspace(-beam_width, beam_width, int(beam_width * 4) + 1)
                if any(np.any(beam_bottom - paths.near(target + across * x, float('-inf'),
                                                       beam_bottom, BODY_HALF_WIDTH + .3) < HEADROOM)
                       for x in checks):
                    continue
                bearing = seats if surveyed is not None else (-half_width, 0., half_width)
                if not all(any(abs(y - level) < .65 for y in deck.heights(target + across * x)) for x in bearing):
                    continue
                choices = [q for _, q, _ in legs]
                cost = distance**2 + (beam_width - half_width)**2
                if best is None or cost < best[0]:
                    best = (cost, shift, rise, choices, beam_width / half_width, order)
        if best is None:
            continue
        _, shift, rise, choices, stretch, legs = best
        if cap:
            faces = parts[cap.part][cap.faces]
            lateral = (faces[:, :, PLAN] - center) @ across
            faces[:, :, PLAN] += shift + lateral[:, :, None] * across * (stretch - 1.)
            faces[:, :, 1] += rise
            parts[cap.part][cap.faces] = faces
            changed.add(cap.part)
            moved_caps.add(id(cap))
        originals = {j: parts[supports[j].shaft.part][supports[j].shaft.faces].copy() for j in companion}
        for j, (target, base) in zip(legs, choices):
            other = supports[j]
            shaft = other.shaft
            top = shaft.high[1] + rise
            faces = originals[j].copy()
            bottom = shaft.low[1]
            if surveyed is not None and other.kind == 'bridge.footdeck':
                # The roadway pass can clip the foot of a shaft embedded in
                # asphalt. Seat the surviving shaft at the new footing.
                bottom += .48
            ratio = np.maximum(0., (faces[:, :, 1] - bottom) / (shaft.high[1] - bottom))
            faces[:, :, PLAN] += target - other.point
            faces[:, :, 1] = base + ratio * (top - base)
            if j in moved:
                added.setdefault(shaft.part, []).append(faces)
                positions.append(target)
            else:
                parts[shaft.part][shaft.faces] = faces
                positions[j] = target
            changed.add(shaft.part)
            moved.add(j)
            radius = round(other.radius * .73, 3)
            prefix = 'clear-pier' if surveyed is None else 'survey-pier'
            ident = f'{prefix}-{tile}-{previous + len(repairs) + 1:02d}'
            packet['physics'].append({
                'id': ident, 'feature': ident, 'kind': 'pier',
                'localCenter': [round(float(target[0]), 3), round(float((base + top) / 2), 3),
                                round(float(target[1]), 3)],
                'halfExtents': [radius, round(float((top - base) / 2), 3), radius],
                'rotationYXZ': [0, 0, 0],
            })
            repairs.append({'oldXZ': other.point.round(3).tolist(), 'newXZ': target.round(3).tolist(),
                            'pier': ident})
    extra_faces = 0
    if changed:
        payload = bytearray(binary)
        for i in sorted(changed):
            faces = np.concatenate([parts[i], *added.get(i, ())])
            extra_faces += len(faces) - len(parts[i])
            append_geometry(doc, payload, mesh['primitives'][i], faces.reshape(-1, 8), origin, scale, add_accessor)
        doc.setdefault('extras', {})[marker] = repairs
        write_glb(path, doc, compact_views(doc, payload))
    return len(repairs), extra_faces
