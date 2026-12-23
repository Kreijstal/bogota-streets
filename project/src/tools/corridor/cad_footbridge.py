"""Rebuild the mapped switchbacks and pedestrian landings south of CAD station."""

from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np

from busway_layout import replace_faces
from footbridge_landings import (
    BRIDGE, CURB, DECK, ROAD, STEEL, SUPPORT, TERRAIN, WALK, YELLOW,
    add_deck, add_old_approach, add_pier, deck_strip, fences, legacy_tail,
    limit_grid, normals, profiles,
)
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import PLAN, Paint, normal2, path_data, position_at, projection, unit
from roadside_fixtures import SurfaceIndex, read_glb


TILES = ('-2_2', '-1_2')
MARKER = 'cadFootbridgeLandings'
SPAN = '86980340'
# Keep the station branch high through the crossing of the median service lane.
STATION_DESCENT = 13.
# Survey ways run from the bridge to their pedestrian exits after the indicated
# reversal. The CAD street photographs show the deck returning over each ramp.
APPROACHES = {
    '-2_2': (('west', '1413068637', False, ('553430774',), 1.20),),
    '-1_2': (('east', '1016278048', True, ('1054886459', '553430771'), 1.14),
             ('station', '553430777', False, ('1005295783',), 1.38)),
}


def approaches(path, project, offset, tile):
    source = ET.parse(path).getroot()
    spec = APPROACHES[tile]
    wanted = {SPAN, *(way for _, track, _, exits, _ in spec for way in (track, *exits))}
    ways = {w.get('id'): [n.get('ref') for n in w.findall('nd')]
            for w in source.findall('way') if w.get('id') in wanted}
    if wanted != ways.keys():
        raise ValueError(f'CAD survey in {tile} is missing bridge or landing ways')
    used = {ref for way in ways.values() for ref in way}
    nodes = {
        n.get('id'): np.asarray(project((float(n.get('lon')), float(n.get('lat'))))) - offset
        for n in source.findall('node') if n.get('id') in used
    }
    span = ways[SPAN]
    rows = []
    for side, way, reverse, exits, width in spec:
        refs = ways[way][::-1] if reverse else ways[way]
        toe = refs[-1]
        landing = []
        for connector in exits:
            joined = ways[connector]
            connected = joined if joined[0] == toe else joined[::-1]
            if connected[0] != toe:
                raise ValueError(f'CAD approach {way} does not meet {connector}')
            landing.extend(connected if not landing else connected[1:])
            toe = connected[-1]
        if refs[0] not in span:
            raise ValueError(f'CAD approach {way} does not meet the bridge span')
        at = span.index(refs[0])
        before = span[1] if side == 'east' else span[-2] if side == 'west' else span[at - 1]
        rows.append((side, np.array([nodes[ref] for ref in refs]), nodes[before],
                     np.array([nodes[ref] for ref in landing]), width))
    return np.array([nodes[ref] for ref in span]), rows


def rise_fraction(distance, total):
    """Ease the grade into, and back out of, the level landings."""
    ease = 1.8
    distance = np.clip(distance, 0., total)
    entry = np.minimum(distance, ease)
    exit = np.maximum(0., distance - (total - ease))
    return (entry**2 / (2 * ease) + np.clip(distance - ease, 0., total - 2 * ease)
            + exit - exit**2 / (2 * ease)) / (total - ease)


def deck_approach(paint, side, path, previous, exit_path, width, foot_level, walk_level, pier, is_road):
    switchback = side != 'station'
    base_distances = path_data(path)[2]
    stations, coords = profiles(path, 1.8, (2.8,) if switchback else (STATION_DESCENT, STATION_DESCENT + 1.8))
    end = base_distances[-1]
    # The mapped exit shares its first node with the ramp toe. Include a short
    # piece of that walkway so the physical deck meets the ground across its width.
    _, _, exit_distances = path_data(exit_path)
    forward_exit, _ = position_at(exit_path, exit_distances, min(1.35, exit_distances[-1]))
    coords = np.vstack((coords, forward_exit))
    heights = np.full(len(coords), 0.)
    top = foot_level(path[0])
    bottom = walk_level(forward_exit)
    if switchback:
        a, b = base_distances[1:3]
        platform = (top + bottom) / 2
        rise = np.where(stations < a, (top - platform) * rise_fraction(stations, a),
                        top - platform + (platform - bottom) * rise_fraction(stations - b, end - b))
        heights[:-1] = top - rise
        grade = max((top - platform) / (a - 1.8), (platform - bottom) / (end - b - 1.8))
    else:
        run = end - STATION_DESCENT
        heights[:-1] = top + (bottom - top) * rise_fraction(stations - STATION_DESCENT, run)
        grade = (top - bottom) / (run - 1.8)
    heights[-1] = bottom
    # Across the primary span, start exactly on its existing cross-section.
    tangent = unit(path[0] - previous)
    across = normals(coords)
    across[0] = normal2(tangent) if switchback else across[0]
    widths = np.full(len(coords), width)
    if switchback:
        widths[:-1] += (1.65 - width) * np.maximum(0., 1. - stations / 2.8)
    sections = deck_strip(coords, heights, widths, across)
    if not switchback:
        # Tie into the side of the main deck, above the central median. Cut
        # the two corners onto the same deck edge so no triangles overlap.
        direction = unit(path[1] - path[0])
        outer = normal2(tangent)
        if outer @ direction < 0:
            outer = -outer
        for point in sections[0]:
            point[PLAN] += direction * (1.65 - (point[PLAN] - path[0]) @ outer) / (direction @ outer)
        # Discard interior samples only when their full cross-sections are
        # inside the span's edge.
        first_outside_span = 1 + np.searchsorted(stations[1:], 2.9)
        sections = np.concatenate((sections[:1], sections[first_outside_span:]))
    if (bottom >= top or grade > .155 or any(is_road(p[PLAN]) for p in sections[-1])):
        raise ValueError(f'CAD {side} footbridge has no safe landing at the measured grade')
    add_deck(paint, sections)
    fences(paint, sections[:-1])
    for section in sections[4:-3:5]:
        p = section.mean(axis=0)
        pier(p[PLAN], p[1] - .15)
    return sections, float(grade)


def old_supports(grid, line, foot_level):
    distance = path_data(line)[2]
    for s in np.arange(min(distance[-1] / 2, 9.), distance[-1] - 3.5, 18.):
        point, forward = position_at(line, distance, s)
        cap = point + np.array([[-.62], [.62]]) * forward
        y = foot_level(point)
        add_old_approach(grid, cap, (y, y), 1.57, depth=6.7, rise=.16)


def clear_end_post(grid, point, elevation):
    add_old_approach(grid, point + [[0., -.47], [0., .47]],
                     (elevation, elevation), .47, depth=6.7, rise=.16)


def repair_cad_footbridge(path, osm, tile, size, project, dem, packet, add_accessor, write_glb):
    """Remove straight extensions and fit three walking paths to their surveyed exits."""
    doc, raw = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0
    offset = np.asarray([int(v) * size for v in tile.split('_')])
    span, designs = approaches(osm, project, offset, tile)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    road_types = {*ROAD, 'road.busway.pavers'}
    sets = {material: SurfaceIndex() for material in {DECK, *WALK, *TERRAIN, *road_types}}
    parts = []
    for part in mesh['primitives']:
        material = doc['materials'][part['material']]['name']
        if material not in BRIDGE and material not in sets:
            continue
        v, i = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[i]
        parts.append((material, part, faces))
        if material in sets:
            sets[material].add(faces[:, :, :3])
    for index in sets.values():
        index.finalize()

    def terrain(point):
        return dem(*(point + offset))

    def foot_level(point):
        expected = terrain(point) + 5.6
        return max((y for y in sets[DECK].heights(point) if abs(y - expected) < .20), default=expected)

    def footings(point):
        return max((y for key in TERRAIN for y in sets[key].heights(point)), default=terrain(point))

    def walk_level(point):
        h = max((y for key in WALK for y in sets[key].heights(point)), default=footings(point))
        return h + .012

    def is_road(point):
        return any(len(sets[material].heights(point)) for material in road_types)

    grid, old_piers, rail_openings = defaultdict(list), defaultdict(list), defaultdict(list)
    paint = Paint()
    report = {}
    span_distances = path_data(span)[2]
    old_supports(old_piers, span, foot_level)

    def pier(point, top):
        if (point < .65).any() or (point > size - .65).any():
            return
        border = .60 * np.column_stack((np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)))
        if any(is_road(p) for p in np.vstack((point, point + border))):
            return
        base = footings(point)
        if top - base < .30:
            return
        add_pier(paint, point, base, top, material=CURB)
        name = f'cad-footbridge-pier-{tile}-{len(piers) + 1}'
        piers.append({'id': name, 'feature': name, 'kind': 'pier',
                      'localCenter': [*map(float, (point[0], (base + top) / 2, point[1]))],
                      'halfExtents': [.20, float((top - base) / 2), .20],
                      'rotationYXZ': [0, 0, 0]})

    piers = []
    # Put the span's three bearings on the facing plazas and the traffic island.
    for s in (4., 37., 76.):
        point, _ = position_at(span, span_distances, s)
        pier(point, foot_level(point) - .18)

    removed = set()
    for refit in doc.get('extras', {}).get('surveyedBridgeSupportRefits', []):
        if projection(np.array(refit['oldXZ']), span)[3] > .7:
            continue
        point = np.array(refit['newXZ'])
        y = foot_level(point)
        add_old_approach(old_piers, point + [[0., -1.65], [0., 1.65]], (y, y), .68, depth=6.7, rise=.12)
        removed.add(refit['pier'])

    for side, line, previous, walkway, width in designs:
        _, old = profiles(line, 3.6)
        across = normals(old)
        add_old_approach(grid, old, [foot_level(p) for p in old], 1.87, across=across)
        legacy_tail(grid, line[-1], unit(line[-1] - line[-2]), foot_level(line[-1]), terrain)
        clear_end_post(old_piers, line[-1], foot_level(line[-1]))
        if side == 'station':
            legacy_tail(grid, line[0], unit(line[0] - line[1]), foot_level(line[0]), terrain)
            clear_end_post(old_piers, line[0], foot_level(line[0]))
        old_supports(old_piers, line[::-1] if side == 'east' else line, foot_level)
        sections, grade = deck_approach(paint, side, line, previous, walkway, width, foot_level, walk_level, pier, is_road)
        # Clear the span-side handrail solely where the new ramp meets it.
        if side == 'station':
            enter = unit(line[1] - line[0])
            entry = line[0] + np.array([[.9], [2.4]]) * enter
            add_old_approach(rail_openings, entry, [foot_level(p) for p in entry], width + .13)
        report[side] = {'landing': sections[-1].mean(axis=0).tolist(), 'maximumGrade': round(grade, 4)}

    # Retain the three measured span sections and the crossing's crossfall;
    # some of the polygons for the discarded old ramps overlap its edge.
    directions = np.diff(span, axis=0)
    lengths = np.linalg.norm(directions, axis=1)
    directions /= lengths[:, None]
    # The span crosses the streaming boundary. Fit its soffit to the existing
    # deck and terminate each tile's steelwork on the same boundary plane.
    cuts = np.interp([size, 0.], span[::-1, 0], span_distances[::-1])
    samples = np.linspace(*cuts, 16)
    for s0, s1 in zip(samples, samples[1:]):
        p, tangent = position_at(span, span_distances, s0)
        q, _ = position_at(span, span_distances, s1)
        rail = 1.48 * normal2(tangent)
        p_top, q_top = foot_level(p) - .035, foot_level(q) - .035
        def underside(center, side, y):
            return (center[0] + rail[0] * side, y, center[1] + rail[1] * side)
        paint.quad(STEEL, underside(p, -1, p_top - .31), underside(q, -1, q_top - .31),
                   underside(q, 1, q_top - .31), underside(p, 1, p_top - .31))
        for side in (-1, 1):
            face = (underside(p, side, p_top), underside(q, side, q_top),
                    underside(q, side, q_top - .31), underside(p, side, p_top - .31))
            paint.quad(STEEL, *face)
            paint.quad(STEEL, *reversed(face))
    by_material = {m['name']: i for i, m in enumerate(doc['materials'])}
    payload = bytearray(raw)
    delta, draws = 0, len(mesh['primitives'])
    for material, part, faces in parts:
        if material not in BRIDGE:
            continue
        use = grid
        if material in (CURB, STEEL, YELLOW, SUPPORT):
            use = defaultdict(list, {key: list(value) for key, value in grid.items()})
            if material in (CURB, SUPPORT):
                limit_grid(old_piers, use)
            if material != SUPPORT:
                limit_grid(rail_openings, use)
        removable = np.ones(len(faces), dtype=bool)
        if material == DECK:
            for a, tangent, length in zip(span, directions, lengths):
                p = faces[:, :, PLAN] - a
                along = p @ tangent
                fit = (np.abs(p @ normal2(tangent)).max(axis=1) < 1.76)
                fit &= (along.min(axis=1) >= -.07) & (along.max(axis=1) <= length + .07)
                for i in np.flatnonzero(fit):
                    if all(abs(y - terrain((x, z)) - 5.6) < .15 for x, y, z in faces[i, :, :3]):
                        removable[i] = False
        keep = replace_faces(faces, use, removable)
        if keep is None:
            continue
        delta += len(keep) - len(faces)
        if keep:
            append_geometry(doc, payload, part, np.asarray(keep).reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
    for material, faces in paint.parts.items():
        part = {'material': by_material[material], 'mode': 4}
        append_geometry(doc, payload, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        mesh['primitives'].append(part)
        delta += len(faces)
    doc.setdefault('extras', {})[MARKER] = report
    if removed:
        refits = doc['extras']['surveyedBridgeSupportRefits']
        refits[:] = [row for row in refits if row['pier'] not in removed]
    packet['physics'] = [row for row in packet['physics'] if row['id'] not in removed] + piers
    write_glb(path, doc, compact_views(doc, payload))
    return delta, len(mesh['primitives']) - draws
