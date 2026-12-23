"""Fit La Castellana's pedestrian approaches to its mapped sidewalk connections."""

from collections import defaultdict
import math
import xml.etree.ElementTree as ET

import numpy as np

from busway_layout import replace_faces
from intersection_surfaces import bins, compact_views, mesh_arrays, road_masks
from lane_finish import append_geometry
from regulatory_signage import PLAN, Paint, normal2, path_data, position_at, unit
from roadside_fixtures import SurfaceIndex, read_glb


TILE = '2_-7'
MARKER = 'laCastellanaFootbridgeLandings'
DECK = 'bridge.footdeck'
STEEL = 'station.steel'
YELLOW = 'station.yellow'
CURB = 'road.curb'
SUPPORT = 'road.separator'
BRIDGE = {DECK, STEEL, YELLOW, CURB, SUPPORT}
WALK = {'ground.sidewalk', 'ground.brickPavers', 'road.cycleway'}
TERRAIN = {'ground.pavement', 'ground.grass'}
ROAD = {'road.asphalt', 'road.trunk', 'road.busway', 'road.busway.asphalt'}


def castellana_paths(osm, project, offset):
    """Use the switchback, metal connector, and staircase in the OSM survey."""
    root = ET.parse(osm).getroot()
    ids = ('472166697', '526983545', '472166698')
    ways = {key: root.find(f"./way[@id='{key}']") for key in ids}
    if any(way is None for way in ways.values()):
        raise ValueError('La Castellana footbridge approaches are missing from the survey')
    refs = {key: [n.get('ref') for n in ways[key].findall('nd')] for key in ids}
    span, connector, stairs = [refs[key] for key in ids]
    if connector[0] != span[-1] or stairs[0] not in span:
        raise ValueError('La Castellana footbridge approach nodes have changed')
    nodes = {
        n.get('id'): np.asarray(project((float(n.get('lon')), float(n.get('lat'))))) - offset
        for n in root.findall('node') if n.get('id') in set(span + connector + stairs)
    }
    hinge = span.index('4663984348')
    return (
        np.array([nodes[n] for n in span[:hinge + 1]]),
        np.array([nodes[n] for n in span[hinge:] + connector[1:]]),
        np.array([nodes[n] for n in stairs]),
    )


def xyz(point, y):
    return np.array([point[0], y, point[1]])


def normals(points):
    _, lengths, _ = path_data(points)
    tangents = np.diff(points, axis=0) / lengths[:, None]
    left = np.array([normal2(t) for t in tangents])
    before = np.vstack((left[0], left))
    after = np.vstack((left, left[-1]))
    miter = before + after
    miter /= np.linalg.norm(miter, axis=1)[:, None]
    return miter / np.maximum(.55, (before * miter).sum(axis=1))[:, None]


def profiles(points, spacing, extra=()):
    distances = path_data(points)[2]
    stations = np.unique(np.r_[distances, np.arange(spacing, distances[-1], spacing), extra])
    coords = np.array([position_at(points, distances, s)[0] for s in stations])
    return stations, coords


def indexed_masks(triangles, depth, height):
    cutters, grid = road_masks(triangles, -depth, height)
    return {cell: [cutters[i][4] for i in sorted(ids)] for cell, ids in grid.items()}


def deck_strip(points, levels, widths, across=None):
    if across is None:
        across = normals(points)
    edges = points[:, None] + across[:, None] * np.array([1., -1.])[None, :, None] * widths[:, None, None]
    return np.array([xyz(p, y) for row, y in zip(edges, levels) for p in row]).reshape(-1, 2, 3)


def triangles(pairs):
    return [np.array(row) for a, b in zip(pairs, pairs[1:])
            for row in ((a[0], b[0], b[1]), (a[0], b[1], a[1]))]


def limit_grid(grid, target):
    for cell, masks in grid.items():
        target[cell].extend(masks)


def add_old_approach(grid, points, height, width, depth=.79, rise=1.30, across=None):
    pairs = deck_strip(points, np.array(height), np.full(len(points), width), across)
    limit_grid(indexed_masks(triangles(pairs), depth, rise), grid)


def legacy_tail(grid, endpoint, direction, top, grade):
    # The source builder added an extra 14 m ramp beyond every disconnected end.
    path = np.array([endpoint + direction * s for s in (0., 3.5, 7., 10.5, 14.15)])
    height = np.array([grade(p) for p in path])
    levels = height + np.linspace(top - height[0], .34, len(path))
    add_old_approach(grid, path, levels, 1.82, depth=.45, rise=1.41)


def fences(paint, sections, cap=False):
    for j in (0, 1):
        for a, b in zip(sections, sections[1:]):
            p, q = a[j], b[j]
            for name, lo, hi in ((STEEL, -.18, .10), (YELLOW, .94, 1.04)):
                lo, hi = np.array([0., lo, 0.]), np.array([0., hi, 0.])
                panel = (p + lo, q + lo, q + hi, p + hi)
                paint.quad(name, *panel)
                paint.quad(name, *reversed(panel))
            for p0, p1 in ((p, q), (q, p)):
                lo = p0 + (0., .20, 0.)
                hi = p1 + (0., .82, 0.)
                rise = np.array([0., .045, 0.])
                panel = (lo, hi, hi + rise, lo + rise)
                paint.quad(STEEL, *panel)
                paint.quad(STEEL, *reversed(panel))
            # Leave a gap between the diagonal infill and the yellow handrail.
            lip = .06 * unit((q - p)[PLAN])
            rail = (p, p + xyz(lip, 0.), p + xyz(lip, 1.04), p + (0., 1.04, 0.))
            paint.quad(STEEL, *rail)
            paint.quad(STEEL, *reversed(rail))
    if cap:
        a, b = sections[-1]
        panel = (a + (0., .92, 0.), b + (0., .92, 0.), b + (0., 1.04, 0.), a + (0., 1.04, 0.))
        paint.quad(YELLOW, *panel)
        paint.quad(YELLOW, *reversed(panel))


def add_deck(paint, sections):
    thickness = np.array([0., .18, 0.])
    for tri in triangles(sections):
        paint.triangle(DECK, *tri)
        paint.triangle(STEEL, *(tri[::-1] - thickness))


def add_pier(paint, center, base, deck, material=SUPPORT):
    if deck - base < .30:
        return
    angles = np.arange(8) * math.tau / 8
    ring = center + .23 * np.column_stack((np.cos(angles), np.sin(angles)))
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        paint.quad(material, xyz(b, base - .10), xyz(a, base - .10), xyz(a, deck), xyz(b, deck))


def new_switchback(paint, approach, ramp, top, bottom, surface, roadway):
    distances = path_data(ramp)[2]
    landing_start, landing_end = distances[1:3]
    grade_length = distances[-1] - (landing_end - landing_start)
    extra = [2.8, landing_start, landing_end]
    stations, coords = profiles(ramp, 2.4, extra)
    progress = stations - np.clip(stations - landing_start, 0., landing_end - landing_start)
    levels = top + (bottom - top) * progress / grade_length
    across = normals(np.vstack((approach[-2], coords)))[1:]
    widths = .88 + (1.65 - .88) * np.maximum(0., 1. - stations / 2.8)
    sections = deck_strip(coords, levels, widths, across)
    add_deck(paint, sections)
    fences(paint, sections)
    for i in np.r_[np.arange(4, len(sections) - 2, 4), np.searchsorted(stations, landing_start)]:
        point = coords[i]
        if len(roadway.heights(point)) == 0:
            add_pier(paint, point, surface(point), levels[i] - .15)
    return sections, float((top - bottom) / grade_length)


def new_staircase(paint, points, top, bottom, surface, roadway):
    a, b = points
    length = np.linalg.norm(b - a)
    forward = (b - a) / length
    # Retain a level connection into the bridge and a pause between flights.
    landing = 1.45
    stairs = int(math.ceil((top - bottom) / .172))
    up_steps = stairs // 2
    go = (length - 3 * landing) / stairs
    dist, height = [0., landing], [top, top]
    for i in range(stairs):
        at = dist[-1]
        y = top + (bottom - top) * (i + 1) / stairs
        dist.extend((at, at + go))
        height.extend((y, y))
        if i + 1 == up_steps:
            dist.append(dist[-1] + landing)
            height.append(y)
    dist.append(length)
    height.append(bottom)
    coords = a + np.asarray(dist)[:, None] * forward
    across = np.tile(normal2(forward), (len(coords), 1))
    widths = np.full(len(coords), .91)
    sections = deck_strip(coords, np.array(height), widths, across)
    for i, (p, q) in enumerate(zip(sections, sections[1:])):
        if dist[i] == dist[i + 1]:
            paint.quad(STEEL, p[1], p[0], q[0], q[1])
        else:
            add_deck(paint, np.array([p, q]))

    # Use continuous rails beside the stair runs rather than zigzagging at every tread.
    turn = landing + up_steps * go
    left = [0., landing, turn, turn + landing, length - landing, length]
    h_turn = top + (bottom - top) * up_steps / stairs
    heights = np.array([top, top, h_turn, h_turn, bottom, bottom])
    sample = sorted(set([*left, *np.arange(1.5, length, 1.5)]))
    railing = deck_strip(a + np.asarray(sample)[:, None] * forward,
                         np.interp(sample, left, heights), np.full(len(sample), .91))
    fences(paint, railing)
    for run in (landing + 3., turn, length - landing - 2.):
        point = a + forward * run
        if not len(roadway.heights(point)):
            add_pier(paint, point, surface(point), np.interp(run, left, heights) - .18)
    return sections


def repair_castellana_landings(path, osm, size, project, dem, add_accessor, write_glb):
    """Replace the flattened switchback and both false extensions of the mapped stairs."""
    doc, raw = read_glb(path)
    if doc.get('extras', {}).get(MARKER):
        return 0, 0
    offset = np.asarray([int(v) * size for v in TILE.split('_')])
    approach, ramp, steps = castellana_paths(osm, project, offset)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    sets = {material: SurfaceIndex() for material in (DECK, *WALK, *TERRAIN)}
    roads = SurfaceIndex()
    parts = []
    for part in mesh['primitives']:
        name = doc['materials'][part['material']]['name']
        if name not in BRIDGE | WALK | TERRAIN | ROAD:
            continue
        v, ids = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[ids]
        parts.append((name, part, faces))
        if name in sets:
            sets[name].add(faces[:, :, :3])
        if name in ROAD:
            roads.add(faces[:, :, :3])
    for idx in (*sets.values(), roads):
        idx.finalize()

    def dem_height(point):
        return dem(*(point + offset))

    def foot_level(point):
        base = dem_height(point) + 5.6
        options = [y for y in sets[DECK].heights(point) if abs(y - base) < .20]
        return max(options, default=base)

    def landing(point):
        options = [y for key in WALK for y in sets[key].heights(point)]
        if options:
            return max(options)
        return footing(point)

    def footing(point):
        return max((y for key in TERRAIN for y in sets[key].heights(point)), default=dem_height(point))

    ramp_top, stair_top = (foot_level(p) for p in (ramp[0], steps[0]))
    ramp_end, stair_end = (landing(p) + .013 for p in (ramp[-1], steps[-1]))
    for end, y in ((ramp[-1], ramp_end), (steps[-1], stair_end)):
        if any(abs(h - y) < .35 for h in roads.heights(end)):
            raise ValueError('A surveyed La Castellana footbridge landing overlaps a carriageway')

    grid = defaultdict(list)
    _, old_loop = profiles(ramp[:-1], 3.8)
    miter = normals(np.vstack((approach[-2], old_loop)))[1:]
    add_old_approach(grid, old_loop, [foot_level(p) for p in old_loop], 1.94, across=miter)
    _, old_steps = profiles(steps, 3.)
    add_old_approach(grid, old_steps[1:], [foot_level(p) for p in old_steps[1:]], 1.84)
    # Clear the stair railing at its joint to the span while preserving the deck platform.
    stair_entry = defaultdict(list)
    add_old_approach(stair_entry, old_steps[:2], [foot_level(p) for p in old_steps[:2]], 1.20)
    for endpoint, direction in (
        (ramp[-2], unit(ramp[-2] - ramp[-3])),
        (steps[-1], unit(steps[-1] - steps[0])),
        (steps[0], unit(steps[0] - steps[-1])),
        (approach[0], unit(approach[0] - approach[1])),
    ):
        legacy_tail(grid, endpoint, direction, foot_level(endpoint), dem_height)

    support_grid = defaultdict(list)
    path_points = np.vstack((approach, ramp[1:-1]))
    chain = path_data(path_points)[2]
    support_locs = [
        position_at(path_points, chain, x)[0]
        for x in np.arange(9., chain[-1] - 3.5, 18.) if x >= chain[len(approach) - 1] - .1
    ]
    step_delta = steps[-1] - steps[0]
    step_pier = steps[0] + unit(step_delta) * min(np.linalg.norm(step_delta) / 2, 9.)
    support_locs.extend((ramp[-2], step_pier, steps[-1]))
    for point in support_locs:
        run = np.array([[0., -.47], [0., .47]])
        height = foot_level(point)
        add_old_approach(support_grid, point + run, (height, height), .47, depth=6.9, rise=.16)

    paint = Paint()
    ramp_sections, slope = new_switchback(paint, approach, ramp, ramp_top, ramp_end, footing, roads)
    stair_sections = new_staircase(paint, steps, stair_top, stair_end, footing, roads)
    if slope > .095 or slope <= 0.:
        raise ValueError(f'La Castellana switchback slope is {slope:.1%}')
    tip = np.array([approach[0], approach[0] + unit(approach[0] - approach[1]) * .05])
    end_section = deck_strip(tip, np.full(2, foot_level(tip[0])), np.full(2, 1.64))
    fences(paint, end_section, cap=True)

    # The formerly generated stair extension overlapped the real span at
    # its upper joint. Keep the span's own walking surface there.
    upper_axis = unit(approach[0] - approach[2])
    upper_side = normal2(upper_axis)
    upper_origin = approach[0]
    upper_length = (upper_origin - approach[2]) @ upper_axis

    deltas = 0
    draws = len(mesh['primitives'])
    payload = bytearray(raw)
    for name, part, faces in parts:
        if name not in BRIDGE:
            continue
        use = grid
        if name in {STEEL, YELLOW, CURB, SUPPORT}:
            use = defaultdict(list, {key: list(value) for key, value in grid.items()})
            if name in {STEEL, YELLOW, CURB}:
                limit_grid(stair_entry, use)
            if name == SUPPORT:
                limit_grid(support_grid, use)
        removable = np.ones(len(faces), dtype=bool)
        if name == DECK:
            relative = faces[:, :, PLAN] - upper_origin
            across = (np.abs(relative @ upper_side) <= 1.86).all(axis=1)
            along = relative @ upper_axis
            near = across & (along.min(axis=1) > -upper_length - .07) & (along.max(axis=1) < .07)
            for i in np.flatnonzero(near):
                if all(abs(y - dem_height((x, z)) - 5.6) < .13 for x, y, z in faces[i, :, :3]):
                    removable[i] = False
        kept = replace_faces(faces, use, removable)
        if kept is None:
            continue
        deltas += len(kept) - len(faces)
        if kept:
            append_geometry(doc, payload, part, np.asarray(kept).reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    for name, faces in paint.parts.items():
        if not faces:
            continue
        part = {'material': materials[name], 'mode': 4}
        append_geometry(doc, payload, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        mesh['primitives'].append(part)
        deltas += len(faces)
    doc.setdefault('extras', {})[MARKER] = {
        'switchbackGrade': round(slope, 4),
        'rampLanding': ramp_sections[-1].mean(axis=0).tolist(),
        'stairLanding': stair_sections[-1].mean(axis=0).tolist(),
    }
    write_glb(path, doc, compact_views(doc, payload))
    return deltas, len(mesh['primitives']) - draws
