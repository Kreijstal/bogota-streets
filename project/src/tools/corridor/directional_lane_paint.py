"""Replace generic centre dashes with lane dividers on surveyed carriageways."""

from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import bins, compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import (
    COLORS, LINE_WIDTHS, PAVED_ROADS, PLAN, PROFILES, WHITE, YELLOW, linear,
    normal2, path_data, position_at, tags, unit,
)
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at
from surveyed_road_paint import PavementPaint

MARKER = 'directionalLanePaint'
DASH = PROFILES['longitudinal-dash-pattern-50']
MAJOR = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary'}
LANE_WIDTH = 3.5  # Matches the half-width used by build_candelaria_tiles.
GENERIC = 'road.marking'


def dividers(meta):
    count = meta.get('lanes', '')
    if not count.isdecimal() or not 1 <= int(count) <= 6:
        return None
    count = int(count)
    one_way = meta.get('oneway') in ('yes', 'true', '1', '-1') or (
        'oneway' not in meta and meta['highway'] in ('motorway', 'motorway_link'))
    if one_way:
        split = 0
    elif meta.get('lanes:backward', '').isdecimal():
        split = int(meta['lanes:backward'])
    elif meta.get('lanes:forward', '').isdecimal():
        split = count - int(meta['lanes:forward'])
    elif count % 2 == 0:
        split = count // 2
    else:
        return None
    if not one_way and not 0 < split < count:
        return None
    changes = meta.get('change:lanes', '').split('|')
    width = LINE_WIDTHS['multilaneDividedRoadM' if one_way else 'wideTwoWaySingleCarriagewayM']
    result = []
    for i in range(1, count):
        solid = len(changes) == count and changes[i-1] in ('no', 'not_right', 'only_left') and (
            changes[i] in ('no', 'not_left', 'only_right'))
        if i == split:
            solid = meta.get('overtaking') == 'no' or solid
        result.append(((i - count / 2) * LANE_WIDTH, YELLOW if i == split else WHITE, width, solid))
    return result


def survey(osm, project, offset, size):
    root = ET.parse(osm).getroot()
    ways = {}
    refs = set()
    for way in root.findall('way'):
        meta = tags(way)
        if meta.get('highway', '').split('_')[0] not in MAJOR:
            continue
        if meta.get('bridge') in ('yes', 'viaduct') or meta.get('tunnel') == 'yes':
            continue
        if meta.get('junction') == 'roundabout' or meta.get('lanes:both_ways'):
            continue
        lines = dividers(meta)
        if lines is None:
            continue
        ids = [nd.get('ref') for nd in way.findall('nd')]
        if meta.get('oneway') == '-1':
            ids.reverse()
        ways[way.get('id')] = ids, lines, any(k.startswith('turn:lanes') for k in meta)
        refs.update(ids)
    points = {n.get('id'): np.asarray(project((float(n.get('lon')), float(n.get('lat'))))) - offset
              for n in root.findall('node') if n.get('id') in refs}
    grid = defaultdict(list)
    routes = {}
    for wid, (ids, lines, turns) in ways.items():
        if len(ids) < 2 or any(i not in points for i in ids):
            continue
        path = np.array([points[i] for i in ids])
        if (path.max(axis=0) < -10).any() or (path.min(axis=0) > size+10).any():
            continue
        delta, lengths, distance = path_data(path)
        if min(lengths) < .02:
            continue
        routes[wid] = path, distance, lines, turns
        for a, b, d, length, s in zip(path, path[1:], delta, lengths, distance):
            for key in bins(np.minimum(a, b) - .25, np.maximum(a, b) + .25):
                grid[key].append((wid, a, d / length, length, s))
    return routes, grid


def matches(faces, grid, ground):
    """Match only thin longitudinal faces at the original OSM centreline."""
    plan = faces[:, :, PLAN]
    edge = np.roll(plan, -1, axis=1) - plan
    lengths = np.linalg.norm(edge, axis=2)
    longest = lengths.max(axis=1)
    width = abs(np.linalg.det(plan[:, 1:] - plan[:, :1])) / np.maximum(longest, .001)
    for i in np.flatnonzero((longest > .16) & (width > .006) & (width <= .21)):
        center = faces[i, :, :3].mean(axis=0)
        p = center[PLAN]
        y = ground(p)
        if y is None or abs(center[1] - y) > .40:
            continue
        candidates = []
        for wid, a, tangent, length, s in grid.get(next(bins(p, p)), ()):
            d = (p - a) @ tangent
            if not -.1 <= d <= length + .1:
                continue
            across = (plan[i] - a) @ normal2(tangent)
            if np.max(abs(across)) > .145:
                continue
            station = s + (plan[i] - a) @ tangent
            candidates.append((np.max(abs(across)), wid, station.min(), station.max()))
        if candidates:
            _, wid, start, end = min(candidates)
            yield i, wid, start, end


def paint_intervals(matches, length, solid):
    # Recover the extents of the painted runs without filling junction gaps
    # already cleared by the packer's junction pass. The source dashes repeat
    # every 11 m with 7.5 m of unpainted pavement.
    groups = []
    for a, b in sorted(matches):
        if not groups or a > groups[-1][1] + 7.75:
            groups.append([a, b])
        else:
            groups[-1][1] = max(groups[-1][1], b)
    for a, b in groups:
        a, b = max(a, 0.), min(b, length)
        if solid:
            yield a, b
        else:
            for start in np.arange(a, b, DASH['dashM'] + DASH['gapM']):
                yield start, min(start + DASH['dashM'], b)


def trace_line(paint, path, distance, shift, color, width, intervals, surface):
    count = 0
    for start, end in intervals:
        if end - start < .15:
            continue
        stations = np.unique(np.r_[start, distance[(distance > start) & (distance < end)],
                                    np.arange(start + 3., end, 3.), end])
        trace = []
        for s in stations:
            point, direction = position_at(path, distance, s)
            if shift:
                before = position_at(path, distance, max(0., s - .01))[1]
                if (before @ direction) > -.9:
                    direction = unit(before + direction)
            trace.append(point + shift * normal2(direction))
        for a, b in zip(trace, trace[1:]):
            if np.linalg.norm(b - a) > .025:
                count += paint.ribbon(color, a, b, width, surface)
    return count


def apply_lane_paint(path, packet, tile, size, step, osm, project, add_accessor, write_glb):
    if not osm.is_file():
        return 0, 0, {}
    doc, raw = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0, {}
    offset = np.array([int(n) * size for n in tile.split('_')])
    routes, grid = survey(osm, project, offset, size)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}

    def ground(p):
        return ground_at({tile: packet}, size, step, *(p + offset))

    groups = defaultdict(list)
    originals = []
    for part in parts:
        if part['material'] != materials.get(GENERIC):
            continue
        v, i = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[i]
        hits = list(matches(faces, grid, ground))
        for _, wid, a, b in hits:
            groups[wid].append((a, b))
        originals.append((part, faces, hits))
    if not groups:
        return 0, 0, {}
    road = SurfaceIndex()
    for part in parts:
        if doc['materials'][part['material']]['name'] in PAVED_ROADS:
            v, i = mesh_arrays(doc, raw, part, scale, origin)
            road.add(v[i, :3])
    road.finalize()

    def surface(p):
        level = ground(p)
        if level is None:
            return None
        return max((y for y in road.heights(p) if abs(y - level) < .35), default=None)

    report = {}
    paint = PavementPaint()
    for wid, intervals in groups.items():
        path_points, distance, lines, turns = routes[wid]
        counts = defaultdict(int)
        for shift, color, width, solid in lines:
            spans = paint_intervals(intervals, distance[-1], solid)
            runs = trace_line(paint, path_points, distance, shift, color, width, spans, surface)
            if runs:
                counts[('yellow' if color == YELLOW else 'white') + ('Solid' if solid else 'Dashed')] += runs
        if counts or not lines:
            report[wid] = {**counts, 'turns': turns, 'lanes': len(lines) + 1}
    if not report:
        return 0, 0, {}

    data = bytearray(raw)
    draws = len(parts)
    delta = 0
    for part, faces, hits in originals:
        removed = [i for i, wid, _, _ in hits if wid in report]
        if not removed:
            continue
        remaining = np.delete(faces, removed, axis=0)
        delta -= len(removed)
        if len(remaining):
            append_geometry(doc, data, part, remaining.reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)
    # Existing surveyed materials may have been rounded by earlier mesh exports.
    for name in (WHITE, YELLOW):
        if name in materials:
            pbr = doc['materials'][materials[name]]['pbrMetallicRoughness']
            pbr['baseColorFactor'] = [*linear(COLORS[name]), 1.]
    for color, faces in paint.parts.items():
        if color not in materials:
            materials[color] = len(doc['materials'])
            doc['materials'].append({'name': color, 'pbrMetallicRoughness': {
                'baseColorFactor': [*linear(COLORS[color]), 1.], 'metallicFactor': 0., 'roughnessFactor': .84}})
        part = {'material': materials[color], 'mode': 4}
        append_geometry(doc, data, part, np.concatenate(faces), origin, scale, add_accessor)
        parts.append(part)
        delta += len(faces)
    doc.setdefault('extras', {})[MARKER] = report
    write_glb(path, doc, compact_views(doc, data))
    return delta, len(parts) - draws, report
