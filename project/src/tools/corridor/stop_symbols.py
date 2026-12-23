"""Fit stop bars and upstream PARE legends to mapped Bogotá approaches."""

from collections import defaultdict
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import compact_views, intersection, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import COLORS, PLAN, PROFILES, WHITE, Paint, linear, normal2, tags
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at


MARKER = 'mappedStopSymbols'
ROAD = {'road.asphalt', 'road.trunk'}
OBSTACLES = {'ground.sidewalk', 'ground.brickPavers', 'road.curb', 'road.separator',
             'road.cycleway', 'road.busway', 'road.busway.asphalt', 'road.busway.pavers'}
SETBACK = PROFILES['stop-line']['crosswalkMinimumSetbackM']


def levels(faces, points, reference):
    """Sample all glyph vertices together on the highest matching pavement."""
    result = np.full(len(points), -np.inf)
    for triangle in faces:
        a, b, c = triangle
        basis = np.array([(b - a)[PLAN], (c - a)[PLAN]])
        if abs(np.linalg.det(basis)) < 1e-8:
            continue
        uv = (points - a[PLAN]) @ np.linalg.inv(basis)
        height = a[1] + uv @ [b[1] - a[1], c[1] - a[1]]
        covered = (uv.min(axis=1) >= -1e-6) & (uv.sum(axis=1) <= 1.000001)
        covered &= abs(height - reference) < .35
        result[covered] = np.maximum(result[covered], height[covered])
    return result


@lru_cache(maxsize=1)
def pare_template():
    # Match the surveyed road legends at Calle 127, including their stroke width.
    paint = Paint()
    paint.legend('PARE', 2., 1.6, .11, WHITE, lambda x, y: (x, 0., -y))
    return np.asarray(paint.parts[WHITE])[:, :, PLAN] * [1., -1.]


def nearby(index, center, radius, grade):
    faces = index.nearby(center, radius)
    bounds = faces[:, :, PLAN] - center
    mask = ((bounds.min(axis=1) < radius) & (bounds.max(axis=1) > -radius)).all(axis=1)
    mask &= (faces[:, :, 1].min(axis=1) < grade + .50) & (faces[:, :, 1].max(axis=1) > grade - .40)
    return faces[mask]


def stop_geometry(row, point, grade, road, blocked, paint):
    forward = np.asarray(row['forward'])
    right = normal2(forward)
    basis = np.array([right, forward])
    thickness = row['width'] + .02
    # Stay on the incoming half of two-way roads. The final extents are
    # measured against the packed asphalt, which may narrow at a junction.
    low = -3. if row['oneway'] else .10
    high = 3.
    road_faces = nearby(road, point, 9., grade)
    barriers = nearby(blocked, point, 9., grade)
    marks = nearby(paint, point, 9., grade)
    projected = (marks[:, :, PLAN] - point) @ basis.T
    lo, hi = projected.min(axis=1), projected.max(axis=1)
    span = hi - lo
    count = row.get('oneway_lanes', 1)
    # A two-in, one-out approach has its centerline half a lane left of the
    # OSM axis. Require both mapped lane counts and matching divider geometry.
    if row.get('two_in_one_out'):
        stripes = (span[:, 0] < .24) & (span[:, 1] > 1.) & (lo[:, 1] < 0.)
        offsets = (hi[stripes, 0] + lo[stripes, 0]) / 2
        left_edge = offsets[(offsets > -2.) & (offsets < -1.3)]
        divider = offsets[(offsets > 1.3) & (offsets < 2.)]
        if len(left_edge) and len(divider):
            low = float(np.median(left_edge)) + .10
            high = 2 * float(np.median(divider)) - low
            count = 2
    inside = (hi[:, 0] > low + .03) & (lo[:, 0] < high - .03)
    bars = inside & (span[:, 1] >= row['width'] - .015) & (span[:, 1] < thickness + .08)
    bars &= (lo[:, 1] >= -4.25) & (hi[:, 1] <= 1.)
    existing = bars.sum() >= 2 and np.ptp(projected[bars, :, 0]) > 1.75
    if existing:
        center = float(np.median(projected[bars, :, 1].mean(axis=1)))
        left = float(lo[bars, 0].min())
        end = float(hi[bars, 0].max())
    else:
        center = 0.
        for crossing in row['crossings']:
            side, ahead = (np.asarray(crossing) - row['point']) @ basis.T
            if abs(side) < 3.2 and ahead > -1.25:
                center = min(center, ahead - 1.25 - SETBACK - thickness / 2)
        # Keep the actual upstream edge of painted zebra stripes clear too.
        zebra = inside & (span[:, 1] > .7) & (span[:, 0] > .35)
        zebra &= (hi[:, 1] > -.5) & (lo[:, 1] < 2.)
        if zebra.any():
            center = min(center, lo[zebra, 1].min() - SETBACK - thickness / 2)
        if center < -3.7:
            return [], 'crossing extends beyond surveyed stop', None
        offsets = np.arange(low, high + .01, .10)
        probes = np.array([(s, center + d) for s in offsets for d in (-thickness / 2, 0., thickness / 2)])
        points = point + probes @ basis
        heights = levels(road_faces, points, grade)
        clear = np.isfinite(heights) & (levels(barriers, points, grade) < heights + .004)
        fit = np.flatnonzero(clear.reshape(-1, 3).all(axis=1))
        if not len(fit) or len(fit) != fit[-1] - fit[0] + 1 or offsets[fit[-1]] - offsets[fit[0]] < 2.15:
            return [], 'insufficient clear asphalt', None
        left, end = offsets[fit[0]] + .08, offsets[fit[-1]] - .08
        overlap = (hi[:, 0] > left) & (lo[:, 0] < end) & (hi[:, 1] > center - thickness / 2)
        overlap &= lo[:, 1] < center + thickness / 2
        if overlap.any():
            return [], 'existing paint across line', None

    result = []
    if not existing:
        edges = np.linspace(left, end, int(np.ceil((end - left) / .23)) + 1)
        corners = np.array([(s, center + d) for s in edges for d in (-thickness / 2, thickness / 2)])
        points = point + corners @ basis
        y = levels(road_faces, points, grade)
        if not np.isfinite(y).all():
            return [], 'uncovered line corner', None
        strip = np.column_stack((points[:, 0], y + .009, points[:, 1])).reshape(-1, 2, 3)
        bar = Paint()
        for a, b in zip(strip, strip[1:]):
            bar.quad(WHITE, a[0], b[0], b[1], a[1])
        result.extend(bar.parts[WHITE])

    middle = (left + end) / 2
    # Fit each one-way lane independently to avoid straddling a dashed divider.
    lane_width = (end - left) / count
    legends = []
    for lane in range(count):
        lane_center = left + (lane + .5) * lane_width if count > 1 else middle
        word = np.array([lane_center, center - 3.])
        # Avoid crossing symbols, lane dashes or a previously installed legend.
        overlap = ((hi > word - [1.06, .84]) & (lo < word + [1.06, .84])).all(axis=1)
        if not overlap.any() and lane_width >= 2.12:
            template = pare_template()
            footprint = point + (template.reshape(-1, 2) + word) @ basis
            unique, inverse = np.unique(footprint, axis=0, return_inverse=True)
            y = levels(road_faces, unique, grade)
            if np.isfinite(y).all() and (levels(barriers, unique, grade) < y + .004).all():
                xyz = np.column_stack((unique[:, 0], y + .009, unique[:, 1]))[inverse].reshape(-1, 3, 3)
                faces = Paint()
                for tri in xyz:
                    faces.triangle(WHITE, *tri)
                result.extend(faces.parts[WHITE])
                legends.append(word)
    if legends:
        return result, 'legend' if existing else 'bar and legend', point + np.mean(legends, axis=0) @ basis
    return result, 'existing bar' if existing else 'bar', point + forward * center + right * middle


def index_surfaces(doc, data, road, blocked, paint, shift, skip_stops=False):
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    for part in mesh['primitives']:
        if skip_stops and part.get('extras', {}).get(MARKER):
            continue
        name = doc['materials'][part['material']]['name']
        if name in ROAD:
            target = road
        elif name in OBSTACLES:
            target = blocked
        elif name in ('road.marking', WHITE, 'road.paint.yellow'):
            target = paint
        else:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        target.add(vertices[ids, :3] + shift)


def load_surfaces(path, neighbors=()):
    doc, data = read_glb(path)
    road, blocked, paint = SurfaceIndex(), SurfaceIndex(), SurfaceIndex()
    index_surfaces(doc, data, road, blocked, paint, np.zeros(3))
    for other_path, dx, dz in neighbors:
        other_doc, other_data = read_glb(other_path)
        index_surfaces(other_doc, other_data, road, blocked, paint, np.array([dx, 0., dz]), skip_stops=True)
    for index in (road, blocked, paint):
        index.finalize()
    return doc, data, road, blocked, paint


def append_symbols(path, doc, data, faces, marker, rows, add_accessor, write_glb):
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    white = next((i for i, material in enumerate(doc['materials']) if material['name'] == WHITE), None)
    if white is None:
        white = len(doc['materials'])
        doc['materials'].append({'name': WHITE, 'pbrMetallicRoughness': {
            'baseColorFactor': [*linear(COLORS[WHITE]), 1.], 'metallicFactor': 0., 'roughnessFactor': .84}})
    payload = bytearray(data)
    part = {'material': white, 'mode': 4, 'extras': {marker: True}}
    append_geometry(doc, payload, part, np.concatenate(faces), origin, scale, add_accessor)
    mesh['primitives'].append(part)
    doc.setdefault('extras', {})[marker] = rows
    write_glb(path, doc, compact_views(doc, payload))



def apply_stop_symbols(path, packet, tile, size, step, rows, add_accessor, write_glb, neighbors=()):
    doc, data, road, blocked, paint = load_surfaces(path, neighbors)
    if MARKER in doc.get('extras', {}):
        return 0, 0, []
    offset = np.array([int(n) * size for n in tile.split('_')])
    report, faces = [], []
    for row in rows:
        point = np.asarray(row['point']) - offset
        grade = row.get('grade')
        if grade is None:
            grade = ground_at({tile: packet}, size, step, *row['point'])
        entry = {'node': row['node'], 'way': row['way'], 'forward': row['forward']}
        report.append(entry)
        if grade is None or not any(abs(y - grade) < .30 for y in road.heights(point)):
            entry['status'] = 'no ground approach'
            continue
        geometry, status, focus = stop_geometry(row, point, grade, road, blocked, paint)
        entry['status'] = status
        if geometry and neighbors:
            geometry = clip_tile(geometry, size)
        if geometry:
            x, z = focus + offset
            entry['center'] = [float(x), float(grade), float(z)]
            faces.extend(geometry)
    if not faces:
        return 0, 0, report
    accepted = [row for row in report if 'center' in row]
    append_symbols(path, doc, data, faces, MARKER, accepted, add_accessor, write_glb)
    return len(faces), 1, report


def clip_tile(faces, size):
    planes = np.array([[1., 0., 0., 0.], [-1., 0., 0., size],
                       [0., 0., 1., 0.], [0., 0., -1., size]])
    clipped = []
    for face in faces:
        polygon = intersection(face, planes)
        for i in range(1, len(polygon) - 1):
            clipped.append(np.asarray([polygon[0], polygon[i], polygon[i + 1]]))
    return clipped


def stop_survey(osm_dir, indexed, project, size, core):
    """Keep only stops with one inbound mapped way and an explicit direction."""
    result = defaultdict(list)
    for tile in indexed:
        source = osm_dir / f'candelaria_{tile}.osm'
        if not source.exists():
            continue
        raw = source.read_bytes()
        if b'v="stop"' not in raw and b"v='stop'" not in raw:
            continue
        root = ET.fromstring(raw)
        nodes = {n.get('id'): n for n in root.findall('node')}
        controls = {}
        for ref, node in nodes.items():
            nt = tags(node)
            if nt.get('highway') == 'stop' and nt.get('direction') in ('forward', 'backward'):
                controls[ref] = 1 if nt['direction'] == 'forward' else -1

        def coordinates(ref):
            node = nodes[ref]
            return np.asarray(project((float(node.get('lon')), float(node.get('lat')))))

        candidates = defaultdict(list)
        for way in root.findall('way'):
            refs = [nd.get('ref') for nd in way.findall('nd')]
            if not controls.keys() & set(refs):
                continue
            wt = tags(way)
            if wt.get('highway', '').removesuffix('_link') not in {
                    'motorway', 'trunk', 'primary', 'secondary', 'tertiary',
                    'residential', 'unclassified', 'living_street', 'service'}:
                continue
            if (wt.get('area') == 'yes' or wt.get('bridge', 'no') != 'no' or wt.get('tunnel', 'no') != 'no'
                    or any(wt.get(key) in ('no', 'private') for key in ('access', 'vehicle', 'motor_vehicle'))):
                continue
            oneway = wt.get('oneway')
            if oneway is None and (wt.get('highway') == 'motorway' or wt.get('junction') == 'roundabout'):
                oneway = 'yes'
            direction = -1 if oneway == '-1' else 1 if oneway in ('yes', 'true', '1') else 0
            lanes = wt.get('lanes', '')
            oneway_lanes = int(lanes) if direction and lanes.isdecimal() and 1 <= int(lanes) <= 6 else 1
            speed = wt.get('maxspeed', '')
            width = 'over50MinimumWidthM' if speed.isdecimal() and int(speed) > 50 else 'upTo50MinimumWidthM'
            for i, ref in enumerate(refs):
                travel = controls.get(ref)
                if not travel or (direction and direction != travel):
                    continue
                prev = i - travel
                if not 0 <= prev < len(refs) or refs[prev] not in nodes:
                    continue
                point = coordinates(ref)
                x, z = point
                if f'{int(x // size)}_{int(z // size)}' != tile or core[0] < x < core[1] and core[2] < z < core[3]:
                    continue
                heading = point - coordinates(refs[prev])
                length = np.linalg.norm(heading)
                if length < .30:
                    continue
                crossings = [coordinates(n).tolist() for n in refs
                             if n in nodes and tags(nodes[n]).get('highway') == 'crossing'
                             and np.linalg.norm(coordinates(n) - point) < 10.]
                incoming = 'lanes:forward' if travel == 1 else 'lanes:backward'
                two_in_one_out = not direction and lanes == '3' and wt.get(incoming) == '2'
                candidates[ref].append({'node': ref, 'way': way.get('id'), 'point': point.tolist(),
                                        'forward': (heading / length).tolist(), 'oneway': bool(direction),
                                        'oneway_lanes': oneway_lanes, 'two_in_one_out': two_in_one_out,
                                        'width': PROFILES['stop-line'][width], 'crossings': crossings})
        result[tile].extend(rows[0] for rows in candidates.values() if len(rows) == 1)
    return {tile: rows for tile, rows in result.items() if rows}


def stop_jobs(survey, indexed, packets, size, step, source):
    """Read both sides of any tile seam crossed by a stop bar or legend."""
    jobs = defaultdict(list)
    neighbors = defaultdict(set)
    for tile, rows in survey.items():
        for row in rows:
            point = np.asarray(row['point'])
            forward = np.asarray(row['forward'])
            right = normal2(forward)
            sides = (-2., 6.) if row.get('two_in_one_out') else (-3. if row['oneway'] else .1, 3.)
            corners = [point + side * right + along * forward
                       for side in sides for along in (-4., .21)]
            tiles = {tile}
            for x, z in corners:
                other = f'{int(x // size)}_{int(z // size)}'
                if other in indexed:
                    tiles.add(other)
            grade = ground_at(packets, size, step, *point)
            for target in tiles:
                jobs[target].append(dict(row, grade=grade))
                a, b = map(int, target.split('_'))
                for other in tiles - {target}:
                    c, d = map(int, other.split('_'))
                    neighbors[target].add((source / indexed[other]['mesh'], (c - a) * size, (d - b) * size))
    return jobs, neighbors


def apply_stop_markings(output, indexed, packets, size, step, osm_dir, project, core, add_accessor, write_glb):
    survey = stop_survey(osm_dir, indexed, project, size, core)
    jobs, neighbors = stop_jobs(survey, indexed, packets, size, step, output)
    total = 0
    reports = {}
    for tile, rows in jobs.items():
        spec = indexed[tile]
        added, draws, reports[tile] = apply_stop_symbols(
            output / spec['mesh'], packets[tile], tile, size, step, rows, add_accessor, write_glb, neighbors[tile])
        spec['triangles'] += added
        spec['peakCellTriangles'] += added
        spec['draws'] += draws
        total += added
    return total, reports
