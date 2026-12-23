"""Restore the NQS surface above the Plaza de la Hoja bus depot entrance."""
import re
import xml.etree.ElementTree as ET

import numpy as np

from busway_layout import Layout, replace_faces
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import LINE_WIDTHS, PLAN, PROFILES, WHITE, Paint, tags, unit
from roadside_fixtures import read_glb, SurfaceIndex
from route_grade import ground_at
from stop_symbols import clip_tile
from turn_arrows import arrow

TILES = ('-2_2', '-2_3')
MARKER = 'plazaHojaSurface'
DEPOT = {'712426692', '712426703'}
# The approach curves and the turning links also lie below the carriageway.
LINKS = DEPOT | {'712426691', '712426693', '712426694', '712426699', '712426701',
                 '712426702', '712426704'}
PAVING = {'road.asphalt', 'road.trunk', 'road.busway', 'road.busway.asphalt', 'road.separator',
          'road.curb', 'ground.sidewalk', 'ground.brickPavers', 'road.marking', WHITE}


def survey(osm, project):
    root = ET.parse(osm).getroot()
    nodes = {n.get('id'): n for n in root.findall('node')}
    ways = {w.get('id'): w for w in root.findall('way')}

    def points(wid):
        refs = [nodes[n.get('ref')] for n in ways[wid].findall('nd')]
        return np.array([project([float(n.get('lon')), float(n.get('lat'))]) for n in refs])

    for wid in DEPOT:
        way = ways[wid]
        if tags(way).get('tunnel') != 'yes' or not any(
                tags(nodes[n.get('ref')]).get('amenity') == 'parking_entrance' for n in way.findall('nd')):
            raise ValueError(f'Check the updated depot survey for {wid}')
    road = points('1054848267')
    forward = unit(road[-1] - road[0])
    basis = np.array([forward, [forward[1], -forward[0]]])
    exit_line = (points('1016273849') - road[0]) @ basis.T
    return road[0], basis, exit_line


def mark_depot_links(packet):
    for lane in packet['lanes']:
        match = re.search(r'-tm-way-(\d+)-', lane['id'])
        if match and match[1] in LINKS:
            lane['underground'] = True


def restore_surface(path, tile, packets, size, step, survey_data, add_accessor, write_glb):
    anchor, basis, exit_line = survey_data
    mark_depot_links(packets[tile])
    doc, raw = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0
    offset = np.array([int(n) * size for n in tile.split('_')])
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    paint = Paint()

    # Distances along the mapped four-lane road and across it, positive left.
    # End cuts are on intact pavement either side of the underground turn.
    start, end = 23.8, 51.6
    outer, inner = -24., 21.0

    # Match the adjoining triangles at both ends. The road surface can differ
    # a few centimetres from the underlying 16 m physics height grid.
    seams = [SurfaceIndex(), SurfaceIndex(), SurfaceIndex()]
    for part in parts:
        name = doc['materials'][part['material']]['name']
        if name not in PAVING or name in ('road.curb', 'road.separator', WHITE, 'road.marking'):
            continue
        v, ids = mesh_arrays(doc, raw, part, scale, origin)
        category = 2 if name.startswith('ground.') else int(name.startswith('road.busway'))
        seams[category].add(v[ids, :3])
    for index in seams:
        index.finalize()

    def point(s, u, lift=0.):
        x, z = anchor + [s, u] @ basis
        y = ground_at(packets, size, step, x, z)
        distance = min(s-start, end-s)
        if distance < 1.5 and lift <= .17:
            first = s-start < end-s
            boundary = start if first else end
            target = anchor + [boundary, u] @ basis
            sample = target - offset + (-.03 if first else .03) * basis[0]
            category = 2 if lift == .17 else int(lift >= .04)
            levels = seams[category].heights(sample)
            if len(levels):
                expected = ground_at(packets, size, step, *target) + (.005, .04, .17)[category]
                delta = min(levels, key=lambda h: abs(h-expected)) - expected
                if abs(delta) < .15:
                    y += delta * (1. - max(0., distance) / 1.5)
        return np.array([x - offset[0], y + lift, z - offset[1]])

    layout = Layout()

    def section(s):
        xyz = point(s, (outer + inner) / 2)
        return s, xyz[PLAN], basis[1], xyz[1]
    layout.mask(PAVING, section(start), section(end), (inner - outer) / 2, (-1., 1.))

    # The grass polygon underneath the mapped pedestrian path can protrude
    # through its surface at the DEM break. Only clear the brick footprint.
    def path_section(s):
        xyz = point(s, -22.65)
        return s, xyz[PLAN], basis[1], xyz[1]
    layout.mask(['ground.grass'], path_section(1.), path_section(54.), 2.75, (-1., 1.))

    def band(name, a, b, low, high, lift, depth=0.):
        left, right = low
        far_left, far_right = high
        corners = [point(a, left, lift), point(b, far_left, lift),
                   point(b, far_right, lift), point(a, right, lift)]
        paint.quad(name, *corners)
        if name == 'road.busway':
            for face in paint.parts[name][-2:]:
                coords = (face[:, PLAN] + offset - anchor) @ basis.T
                face[:, 6:] = np.column_stack(((coords[:, 1] - 10.6) / 4., coords[:, 0] / 9.))
        if depth:
            for i, j in ((1, 0), (3, 2)):
                v, w = corners[i], corners[j]
                down = [0., depth, 0.]
                paint.quad(name, v, w, w - down, v - down)

    def edges(s):
        # The link flares away from the through carriageway. Match the packed
        # 3.4 m half-width and compensate for the angle of the diverging lane.
        i = np.searchsorted(exit_line[:, 0], s)
        ds, du = exit_line[i] - exit_line[i-1]
        edge = np.interp(s, *exit_line.T) - 3.4 * np.hypot(ds, du) / ds
        edge = min(-7.05, edge)
        # Tie the two edges of the central reservation into the existing
        # channel on both sides. The plotted tunnel turns must not cross it.
        median = 14.73 + .011 * (s - start)
        return [outer, -19.9, -19.55, edge - .36, edge, -7., 7., 7.4, 10.6,
                median, median + .42, median + 1.26, median + 1.68, inner]

    layers = [('ground.brickPavers', .17, 0.), ('road.curb', .185, .19),
              ('ground.sidewalk', .17, 0.), ('road.curb', .185, .19),
              ('road.asphalt', .005, 0.), ('road.trunk', .005, 0.),
              ('road.separator', .27, .27), ('road.busway.asphalt', .04, 0.),
              ('road.busway', .04, 0.), ('road.separator', .27, .27),
              ('ground.sidewalk', .17, 0.), ('road.separator', .27, .27),
              ('road.busway', .04, 0.)]
    stations = np.linspace(start, end, 43)
    for a, b in zip(stations, stations[1:]):
        lo, hi = edges(a), edges(b)
        for i, (name, lift, depth) in enumerate(layers):
            band(name, a, b, lo[i:i+2], hi[i:i+2], lift, depth)

    # Small recessed overlap covers the clipping tolerance at the join.
    for s, sign in ((start, -1), (end, 1)):
        boundaries = edges(s)
        for i, (name, lift, depth) in enumerate(layers):
            apron = boundaries[i:i+2]
            band(name, *sorted((s, s + sign * .12)), apron, apron, lift - .004)

    half = LINE_WIDTHS['multilaneDividedRoadM'] / 2
    pattern = PROFILES['longitudinal-dash-pattern-50']
    for u in (-3.5, 0., 3.5, 10.6):
        for s in np.arange(24., end, pattern['dashM'] + pattern['gapM']):
            cuts = np.linspace(s, min(end, s + pattern['dashM']), 7)
            for a, b in zip(cuts, cuts[1:]):
                band(WHITE, a, b, (u-half, u+half), (u-half, u+half), .055 if u > 7 else .02)
    # Straight arrows in the through lanes as seen on the southbound approach.
    for u in (-5.25, -1.75, 1.75, 5.25):
        for tri in arrow('through'):
            paint.triangle(WHITE, *(point(27. + y, u - x, .02) for x, y in tri))

    data = bytearray(raw)
    draws = len(parts)
    delta = 0
    for part in list(parts):
        name = doc['materials'][part['material']]['name']
        if name not in layout.masks:
            continue
        v, ids = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[ids]
        local = (faces[:, :, PLAN] + offset - anchor) @ basis.T
        allowed = ((local.max(axis=1) > [start-.1, outer-.1]) &
                   (local.min(axis=1) < [end+.1, inner+.1])).all(axis=1)
        if name == 'ground.grass':
            allowed[:] = True
        keep = replace_faces(faces, layout.masks[name], allowed)
        if keep is None:
            continue
        delta += len(keep) - len(faces)
        if keep:
            append_geometry(doc, data, part, np.concatenate(keep), origin, scale, add_accessor)
        else:
            parts.remove(part)
    for name, faces in paint.parts.items():
        clipped = clip_tile(faces, size)
        if not clipped:
            continue
        part = {'material': materials[name], 'mode': 4, 'extras': {MARKER: True}}
        append_geometry(doc, data, part, np.concatenate(clipped), origin, scale, add_accessor)
        parts.append(part)
        delta += len(clipped)
    doc.setdefault('extras', {})[MARKER] = {'surface': '1054848267', 'exit': '1016273849',
                                             'undergroundAccess': sorted(DEPOT)}
    write_glb(path, doc, compact_views(doc, data))
    return delta, len(parts) - draws
