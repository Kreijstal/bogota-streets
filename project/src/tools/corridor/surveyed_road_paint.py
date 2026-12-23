"""Replace generic striping on surveyed, physically separated carriageways."""

from argparse import ArgumentParser
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import compact_views, mesh_arrays, trim_overlays
from lane_finish import append_geometry
from regulatory_signage import (
    COLORS, LINE_WIDTHS, PAVED_ROADS, PLAN, PROFILES, REGISTRY, WHITE, Paint, linear,
    normal2, paint_line, path_data, position_at, projection, tags, unit,
)
from roadside_fixtures import read_glb, SurfaceIndex
from route_grade import ground_at


EDGE_TRANSITION = REGISTRY['profiles']['dotted-edge-transition']['values']
LANE_PATTERN = PROFILES['longitudinal-dash-pattern-50']
DIVIDED_WIDTH = LINE_WIDTHS['multilaneDividedRoadM']


class PavementPaint(Paint):
    """Keep stripes on the tessellated pavement through sharp grade changes."""

    def ribbon(self, material, a, b, width, surface):
        side = normal2(unit(b - a)) * (width / 2)
        corners = np.array([a - side, a + side, b + side, b - side])
        heights = [surface(p) for p in corners]
        middle = surface((a + b) / 2)
        if middle is None or any(h is None or abs(h - middle) > .20 for h in heights):
            return False
        before = len(self.parts[material])
        vertices = np.column_stack((corners[:, 0], np.array(heights) + .006, corners[:, 1]))
        for indices in ([0, 1, 2], [0, 2, 3]):
            self.conform(material, vertices[indices], surface, 3)
        return len(self.parts[material]) > before

    def conform(self, material, face, surface, remaining):
        p, q, r = face
        samples = np.array([(p + q) / 2, (q + r) / 2, (r + p) / 2, (p + q + r) / 3])
        actual = [surface(point[PLAN]) for point in samples]
        if any(y is None for y in actual):
            return
        levels = np.array(actual) + .006
        if np.max(abs(levels - samples[:, 1])) <= .004:
            self.triangle(material, p, q, r)
        elif remaining:
            samples[:, 1] = levels
            pq, qr, rp = samples[:3]
            for vertices in ((p, pq, rp), (pq, q, qr), (rp, qr, r), (pq, qr, rp)):
                self.conform(material, np.array(vertices), surface, remaining - 1)


def survey_ways(osm, survey, project, offset):
    root = ET.parse(osm).getroot()
    exit_road = survey.get('exit')
    ids = {wid for item in survey['carriageways'] for wid in (*item['ways'], item['speedWay'])}
    if exit_road:
        ids.add(exit_road['way'])
    ways = {w.get('id'): ([n.get('ref') for n in w.findall('nd')], tags(w))
            for w in root.findall('way') if w.get('id') in ids}
    refs = {ref for refs, _ in ways.values() for ref in refs}
    nodes = {
        n.get('id'): np.asarray(project([float(n.get('lon')), float(n.get('lat'))])) - offset
        for n in root.findall('node') if n.get('id') in refs
    }
    return ways, nodes


def road_chain(way_ids, ways, nodes):
    joined = []
    stations = {}
    total = 0.
    for wid in way_ids:
        refs, _ = ways[wid]
        if joined and joined[-1] != refs[0]:
            raise ValueError(f'OSM way {wid} does not continue the marking chain')
        points = np.array([nodes[ref] for ref in refs])
        distances = path_data(points)[2]
        if np.any(np.diff(distances) < .02):
            raise ValueError(f'OSM way {wid} contains duplicate marking points')
        stations[wid] = total
        total += distances[-1]
        joined.extend(refs[1:] if joined else refs)
    return np.array([nodes[ref] for ref in joined]), stations, total


def obsolete_stripes(faces, corridors, ground):
    """Select narrow longitudinal triangles while retaining transverse markings."""
    flat = faces[:, :, PLAN]
    edges = np.roll(flat, -1, axis=1) - flat
    lengths = np.linalg.norm(edges, axis=2)
    longest = np.argmax(lengths, axis=1)
    along = edges[np.arange(len(edges)), longest]
    width = np.abs(np.linalg.det(flat[:, 1:] - flat[:, :1])) / np.maximum(lengths.max(axis=1), .001)
    candidates = (lengths.max(axis=1) > .40) & (width > .012) & (width < .34)
    centers = faces.mean(axis=1)
    keep = np.ones(len(faces), dtype=bool)
    for points, start, end, half, level in corridors:
        minimum, maximum = points.min(axis=0) - half, points.max(axis=0) + half
        within = ((centers[:, PLAN] >= minimum) & (centers[:, PLAN] <= maximum)).all(axis=1)
        for k in np.flatnonzero(candidates & within & keep):
            point = centers[k, PLAN]
            station, _, tangent, offset = projection(point, points)
            if not (start - 1.5 < station < end + 1.5 and offset < half):
                continue
            if abs(np.dot(tangent, along[k])) < .94 * lengths[k, longest[k]]:
                continue
            # At a stacked crossing, an underpass repaint cannot erase deck paint.
            if level == 'ground' and abs(centers[k, 1] - ground(point)) > .32:
                continue
            keep[k] = False
    return keep


def clear_ground_marking_area(path, packet, tile, size, step, ways, nodes, survey, add_accessor, write_glb):
    offset = np.array([int(value) * size for value in tile.split('_')])
    total_faces = total_draws = 0
    for item in survey['carriageways']:
        if item['surface'] != 'ground' or 'edgeOffsetsM' not in item:
            continue
        points, _, length = road_chain(item['ways'], ways, nodes)
        path_stations = path_data(points)[2]
        start, end = item['trimM'][0], min(length - item['trimM'][1], item.get('endM', length))
        left, right = item['edgeOffsetsM']
        road_center = (left + right) / 2
        anchors = []
        for station in sorted(set([start, end, *path_stations[(path_stations > start) & (path_stations < end)],
                                   *np.arange(start + 3., end, 3.)])):
            point, tangent = position_at(points, path_stations, station)
            point += normal2(tangent) * road_center
            anchors.append([point[0], ground_at({tile: packet}, size, step, *(point + offset)), point[1]])
        _, faces, draws = trim_overlays(
            path, [{'kind': 'traffic-lane', 'localCenterline': anchors}], size, add_accessor, write_glb,
            busway='surveyed markings', half_width=(right - left) / 2 + .12,
        )
        total_faces += faces
        total_draws += draws
    return total_faces, total_draws


def fit_deck_traffic(packet, tile, marked_bridge_ways, deck):
    ids = {f'lane-{tile}-way-{wid}-0' for wid in marked_bridge_ways}
    for lane in packet['lanes']:
        if lane['id'] not in ids:
            continue
        source = np.asarray(lane['localCenterline'])
        profile = [source[0].tolist()]
        for a, b in zip(source, source[1:]):
            length = np.linalg.norm((b - a)[PLAN])
            samples = max(1, int(np.ceil(length / 3.5)))
            for fraction in np.arange(1, samples) / samples:
                point = a + (b - a) * fraction
                heights = deck.heights(point[PLAN])
                if len(heights):
                    point[1] = min(heights, key=lambda h: abs(h - point[1])) + .035
                profile.append(point.tolist())
            profile.append(b.tolist())
        lane['localCenterline'] = profile


def surveyed_paint_part(primitives, material):
    candidates = [part for part in primitives if part['material'] == material
                  and not part.get('extras', {}).get('surveyedStopLines')]
    tagged = [part for part in candidates if part.get('extras', {}).get('surveyedRoadPaint')]
    if len(tagged) > 1:
        raise ValueError('The surveyed longitudinal paint must use a single draw')
    return tagged[0] if tagged else candidates[-1]


def apply_road_paint(path, packet, tile, size, step, osm, survey, project, add_accessor, write_glb,
                     *, refresh=False):
    doc, data = read_glb(path)
    previous = doc.get('extras', {}).get('surveyedRoadPaint')
    if previous and not refresh:
        return 0, 0, {}
    offset = np.array([int(value) * size for value in tile.split('_')])
    ways, nodes = survey_ways(osm, survey, project, offset)
    clearance, clearance_draws = 0, 0
    if not previous:
        clearance, clearance_draws = clear_ground_marking_area(
            path, packet, tile, size, step, ways, nodes, survey, add_accessor, write_glb)
        doc, data = read_glb(path)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    before = len(mesh['primitives'])
    palette = {m['name']: i for i, m in enumerate(doc['materials'])}
    old_paint = 0
    if previous:
        original = surveyed_paint_part(mesh['primitives'], palette[WHITE])
        old_paint = doc['accessors'][original['indices']]['count'] // 3
        mesh['primitives'].remove(original)
    road, deck = SurfaceIndex(), SurfaceIndex()
    legacy_marks = []
    for part in mesh['primitives']:
        tag = doc['materials'][part['material']]['name']
        if tag not in PAVED_ROADS | {'bridge.deck', 'road.marking'}:
            continue
        v, ids = mesh_arrays(doc, data, part, scale, origin)
        if tag == 'road.marking':
            legacy_marks.append((part, v, ids))
            continue
        faces = v[ids, :3]
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        (deck if tag == 'bridge.deck' else road).add(faces[normal[:, 1] > .50 * np.linalg.norm(normal, axis=1)])
    road.finalize()
    deck.finalize()
    bridge_ways = {
        wid for item in survey['carriageways'] for wid in item['ways']
        if item['surface'] == 'upper' and ways[wid][1].get('bridge') == 'yes'
    }
    if not previous:
        fit_deck_traffic(packet, tile, bridge_ways, deck)

    def ground(point):
        return ground_at({tile: packet}, size, step, *(point + offset))

    def ground_road(point):
        base = ground(point)
        if base is None:
            return None
        return max((h for h in road.heights(point) if abs(h - base) < .20), default=None)

    def upper_road(point):
        elevated = deck.heights(point)
        return max(elevated) if len(elevated) else ground_road(point)

    surfaces = {'upper': upper_road, 'ground': ground_road}
    paint = PavementPaint()
    corridors = []
    report = {}
    exit_road = survey.get('exit')
    if exit_road and ways[exit_road['way']][0][0] != ways[exit_road['parentWay']][0][0]:
        raise ValueError('The exit paint requires a shared OSM start node with its carriageway')

    for item in survey['carriageways']:
        way_ids = item['ways']
        speed_tags = ways[item['speedWay']][1]
        lane_counts = {int(ways[wid][1]['lanes']) for wid in way_ids}
        if (len(lane_counts) != 1 or min(lane_counts) < 2 or int(speed_tags['maxspeed']) > 50
                or any(ways[wid][1].get('oneway') != 'yes' or ways[wid][1]['name'] != speed_tags['name']
                       for wid in way_ids)):
            raise ValueError(f'Confirm lane count, travel direction and posted speed for {way_ids}')
        points, stations, length = road_chain(way_ids, ways, nodes)
        start, end = item['trimM'][0], min(length - item['trimM'][1], item.get('endM', length))
        level = item['surface']
        surface = surfaces[level]
        lanes = lane_counts.pop()
        half = lanes * 1.75
        left, right = item.get('edgeOffsetsM', (-half + .23, half - .23))
        divisions = np.linspace(left, right, lanes + 1)[1:-1] if 'edgeOffsetsM' in item else (
            lane * 3.5 - half for lane in range(1, lanes))
        divider_count = sum(
            paint_line(paint, points, surface, WHITE, DIVIDED_WIDTH, lateral, start, end,
                       (LANE_PATTERN['dashM'], LANE_PATTERN['gapM']))
            for lateral in divisions
        )
        edge_count = paint_line(paint, points, surface, WHITE, DIVIDED_WIDTH, left, start, end)
        dotted = 0
        if exit_road and exit_road['parentWay'] in stations:
            entry, finish = (stations[exit_road['parentWay']] + value for value in exit_road['dottedEdgeM'])
            edge_count += paint_line(paint, points, surface, WHITE, DIVIDED_WIDTH, right, start, entry)
            edge_count += paint_line(paint, points, surface, WHITE, DIVIDED_WIDTH, right, finish, end)
            dotted = paint_line(paint, points, surface, WHITE, EDGE_TRANSITION['widthM'], right, entry, finish,
                                (EDGE_TRANSITION['dashM'], EDGE_TRANSITION['gapM']))
        else:
            edge_count += paint_line(paint, points, surface, WHITE, DIVIDED_WIDTH, right, start, end)
        corridors.append((points, start, end, half + .12, level))
        report['+'.join(way_ids)] = {
            'lanes': lanes, 'speedSourceWay': item['speedWay'], 'dividerStrips': divider_count,
            'edgeStrips': edge_count, 'dottedStrips': dotted, 'surface': level,
        }

    if exit_road:
        wid = exit_road['way']
        if ways[wid][1].get('oneway') != 'yes' or ways[wid][1].get('lanes') != '1':
            raise ValueError(f'Confirm the single exit lane on way {wid}')
        points, _, length = road_chain([wid], ways, nodes)
        edge_offset = exit_road['edgeOffsetM']
        count = sum(paint_line(paint, points, upper_road, WHITE, DIVIDED_WIDTH, sign * edge_offset, s, length - 1.)
                    for sign, s in zip((-1, 1), exit_road['edgeStartM']))
        corridors.append((points, 0., length - 1., edge_offset + .35, 'upper'))
        report[wid] = {'lanes': 1, 'edgeStrips': count}

    payload = bytearray(data)
    removed = 0
    for part, vertices, ids in legacy_marks:
        keep = obsolete_stripes(vertices[ids, :3], corridors, ground)
        if keep.all():
            continue
        removed += int((~keep).sum())
        if not keep.any():
            mesh['primitives'].remove(part)
        else:
            indices = np.ascontiguousarray(ids[keep].ravel())
            part['indices'] = add_accessor(doc, payload, indices, 5123 if indices.itemsize == 2 else 5125,
                                           len(indices), 'SCALAR', 34963)
    faces = paint.parts[WHITE]
    if WHITE not in palette:
        palette[WHITE] = len(doc['materials'])
        doc['materials'].append({'name': WHITE, 'pbrMetallicRoughness': {
            'baseColorFactor': [*linear(COLORS[WHITE]), 1.], 'metallicFactor': 0., 'roughnessFactor': .84}})
    part = {'material': palette[WHITE], 'mode': 4, 'extras': {'surveyedRoadPaint': True}}
    append_geometry(doc, payload, part, np.concatenate(faces).reshape(-1, 8), origin, scale, add_accessor)
    mesh['primitives'].append(part)
    previous_removed = previous['removedLegacyTriangles'] if previous else 0
    metadata = {'ways': report, 'removedLegacyTriangles': previous_removed + removed,
                'standards': ['road-marking-colors', 'longitudinal-line-widths',
                              'longitudinal-dash-pattern-50', 'dotted-edge-transition']}
    doc.setdefault('extras', {})['surveyedRoadPaint'] = metadata
    write_glb(path, doc, compact_views(doc, payload))
    return clearance + len(faces) - removed - old_paint, clearance_draws + len(mesh['primitives']) - before, metadata


def main():
    from pack_tiles import read_json, write_json, add_accessor, write_glb, world_xz

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tile', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    tile = args.tile
    survey = read_json(root / 'src/prep/corridor/signage-survey.json')[tile]['longitudinal']
    frame = read_json(root / 'src/prep/corridor/contract.json')['frame']
    manifest = read_json(args.source / 'index.json')
    spec = manifest['tiles'][tile]
    if args.source.resolve() == args.output.resolve():
        parser.error('write the updated tile to a separate staging directory')
    packet = read_json(args.source / spec['data'])
    args.output.mkdir(parents=True, exist_ok=True)
    mesh = args.output / spec['mesh']
    mesh.write_bytes((args.source / spec['mesh']).read_bytes())
    triangles, draws, report = apply_road_paint(
        mesh, packet, tile, manifest['tileSize'], manifest['groundStep'], root / f'osm/candelaria_{tile}.osm',
        survey, lambda p: world_xz(p, frame), add_accessor, write_glb,
    )
    spec['triangles'] += triangles
    spec['draws'] += draws
    write_json(args.output / spec['data'], packet)
    write_json(args.output / 'index.json', manifest)
    print(report)
    print(f'{tile} updated by {triangles:+} triangles and {draws:+} draws')


if __name__ == '__main__':
    main()
