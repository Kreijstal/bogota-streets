"""Survey an archived transit crossing against the packed lane and deck envelopes."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'audit'), str(ROOT / 'src/prep/corridor')]
import build_candelaria_tiles as builder
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, tile_origin, world_xz, write_glb, write_json
from preview_bridge_profiles import remove_coplanar_fragments, remove_matches, stage_paths
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at
from terrain_relief import clip_faces


ASSETS = Path('build/assets/corridor')
BUS_HALF_WIDTH = 1.9
MAX_GRADE = .08


def way_chain(route, relation_id, way_ids, frame):
    relation = next((row for row in route.findall('relation') if row.get('id') == relation_id), None)
    if relation is None:
        raise ValueError(f'Archived relation {relation_id} is unavailable')
    tags = {tag.get('k'): tag.get('v') for tag in relation.findall('tag')}
    if tags.get('route') != 'bus':
        raise ValueError(f'OSM relation {relation_id} is outside the bus crossing model')
    members = [member.get('ref') for member in relation.findall('member') if member.get('type') == 'way']
    if not any(members[i:i + len(way_ids)] == list(way_ids) for i in range(len(members))):
        raise ValueError('Selected ways must be consecutive and in archived route order')
    ways = {way.get('id'): way for way in route.findall('way') if way.get('id') in way_ids}
    if absent := set(way_ids) - ways.keys():
        raise ValueError(f'Archived way geometry is unavailable for {sorted(absent)}')
    coordinates = {row.get('id'): (float(row.get('lon')), float(row.get('lat'))) for row in route.findall('node')}
    chain = []
    for key in way_ids:
        way = ways[key]
        ref = [node.get('ref') for node in way.findall('nd')]
        tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
        if tags.get('oneway') != 'yes' or tags.get('bus', 'no') == 'no' or len(ref) < 2:
            raise ValueError(f'OSM way {key} is outside the complete directed bus model')
        points = np.asarray([world_xz(coordinates[node], frame) for node in ref])
        if chain and chain[-1][1][-1] != ref[0]:
            raise ValueError(f'OSM way {key} does not begin at the preceding way’s terminal node')
        chain.append((key, ref, points, tags))
    return chain


def measures(points):
    return np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def at(stations, points, station):
    return np.asarray([np.interp(station, stations, component) for component in points.T])


def nearest(point, points):
    start = points[:-1]
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1e-8
    if not valid.any():
        raise ValueError('At least one finite path segment is required')
    start, vectors, lengths = start[valid], vectors[valid], lengths[valid]
    along = np.clip(np.sum((point - start) * vectors, axis=1) / lengths**2, 0., 1.)
    gaps = np.linalg.norm(start + along[:, None] * vectors - point, axis=1)
    index = int(np.argmin(gaps))
    return float(gaps[index]), float(np.r_[0., lengths.cumsum()][index] + along[index] * lengths[index])


def route_window(chain, origin, size):
    """Keep the complete interchange and stop the guide before each tile edge."""
    low, high = np.asarray(origin) + 1., np.asarray(origin) + size - 1.
    route = []
    for name, _, points, _ in chain:
        stations = measures(points)
        knots = np.unique(np.r_[stations, np.linspace(0., stations[-1], int(np.ceil(stations[-1] / 2.)) + 1)])
        for station in knots:
            p = at(stations, points, station)
            if np.all((low <= p) & (p <= high)):
                if not route or np.linalg.norm(route[-1][2] - p) > 1e-7:
                    route.append((name, float(station), p))
    if not route or not any(row[0] == chain[2][0] for row in route):
        raise ValueError('Selected tile does not contain the surveyed crossing')
    return route


def mesh_levels(path, origin):
    material_signs = {'bridge.deck': (1,), 'road.separator': (-1,), 'road.busway': (1,),
                      'road.busway.asphalt': (1,), 'road.trunk': (1,)}
    indices = {(name, sign): SurfaceIndex() for name, signs in material_signs.items() for sign in signs}
    doc, buffer = read_glb(path)
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            name = doc['materials'][primitive['material']]['name']
            if name not in material_signs:
                continue
            vertices, faces = mesh_arrays(doc, buffer, primitive, node['scale'], np.asarray(node['translation']) + origin)
            triangles = vertices[faces, :3]
            a, b, c = triangles.transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            for sign in material_signs[name]:
                index = indices[name, sign]
                index.add(triangles[normals[:, 1] * sign > .5 * np.linalg.norm(normals, axis=1)])
    for index in indices.values():
        index.finalize()
    return indices


def at_positive_deck(index, point, datum):
    elevated = index.heights(point)
    elevated = elevated[(elevated > datum + 3.) & (elevated < datum + 8.)]
    return float(min(elevated)) if len(elevated) else None


def profile_records(route, old_guide, indices, packet, tile, size, step):
    result = []
    for way, s, p in route:
        x, z = p
        datum = ground_at({tile: packet}, size, step, x, z)
        displacement, chainage = nearest(p, old_guide)
        deck = at_positive_deck(indices['bridge.deck', 1], p, datum)
        lower = {material: sorted(set(float(v) for v in levels.heights(p) if abs(v - datum) < .75))
                 for (material, sign), levels in indices.items() if sign > 0 and material != 'bridge.deck'}
        result.append({'way': way, 'wayMetres': s, 'xz': p.tolist(), 'groundY': float(datum), 'deckY': deck,
                       'lowerRoads': {key: values for key, values in lower.items() if values},
                       'oldGuideMetres': chainage, 'oldGuideLateralMetres': displacement})
    return result


def fixed_mouth_conflicts(chain, records, packet, origin):
    north = chain[1]
    bridge = chain[2]
    fork = north[2][0]
    mouth = bridge[2][0]
    boundary = next(row for row in records if row['way'] == north[0]
                    and np.linalg.norm(np.subtract(row['xz'], mouth)) < .01)
    deck = boundary['deckY']
    if deck is None:
        raise ValueError('The packed deck does not cover the surveyed northern mouth')
    matches = []
    for lane in packet['lanes']:
        if lane['kind'] != 'bus-lane' or any(f'-way-{key}-' in lane['id'] for key, _, _, _ in chain):
            continue
        points = np.asarray(lane['localCenterline']) + origin
        plan = points[:, [0, 2]]
        if np.linalg.norm(plan[0] - fork) > .02:
            continue
        length = measures(north[2])[-1]
        widths = BUS_HALF_WIDTH * 2
        corridor = [nearest(at(measures(north[2]), north[2], station), plan)[0]
                    for station in np.linspace(0., length, int(np.ceil(length / .10)) + 1)]
        lateral, station = nearest(mouth, plan)
        if max(corridor) + .05 >= widths:
            continue
        lower = float(np.interp(station, measures(plan), points[:, 1]))
        if deck - lower > .3:
            matches.append({'node': north[1][0], 'deckMouth': bridge[1][0], 'lowerLane': lane['id'],
                            'approachLength': float(length), 'combinedBusHalfWidths': widths,
                            'separationAtMouth': lateral, 'maxSeparationAlongApproach': max(corridor),
                            'lowerLaneY': lower, 'packedDeckY': deck, 'differenceY': deck - lower,
                            'maximumRiseFromForkAtEightPercent': float(length * MAX_GRADE)})
    return matches


def grade_departure(start_y, end_y, start_grade, end_grade, stations, easing=18., *, max_grade=MAX_GRADE):
    length = stations[-1]
    if length <= 2 * easing:
        raise ValueError('The mapped departure does not have room for both grade transitions')
    cruise = (end_y - start_y - easing * (start_grade + end_grade) / 2.) / (length - easing)
    if max(abs(start_grade), abs(cruise), abs(end_grade)) > max_grade:
        raise ValueError(f'The mapped departure exceeds the {max_grade:.0%} longitudinal grade limit')
    knots = np.unique(np.r_[stations, easing, length - easing])
    slopes = np.interp(knots, [0., easing, length - easing, length], [start_grade, cruise, cruise, end_grade])
    heights = start_y + np.r_[0., np.cumsum((slopes[:-1] + slopes[1:]) / 2. * np.diff(knots))]
    return knots, heights


def terminal_levels(indices, bridge, departure, datum, length):
    bridge_stations, departure_stations = measures(bridge), measures(departure)
    mouth = bridge[-1]
    deck = indices['bridge.deck', 1]
    before = at(bridge_stations, bridge, bridge_stations[-1] - 4.)
    start = at_positive_deck(deck, mouth, datum(mouth))
    previous = at_positive_deck(deck, before, datum(before))
    base_roads = [indices[material, 1] for material in ('road.busway', 'road.busway.asphalt')]

    def road_height(station):
        point = at(departure_stations, departure, station)
        candidates = np.concatenate([index.heights(point) for index in base_roads])
        level = datum(point)
        candidates = candidates[(candidates > level - .2) & (candidates < level + .3)]
        if not len(candidates):
            raise ValueError(f'No packed busway pavement at the departure join {station:.2f} m')
        return float(min(candidates))

    if start is None or previous is None:
        raise ValueError(f'Missing upper packed deck at mapped departure mouth {mouth}')
    return start, road_height(length), (start - previous) / 4., (road_height(length + 1.) - road_height(length - 1.)) / 2.


def departure_mesh(chain, path, packet, origin, datum, length):
    bridge_name, _, bridge, _ = chain[2]
    _, _, departure, _ = chain[3]
    departure_s = measures(departure)
    grade = terminal_levels(mesh_levels(path, origin), bridge, departure, datum, length)
    samples = np.r_[0., departure_s[(departure_s > 0) & (departure_s < length)], np.linspace(.5, length, int(length * 2))]
    stations, y = grade_departure(*grade, np.unique(np.round(samples, 6)))
    points = np.column_stack((np.interp(stations, departure_s, departure[:, 0]),
                              np.interp(stations, departure_s, departure[:, 1])))
    width = np.interp(stations, [0., length - 12., length], [2.6, 2.6, 2.2])
    scoped = {key for key, _, _, _ in chain}
    for lane in packet['lanes']:
        if lane['kind'] not in ('bus-lane', 'traffic-lane') or any(f'-way-{key}-' in lane['id'] for key in scoped):
            continue
        line = (np.asarray(lane['localCenterline']) + origin)[:, [0, 2]]
        half_width = BUS_HALF_WIDTH if lane['kind'] == 'bus-lane' else 1.75
        if np.any((line.max(axis=0) + 5. < points.min(axis=0)) | (line.min(axis=0) - 5. > points.max(axis=0))):
            continue
        for station, point, half in zip(stations, points, width):
            if nearest(point, line)[0] < half + half_width + .05:
                raise ValueError(f'Departure plan overlaps {lane["id"]} at {station:.2f} m')
    plan = points - origin[[0, 2]]
    left, right = (np.asarray(builder.offset_polyline(plan, side)) for side in (-1., 1.))
    left, right = (plan + width[:, None] * (edge - plan) for edge in (left, right))
    # The retained span's terminal cross section follows the last bridge chord.
    v = bridge[-1] - bridge[-2]
    offset = np.asarray((-v[1], v[0])) * width[0] / np.linalg.norm(v)
    left[0], right[0] = plan[0] - offset, plan[0] + offset
    depth = np.clip(y - np.asarray([datum(point) for point in points]) - .025, 0., .72)
    meshes = defaultdict(builder.MeshBuilder)
    for i in range(len(stations) - 1):
        t = i + 1
        a, b = position_at_height(left[i], y[i]), position_at_height(right[i], y[i])
        c, d = position_at_height(right[t], y[t]), position_at_height(left[t], y[t])
        deck = (a, b, c, d)
        top_normal = np.cross(np.subtract(b, a), np.subtract(c, a))[1]
        if top_normal <= 0.:
            deck = deck[::-1]
        builder.add_clipped_bridge_face(meshes, 'bridge.deck', deck)
        underside = (position_at_height(left[i], y[i] - depth[i]), position_at_height(right[i], y[i] - depth[i]),
                    position_at_height(right[t], y[t] - depth[t]), position_at_height(left[t], y[t] - depth[t]))
        builder.add_clipped_bridge_face(meshes, 'road.separator', underside[::-1] if top_normal > 0. else underside)
        for p, q in ((a, d), (b, c)):
            floor_p, floor_q = (datum(np.asarray(v)[[0, 2]] + origin[[0, 2]]) - .02 for v in (p, q))
            if min(p[1] - floor_p, q[1] - floor_q) > .05:
                retaining = (position_at_height(p, floor_p), position_at_height(q, floor_q), q, p)
                builder.add_clipped_bridge_face(meshes, 'road.separator', retaining, two_sided=True)
            if min(p[1] - floor_p, q[1] - floor_q) > .45:
                ip = np.asarray(p)[[0, 2]] + .17 * (plan[i] - np.asarray(p)[[0, 2]]) / width[i]
                iq = np.asarray(q)[[0, 2]] + .17 * (plan[t] - np.asarray(q)[[0, 2]]) / width[t]
                outside_p, outside_q = position_at_height(p, p[1] + .92), position_at_height(q, q[1] + .92)
                inside_p, inside_q = position_at_height(ip, p[1] + .92), position_at_height(iq, q[1] + .92)
                for face in ((p, q, outside_q, outside_p),
                             (position_at_height(ip, p[1]), position_at_height(iq, q[1]), inside_q, inside_p),
                             (outside_p, outside_q, inside_q, inside_p)):
                    builder.add_clipped_bridge_face(meshes, 'road.curb', face, two_sided=True)
    legacy = defaultdict(builder.MeshBuilder)
    old_top = 6. + builder.stable_hash('bj_rb_' + bridge_name) * .03
    nose = plan[0] + 28. * v / np.linalg.norm(v)
    builder.add_sloped_bridge_ramp(legacy, plan[0], nose, 2.6, old_top, builder.ROAD_Y, footbridge=False)
    for mesh in legacy.values():
        mesh.drape_dem(origin[0], origin[2])
    profile = [[float(x), float(level), float(z)] for (x, z), level in zip(points, y)]
    return mesh_faces(meshes), mesh_faces(legacy), profile, stations


def position_at_height(point, y):
    return point[0], y, point[-1]


def mesh_faces(meshes):
    results = defaultdict(list)
    for mesh in meshes.values():
        for material, (points, normal, uv, index) in mesh.buckets.items():
            xyz = np.asarray(points).reshape(-1, 3)
            fields = np.column_stack((xyz, np.asarray(normal).reshape(-1, 3), np.asarray(uv).reshape(-1, 2)))
            results[material].extend(fields[np.asarray(index).reshape(-1, 3)])
    return results


def plan_area(faces):
    a, b, c = faces[:, :, :3].transpose(1, 0, 2)
    return abs(np.cross(b - a, c - a)[:, 1]) * .5


def replace_departure(path, output, old, new):
    doc, buffer = read_glb(path)
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    parts = doc['meshes'][node['mesh']]['primitives']
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}
    payload = bytearray(buffer)
    changed = defaultdict(int)
    overlay_delta = defaultdict(int)
    departure_plan = [face[:, :3] for face in new['bridge.deck']]
    departure_bounds = np.concatenate(departure_plan)[:, [0, 2]]
    low, high = departure_bounds.min(axis=0) - .02, departure_bounds.max(axis=0) + .02
    covered_surfaces = {'road.busway', 'road.busway.asphalt', 'road.marking', 'ground.grass'}
    for part in parts[:]:
        name = doc['materials'][part['material']]['name']
        if not old[name] and name not in covered_surfaces:
            continue
        vertices, index = mesh_arrays(doc, buffer, part, scale, origin)
        geometry = vertices[index]
        if old[name]:
            targets = np.asarray(old[name])[:, :, :3]
            retire, _ = remove_matches(geometry, targets)
            remove_coplanar_fragments(geometry, targets, retire, fascia=name != 'bridge.deck')
            if not retire.any():
                continue
            changed[name] += int(retire.sum())
            geometry = geometry[~retire]
        else:
            # This departure occupies a separated plan corridor. Retire only the
            # duplicate paving underneath it and grass protruding into the deck.
            cuts = [(face, name == 'ground.grass') for face in departure_plan]
            trimmed = clip_faces(geometry, cuts, 16., 40)
            if trimmed.shape == geometry.shape and np.array_equal(trimmed, geometry):
                continue
            if name == 'ground.grass':
                # Overlay clipping near the toe can leave sub-centimetre grass
                # splinters beside the paved strip. Drop only local fragments.
                centers = trimmed[:, :, [0, 2]].mean(axis=1)
                local = ((centers >= low) & (centers <= high)).all(axis=1)
                trimmed = trimmed[~(local & (plan_area(trimmed) < .001))]
            overlay_delta[name] += int(len(trimmed) - len(geometry))
            geometry = trimmed
        if len(geometry):
            append_geometry(doc, payload, part, geometry.reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)
    if changed['bridge.deck'] < 10:
        raise ValueError('The packed stock departure could not be identified by its source geometry')
    for name, faces in new.items():
        part = {'material': materials[name], 'mode': 4}
        append_geometry(doc, payload, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        parts.append(part)
    doc.setdefault('extras', {})['surveyedBuswayDeparture'] = True
    write_glb(output, doc, compact_views(doc, payload))
    triangle_count = sum(doc['accessors'][p['indices']]['count'] // 3 for p in parts)
    return dict(changed), dict(overlay_delta), len(parts), triangle_count


def packed_deck_provenance(path, origin, ways):
    """Attribute packed deck faces before measuring the two adjacent bridge strips."""
    doc, buffer = read_glb(path)
    pieces = []
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            if doc['materials'][primitive['material']]['name'] != 'bridge.deck':
                continue
            vertices, faces = mesh_arrays(doc, buffer, primitive, node['scale'], node['translation'])
            pieces.append(vertices[faces])
    packed = np.concatenate(pieces)
    surfaces = {}
    for osm_id, trace in ways.items():
        cells = defaultdict(builder.MeshBuilder)
        plan = list(map(tuple, trace - origin[[0, 2]]))
        builder.add_bridge_structure(cells, plan, is_footbridge=False, half_w=2.6,
                                     deck_y=6., seed_key='rb_' + osm_id)
        for cell in cells.values():
            cell.drape_dem(origin[0], origin[2])
        targets = np.asarray(mesh_faces(cells)['bridge.deck'])[:, :, :3]
        matched, source = remove_matches(packed, targets)
        fragments = remove_coplanar_fragments(packed, targets, matched)
        if not len(source):
            raise ValueError(f'No packed deck triangles match archived bridge {osm_id}')
        mesh = SurfaceIndex()
        mesh.add(packed[matched, :, :3] + origin)
        mesh.finalize()
        surfaces[osm_id] = (mesh, {'sourceFaces': len(targets), 'exactMatches': len(source),
                                   'clippedPackedFragments': fragments})
    return surfaces


def measured_deck_width(index, trace, station):
    s = measures(trace)
    center = at(s, trace, station)
    tangent = at(s, trace, station + .01) - at(s, trace, station - .01)
    normal = np.asarray((-tangent[1], tangent[0])) / np.linalg.norm(tangent)
    occupied = [float(off) for off in np.arange(-3., 3.001, .005) if len(index.heights(center + off * normal))]
    if not occupied:
        raise ValueError(f'No source-attributed packed deck at station {station:.2f} m')
    return {'width': max(occupied) - min(occupied), 'lateralBounds': [min(occupied), max(occupied)]}

def design_northern_approach(chain, datum, indices, parallel, lower, tie_back):
    """Test a reprofiled north entrance and measure its available lateral envelope."""
    _, bridge_refs, bridge, tags = chain[2]
    path_s = measures(bridge)
    lower_s = measures(lower)
    parallel_s = measures(parallel)
    if not 30. < tie_back < path_s[-1] - 2.:
        raise ValueError('The retained deck tie must lie inside the mapped bridge')
    deck = indices['bridge.deck', 1]
    roads = [indices[material, 1] for material in ('road.busway', 'road.busway.asphalt')]

    def level_at(station, source):
        xz = at(path_s, bridge, station)
        ground = datum(xz)
        if source == 'deck':
            value = at_positive_deck(deck, xz, ground)
        else:
            y = np.concatenate([surface.heights(xz) for surface in roads])
            value = min(y[abs(y-ground) < .35], default=None)
        if value is None:
            raise ValueError(f'No measured {source} at bridge station {station:.2f} m')
        return float(value)

    width, buffer, depth = 2.2, .05, .72
    opposing_half_width = 2.6
    first = None
    for s in np.arange(0., tie_back - 36., .25):
        xz = at(path_s, bridge, s)
        lower_gap = nearest(xz, lower)[0]
        parallel_gap = nearest(xz, parallel)[0]
        if (lower_gap >= width + BUS_HALF_WIDTH + buffer
                and parallel_gap >= BUS_HALF_WIDTH + opposing_half_width + buffer):
            first = float(s)
            break
    if first is None:
        raise ValueError('The entrance never clears the active lower bus lane before the deck tie')
    travel = np.r_[np.arange(0., tie_back - first, .25), tie_back - first]
    a, b = level_at(first, 'pavement'), level_at(tie_back, 'deck')
    ga = (level_at(first + 1., 'pavement') - level_at(first - 1., 'pavement')) / 2.
    gb = (level_at(tie_back + 1., 'deck') - level_at(tie_back - 1., 'deck')) / 2.
    stations, elevations = grade_departure(a, b, ga, gb, travel)
    candidates = []
    for from_start, y in zip(stations, elevations):
        s = from_start + first
        xz = at(path_s, bridge, s)
        tangent = at(path_s, bridge, s + .01) - at(path_s, bridge, s - .01)
        lateral = np.asarray((-tangent[1], tangent[0])) / np.linalg.norm(tangent)
        p_distance, p_station = nearest(xz, parallel)
        p_side = (at(parallel_s, parallel, p_station) - xz) @ lateral
        q_distance, q_station = nearest(xz, lower)
        lower_xz = at(lower_s, lower, q_station)
        q_side = (lower_xz - xz) @ lateral
        low_y = np.concatenate([surface.heights(lower_xz) for surface in roads])
        low_y = low_y[abs(low_y - datum(lower_xz)) < .55]
        if not len(low_y) or p_side * q_side >= 0.:
            raise ValueError(f'The paired opposing and lower lane envelopes require review at {s:.2f} m')
        clearance = float(y - depth - max(low_y))
        opposing_limit = p_distance - opposing_half_width - buffer
        lower_limit = q_distance - BUS_HALF_WIDTH - buffer if clearance < 4.5 else None
        constrained_width = opposing_limit + lower_limit if lower_limit is not None else None
        effective_width = min(width, opposing_limit) + (width if lower_limit is None else min(width, lower_limit))
        candidates.append({'station': float(s), 'xz': xz.tolist(), 'deckY': float(y),
                           'opposingLimit': float(opposing_limit), 'lowerLimit': lower_limit,
                           'modeledEnvelopeWidth': float(effective_width), 'boundedWidth': constrained_width,
                           'clearanceAboveLowerRoad': clearance})
    bounded = [row for row in candidates if row['boundedWidth'] is not None]
    narrowest = min(bounded, key=lambda row: row['boundedWidth']) if bounded else None
    required = int(tags.get('lanes', 1)) * BUS_HALF_WIDTH * 2
    return {'entryNode': bridge_refs[0], 'elevatedStartMetres': first, 'tieBackMetres': tie_back,
            'gradeMax': float(np.max(np.abs(np.diff(elevations) / np.diff(stations)))),
            'constrainedCrossSection': narrowest, 'oneLaneModeledWidth': min(row['modeledEnvelopeWidth'] for row in candidates),
            'osmLanes': int(tags.get('lanes', 1)), 'requiredLaneWidth': required,
            'opposingPackedHalfWidth': opposing_half_width, 'lowerLaneHalfWidth': BUS_HALF_WIDTH,
            'fitsMappedLaneCount': narrowest is None or narrowest['boundedWidth'] >= required,
            'profilesAndEnvelopes': candidates}

def run(survey, relation, ways, base, tile, departure_stage=None, northern_design=None):
    if len(ways) != 4:
        raise ValueError('Select the feeder, approach, elevated way and departure in route order')
    frame = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())['frame']
    archive = ElementTree.parse(survey).getroot()
    chain = way_chain(archive, relation, ways, frame)
    if [section[3].get('bridge', 'no') for section in chain] != ['no', 'no', 'yes', 'no']:
        raise ValueError('A single elevated way with at-grade approaches is required')
    assets = base / ASSETS
    manifest = json.loads((assets / 'index.json').read_bytes())
    packet = json.loads((assets / f'{tile}.json').read_bytes())
    mesh = assets / f'{tile}.glb.gz'
    size = manifest['tileSize']
    ox, oz = tile_origin(tile, size)
    origin = np.asarray((ox, 0., oz))
    route = route_window(chain, (ox, oz), size)
    indices = mesh_levels(mesh, origin)
    records = profile_records(route, np.asarray(manifest['route']), indices, packet, tile, size, manifest['groundStep'])
    report = {'relation': relation, 'ways': ways, 'tile': tile, 'sourceSHA256': sha256(survey.read_bytes()).hexdigest(),
              'packedMeshSHA256': sha256(mesh.read_bytes()).hexdigest(), 'guide': records,
              'fixedMouthConflicts': fixed_mouth_conflicts(chain, records, packet, origin)}
    if northern_design:
        parallel_way, tie_back = northern_design
        coordinates = {row.get('id'): (float(row.get('lon')), float(row.get('lat'))) for row in archive.findall('node')}
        member = archive.find(f'./way[@id="{parallel_way}"]')
        if member is None or not report['fixedMouthConflicts']:
            raise ValueError('Northern design needs an archived opposing bridge and an identified lower branch')
        parallel = np.asarray([world_xz(coordinates[ref.get('ref')], frame) for ref in member.findall('nd')])
        lower_id = report['fixedMouthConflicts'][0]['lowerLane']
        lower = next(lane for lane in packet['lanes'] if lane['id'] == lower_id)
        lower_plan = np.asarray(lower['localCenterline'])[:, [0, 2]] + origin[[0, 2]]

        def ground(point):
            return ground_at({tile: packet}, size, manifest['groundStep'], *point)

        design = design_northern_approach(chain, ground, indices, parallel, lower_plan, tie_back)
        bridge_id, _, bridge, _ = chain[2]
        builder.DEM = builder.DEMSampler(builder.DEM_PATH)
        measured = packed_deck_provenance(mesh, origin, {bridge_id: bridge, parallel_way: parallel})
        samples = [design['elevatedStartMetres'], tie_back]
        if design['constrainedCrossSection'] is not None:
            samples.append(design['constrainedCrossSection']['station'])
        rows = []
        for station in sorted(samples):
            center = at(measures(bridge), bridge, station)
            distance, opposing_station = nearest(center, parallel)
            rows.append({'station': station, 'centerSpacing': distance,
                         'bridge': measured_deck_width(measured[bridge_id][0], bridge, station),
                         'opposing': measured_deck_width(measured[parallel_way][0], parallel, opposing_station)})
        report['northernDesign'] = design
        design.update(opposingWay=parallel_way, lowerLane=lower_id, packedCrossSections=rows,
                      attributedFaces={key: evidence for key, (_, evidence) in measured.items()})
    if departure_stage:
        stage_departure(departure_stage, base, tile, chain, packet, manifest, origin, mesh, report)
    return report


def stage_departure(stage, base, tile, chain, packet, manifest, origin, mesh, report):
    stage, base = stage.resolve(), base.resolve()
    if stage.exists() or base in stage.parents:
        raise ValueError('Use a new preview directory outside the frozen base')
    builder.DEM = builder.DEMSampler(builder.DEM_PATH)
    size, step = manifest['tileSize'], manifest['groundStep']

    def local_ground(point):
        return ground_at({tile: packet}, size, step, *point)

    proposed, retired, profile, stations = departure_mesh(chain, mesh, packet, origin, local_ground, 110.)
    game = stage / 'game'
    game.mkdir(parents=True)
    stage_paths(base, game, {tile})
    matches, overlay_delta, draws, triangles = replace_departure(mesh, game / ASSETS / mesh.name, retired, proposed)
    manifest['tiles'][tile].update(draws=draws, triangles=triangles)
    write_json(game / ASSETS / 'index.json', manifest)
    write_json(game / ASSETS / f'{tile}.json', packet)
    report['departureGeometryOnly'] = {'path': str(game), 'stockFacesRemoved': matches, 'overlayTriangleDelta': overlay_delta,
                                      'profile': profile,
                                      'maxGrade': float(np.max(np.abs(np.diff(np.asarray(profile)[:, 1]) / np.diff(stations))))}



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--relation', required=True)
    parser.add_argument('--way', action='append', required=True)
    parser.add_argument('--base-game', type=Path, required=True)
    parser.add_argument('--tile', required=True)
    parser.add_argument('--departure-stage', type=Path, help='Stage the independent departure geometry for review')
    parser.add_argument('--parallel-way', help='Archived opposing elevated way to use for northern width checks')
    parser.add_argument('--tie-back-metres', type=float, help='Bridge station where the reprofile rejoins the packed span')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if bool(args.parallel_way) != (args.tie_back_metres is not None):
        parser.error("--parallel-way and --tie-back-metres must be supplied together")
    northern = (args.parallel_way, args.tie_back_metres) if args.parallel_way else None
    report = run(args.survey, args.relation, args.way, args.base_game, args.tile, args.departure_stage, northern)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'{len(report["guide"])} archived guide samples, {len(report["fixedMouthConflicts"])} fixed-mouth conflicts')


if __name__ == '__main__':
    main()
