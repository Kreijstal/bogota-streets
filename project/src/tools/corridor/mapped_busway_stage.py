"""Assemble the measured, single-exported-lane S46 crossing in a preview game."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree

from mapped_busway_crossing import (
    ASSETS, BUS_HALF_WIDTH, ROOT, at, builder, mesh_faces, mesh_levels, measures, nearest,
    packed_deck_provenance, plan_area, position_at_height, way_chain,
)
from calle92_supports import pieces
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, tile_origin, world_xz, write_glb, write_json
from preview_bridge_profiles import remove_coplanar_fragments, remove_matches, stage_paths
from roadside_fixtures import read_glb
from route_grade import ground_at
from terrain_relief import clip_faces


PLAN = [0, 2]
DEPTH = .72


def alignment_frame(path, stations, station):
    point = at(stations, path, station)
    tangent = at(stations, path, station + .01) - at(stations, path, station - .01)
    tangent /= np.linalg.norm(tangent)
    return point, tangent, np.asarray((-tangent[1], tangent[0]))


def replace_halfspace(face, point, tangent):
    """Keep the old face beyond the tie plane and retain interpolated attributes."""
    distances = (face[:, PLAN] - point) @ tangent
    polygon = []
    for i, j in ((2, 0), (0, 1), (1, 2)):
        a, b = face[i], face[j]
        da, db = distances[i], distances[j]
        if (da >= 0.) != (db >= 0.):
            polygon.append(a + da / (da - db) * (b - a))
        if db >= 0.:
            polygon.append(b)
    return [[polygon[0], a, b] for a, b in zip(polygon[1:], polygon[2:])]


def stock_shell(name, path, origin, *, entrance=False):
    mesh = defaultdict(builder.MeshBuilder)
    builder.add_bridge_structure(mesh, list(map(tuple, path - origin[PLAN])), False, 2.6, 6.,
                                 'rb_' + name, free_start=entrance)
    for batch in mesh.values():
        batch.drape_dem(origin[0], origin[2])
    return mesh_faces(mesh)


def remove_quantized_fragments(faces, targets, retire):
    """Recognize thin tessellation pieces whose packed normal can rotate when rounded."""
    points = faces[:, :, :3]
    centroids = targets.mean(axis=1)
    reach = np.linalg.norm(targets - centroids[:, None], axis=2).max()
    search = cKDTree(centroids)
    mask = np.all((points.min(axis=1) >= targets.min(axis=(0, 1)) - .02)
                  & (points.max(axis=1) <= targets.max(axis=(0, 1)) + .02), axis=1)
    a, b, c = targets.transpose(1, 0, 2)
    u, v = b - a, c - a
    uu, vv, uv = (u * u).sum(axis=1), (v * v).sum(axis=1), (u * v).sum(axis=1)
    denom = uu * vv - uv * uv
    good = denom > 1e-10
    normals = np.cross(u, v) / np.sqrt(np.where(good, denom, 1.))[:, None]
    count = 0
    for i in np.flatnonzero(mask & ~retire):
        samples = np.vstack((points[i], points[i].mean(axis=0)))
        candidates = np.asarray(search.query_ball_point(samples[-1], reach + .02), dtype=int)
        candidates = candidates[good[candidates]]
        if not len(candidates):
            continue
        delta = samples[:, None] - a[candidates]
        pu = (delta * u[candidates]).sum(axis=2)
        pv = (delta * v[candidates]).sum(axis=2)
        radial = np.abs((delta * normals[candidates]).sum(axis=2))
        x = (vv[candidates] * pu - uv[candidates] * pv) / denom[candidates]
        y = (uu[candidates] * pv - uv[candidates] * pu) / denom[candidates]
        # Barycentric signed distances to all three edges are independent of triangle size.
        edge_tol = .014 * np.column_stack((np.sqrt(vv[candidates]), np.sqrt(uu[candidates]),
                                          np.linalg.norm(v[candidates] - u[candidates], axis=1)))
        edge_tol /= np.sqrt(denom[candidates])[:, None]
        covers = ((radial <= .013) & (x >= -edge_tol[:, 0]) & (y >= -edge_tol[:, 1])
                  & (1. - x - y >= -edge_tol[:, 2]))
        if covers.any(axis=1).all():
            retire[i] = True
            count += 1
    return count



def match_shell(geometry, faces, *, fascia=False):
    if not faces:
        return np.zeros(len(geometry), dtype=bool)
    targets = np.asarray(faces)[:, :, :3]
    low, high = targets.min(axis=(0, 1)) - .16, targets.max(axis=(0, 1)) + .16
    corners = geometry[:, :, :3]
    nearby = ((corners.max(axis=1) >= low) & (corners.min(axis=1) <= high)).all(axis=1)
    selected = geometry[nearby]
    counts, _ = remove_matches(selected, targets)
    remove_coplanar_fragments(selected, targets, counts, fascia=fascia)
    if fascia:
        remove_quantized_fragments(selected, targets, counts)
    matched = nearby.copy()
    matched[nearby] = counts
    return matched


def top_at(surface, point, expected):
    levels = surface.heights(point)
    if not len(levels):
        raise ValueError(f'No measured pavement at {point}')
    return float(min(levels, key=lambda value: abs(value - expected)))


def north_mesh(report, trace, origin, ground, deck, road):
    rows = report['profilesAndEnvelopes']
    s = np.asarray([row['station'] for row in rows])
    profile = np.asarray([[*row['xz'], row['deckY']] for row in rows])
    stations = measures(trace)
    frames = [alignment_frame(trace, stations, value) for value in s]
    # The opposing bridge lies on the negative side of the S46 route direction.
    left = np.asarray([min(2.2, row['opposingLimit']) for row in rows])
    right = np.asarray([min(2.2, row['lowerLimit']) if row['lowerLimit'] is not None else 2.2 for row in rows])
    packed = report['packedCrossSections'][-1]['bridge']['lateralBounds']
    ease = np.maximum(0., 1. - (s[-1] - s) / 3.)
    left = left * (1. - ease) + abs(packed[0]) * ease
    right = right * (1. - ease) + packed[1] * ease
    if min(left.min(), right.min()) < BUS_HALF_WIDTH + .10:
        raise ValueError('The packed lane and its edge clearance do not fit the northern section')
    # Keep the measured crossfall at the ground and deck joins.
    slopes = []
    for i, index in ((0, road), (-1, deck)):
        p, _, normal = frames[i]
        slopes.append((top_at(index, p + normal * 1.5, profile[i, 2])
                       - top_at(index, p - normal * 1.5, profile[i, 2])) / 3.)
    fall = np.interp(s, [s[0], s[0] + 8., s[-1] - 14., s[-1]], [slopes[0], 0., 0., slopes[1]])
    offset = origin[PLAN]
    edges = [[], []]
    for k, (p, _, normal) in enumerate(frames):
        for side, width, store in ((-1, left[k], edges[0]), (1, right[k], edges[1])):
            xz = p + side * width * normal
            y = profile[k, 2] + side * width * fall[k]
            if k in (0, len(frames) - 1):
                index = road if k == 0 else deck
                sample = p + side * min(width - .012, 2.07) * normal
                y = top_at(index, sample, y) + side * (width - min(width - .012, 2.07)) * fall[k]
            store.append(position_at_height(xz - offset, y))
    meshes = defaultdict(builder.MeshBuilder)
    pavement = []
    for i in range(len(s) - 1):
        l, r, r1, l1 = edges[0][i], edges[1][i], edges[1][i + 1], edges[0][i + 1]
        top = (l, r, r1, l1)
        builder.add_clipped_bridge_face(meshes, 'bridge.deck', top)
        floors = [ground(np.asarray(p)[PLAN] + offset) - .02 for p in top]
        underside = tuple(position_at_height(p, max(y, p[1] - DEPTH)) for p, y in zip(top, floors))
        builder.add_clipped_bridge_face(meshes, 'road.separator', underside[::-1])
        # Clip only the retired lower lane's center strip. Shoulder pavement of
        # the neighboring lower and opposing branches remains source geometry.
        centers = [frames[i][0] - offset, frames[i + 1][0] - offset]
        clipped = [position_at_height(c + .88 * (np.asarray(p)[PLAN] - c), p[1])
                   for c, p in zip((centers[0], centers[0], centers[1], centers[1]), top)]
        pavement.extend(np.asarray(clipped)[[0, a, b]] for a, b in ((1, 2), (2, 3)))
        for side, (p, q, floor_p, floor_q) in enumerate(((l, l1, floors[0], floors[3]), (r, r1, floors[1], floors[2]))):
            if min(p[1] - floor_p, q[1] - floor_q) < .055:
                continue
            # The right retaining face remains inside the clear planar envelope
            # even where the deck can overhang the lower road at full headroom.
            width = left if side == 0 else right
            inset = .20 if side == 1 and s[i] > 110. else 0.
            pi = np.asarray(p)[PLAN] + inset * (centers[0] - np.asarray(p)[PLAN]) / width[i]
            qi = np.asarray(q)[PLAN] + inset * (centers[1] - np.asarray(q)[PLAN]) / width[i + 1]
            builder.add_clipped_bridge_face(meshes, 'road.separator', (
                position_at_height(pi, floor_p), position_at_height(qi, floor_q),
                position_at_height(qi, q[1]), position_at_height(pi, p[1])), two_sided=True)
            if min(p[1] - floor_p, q[1] - floor_q) < .45:
                continue
            pi = np.asarray(p)[PLAN] + .15 * (centers[0] - np.asarray(p)[PLAN]) / width[i]
            qi = np.asarray(q)[PLAN] + .15 * (centers[1] - np.asarray(q)[PLAN]) / width[i+1]
            pp, qp = position_at_height(p, p[1] + .95), position_at_height(q, q[1] + .95)
            ip, iq = position_at_height(pi, p[1] + .95), position_at_height(qi, q[1] + .95)
            for face in ((p, q, qp, pp), (position_at_height(pi, p[1]), position_at_height(qi, q[1]), iq, ip),
                         (pp, qp, iq, ip)):
                builder.add_clipped_bridge_face(meshes, 'road.curb', face, two_sided=True)
    return mesh_faces(meshes), pavement, np.column_stack((profile[:, 0], profile[:, 2], profile[:, 1]))


def owned_supports(doc, packet, trace, parallel, origin, tie):
    layout = doc.get('extras', {}).get('interchangeBridgeSupports', ())
    owned = []
    for group in layout:
        original = np.asarray(group['oldXZ']) + origin[PLAN]
        at_source = [nearest(point, trace) for point in original]
        if all(gap < .35 and station < tie - 1. and nearest(point, parallel)[0] > 3.2
               for (gap, station), point in zip(at_source, original)):
            owned.extend(group['piers'])
    return [body for body in packet['physics'] if body['id'] in owned]


def support_removals(vertices, faces, owned, material):
    bounds = (np.array([386., 85.]), np.array([477., 284.]))
    if material == 'road.separator':
        component, lows, highs, spans, inside = pieces(vertices, faces, bounds)
        centers = (lows + np.where(np.isfinite(lows), highs, 0.)) / 2.
        columns = inside & ((spans[:, PLAN] > .55) & (spans[:, PLAN] < 2.05)).all(axis=1) & (spans[:, 1] > 1.)
        matches = np.zeros(len(centers), dtype=bool)
        for body in owned:
            center = np.asarray(body['localCenter'])
            top = center[1] + body['halfExtents'][1]
            matches |= columns & (np.linalg.norm(centers[:, PLAN] - center[PLAN], axis=1) < .19) & (abs(highs[:, 1] - top) < .19)
        return matches[component]
    if material == 'road.curb':
        component, lows, highs, spans, inside = pieces(vertices, faces, bounds)
        caps = inside & ((spans[:, PLAN] > .55) & (spans[:, PLAN] < 40.)).all(axis=1)
        caps &= (.24 < spans[:, 1]) & (spans[:, 1] < 1.8)
        matches = np.zeros(len(lows), dtype=bool)
        for body in owned:
            center = np.asarray(body['localCenter'])
            top = center[1] + body['halfExtents'][1]
            seating_tolerance = .34 if body['id'] == 'interchange-pier-3_-8-56' else .19
            matches |= (caps & (abs(lows[:, 1] - top) < seating_tolerance)
                        & ((lows[:, PLAN] - .8 <= center[PLAN]) & (highs[:, PLAN] + .8 >= center[PLAN])).all(axis=1))
        return matches[component]
    return np.zeros(len(faces), dtype=bool)


def replay_north(source, output, old, neighboring, additions, paving, bodies, tie, forward):
    doc, buffer = read_glb(source)
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    parts = doc['meshes'][node['mesh']]['primitives']
    material_ids = {row['name']: i for i, row in enumerate(doc['materials'])}
    data = bytearray(buffer)
    counts = defaultdict(int)
    draped = {'road.busway', 'road.busway.asphalt', 'road.busway.pavers', 'road.marking', 'ground.grass'}
    for part in parts[:]:
        name = doc['materials'][part['material']]['name']
        if not old[name] and name not in draped:
            continue
        vertices, ids = mesh_arrays(doc, buffer, part, scale, origin)
        geometry = vertices[ids]
        protected = match_shell(geometry, neighboring[name], fascia=name != 'bridge.deck')
        matched = match_shell(geometry, old[name], fascia=name != 'bridge.deck')
        inside = ((geometry[:, :, PLAN] - tie) @ forward).min(axis=1) < 0.
        retire = matched & inside & ~protected
        support_faces = support_removals(vertices, ids, bodies, name) & ~protected
        changed = retire | support_faces
        if changed.any():
            remnants = [r for f in geometry[retire & ~support_faces] for r in replace_halfspace(f, tie, forward)]
            counts[name] += int(changed.sum())
            geometry = np.concatenate((geometry[~changed], np.asarray(remnants).reshape(-1, 3, 8)))
        if name in draped:
            trimmed = clip_faces(geometry, [(face, name == 'ground.grass') for face in paving], 16., 40)
            if trimmed.shape == geometry.shape and np.array_equal(trimmed, geometry):
                if not changed.any():
                    continue
            else:
                geometry = trimmed
        elif not changed.any():
            continue
        if len(geometry):
            append_geometry(doc, data, part, geometry.reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)
    if counts['bridge.deck'] < 10:
        raise ValueError('No verified stock ramp and deck triangles could be retired')
    for name, faces in additions.items():
        part = {'material': material_ids[name], 'mode': 4}
        append_geometry(doc, data, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        parts.append(part)
    metadata = doc.setdefault('extras', {})
    metadata['surveyedBuswayNorthernAscent'] = True
    metadata['retiredBuswaySupports'] = sorted(body['id'] for body in bodies)
    write_glb(output, doc, compact_views(doc, data))
    triangles = sum(doc['accessors'][p['indices']]['count'] // 3 for p in parts)
    return dict(counts), triangles, len(parts)


def road_surface(mesh, origin):
    from roadside_fixtures import SurfaceIndex, read_surfaces

    surface = SurfaceIndex()
    paved = ('road.busway', 'road.busway.asphalt', 'road.busway.pavers')
    read_surfaces(mesh, origin, dict.fromkeys(paved, surface))
    surface.finalize()
    return surface


def splice_guide(manifest, report):
    records = report['guide']
    first, _, _, last = report['ways']
    end_departure = 110.
    starts = [i for i, row in enumerate(records) if row['way'] == first]
    ends = [i for i, row in enumerate(records) if row['way'] == last and row['wayMetres'] > end_departure + 12.]
    if not starts or not ends:
        raise ValueError('The archived guide does not cover the complete repaired tile section')
    a = min(starts, key=lambda i: records[i]['oldGuideLateralMetres'])
    b = min(ends, key=lambda i: records[i]['oldGuideLateralMetres'])
    if max(records[a]['oldGuideLateralMetres'], records[b]['oldGuideLateralMetres']) > .42:
        raise ValueError('The archived and installed bus guides lack a common paved splice')
    route = np.asarray(manifest['route'])
    tally = measures(route)
    before = tally < records[a]['oldGuideMetres'] - .7
    after = tally > records[b]['oldGuideMetres'] + .7
    trace = np.asarray([row['xz'] for row in records[a:b + 1]])
    joins = [float(np.linalg.norm(route[before][-1] - trace[0])), float(np.linalg.norm(trace[-1] - route[after][0]))]
    if max(joins) > 6.:
        raise ValueError('The guide splice exceeds the spacing of the installed path')
    manifest['route'] = np.vstack((route[before], trace, route[after])).tolist()
    return {'archiveSamples': len(trace), 'joins': joins, 'oldChainage': [records[a]['oldGuideMetres'], records[b]['oldGuideMetres']]}


def apply_lane_profile(packet, tile, chain, origin, rail, north, south, ground):
    keys = [f'lane-{tile}-tm-way-{name}-0' for name, _, _, _ in chain]
    lanes = {lane['id']: lane for lane in packet['lanes']}
    _, _, bridge, departure = chain
    lead = lanes[keys[1]]
    prior = lead['localCenterline'][-1]
    old_departure = lanes[keys[3]]['localCenterline']
    mesh_deck = mesh_levels(rail, origin)['bridge.deck', 1]
    paved = road_surface(rail, origin)
    center = bridge[2]
    span = measures(center)
    rise = measures(north[:, PLAN])
    start = nearest(north[0, PLAN], center)[1]
    tie = nearest(north[-1, PLAN], center)[1]
    deck_s = np.unique(np.r_[span, np.arange(0., span[-1], 1.), start, tie, span[-1]])
    deck_center = []
    for s in deck_s:
        p = at(span, center, s)
        if s < start:
            y = top_at(paved, p, ground(p))
        elif s <= tie:
            y = float(np.interp(s - start, rise, north[:, 1]))
        else:
            y = top_at(mesh_deck, p, ground(p) + 5.82)
        deck_center.append([float(p[0] - origin[0]), y, float(p[1] - origin[2])])
    # The incoming lane is still the measured at-grade approach and uses the
    # same point at the northern OSM node as the updated first bridge segment.
    if np.linalg.norm(np.asarray(prior)[PLAN] - np.asarray(deck_center[0])[PLAN]) > .02:
        raise ValueError('The native bus approach does not reach the mapped north bridge node')
    lead['localCenterline'][-1] = deck_center[0]
    if lanes[keys[2]]['ports'] != [None, None]:
        raise ValueError('The bridge path crosses a seam outside the one-tile crossing')
    lanes[keys[2]]['localCenterline'] = deck_center
    departure_start = np.asarray(south) - origin
    if np.linalg.norm(departure_start[0] - np.asarray(deck_center[-1])) > .025:
        raise ValueError('The retained span and the regraded departure differ at their mouth')
    departure_start[0] = deck_center[-1]
    previous = np.asarray(old_departure)
    departure_s = measures(departure[2])
    end_s = nearest(departure_start[-1, PLAN] + origin[PLAN], departure[2])[1]
    old_s = [nearest(point[PLAN] + origin[PLAN], departure[2])[1] for point in previous]
    tail = previous[np.asarray(old_s) > end_s + .05]
    if not len(tail) or np.linalg.norm(tail[-1] - previous[-1]) > .001:
        raise ValueError('The updated departure would move its original tile port')
    lanes[keys[3]]['localCenterline'] = np.vstack((departure_start, tail)).tolist()
    scoped = keys[1:]
    return {'regraded': scoped, 'archiveGradeKnots': len(deck_center), 'northTieMetres': float(tie)}


def component_ranges(doc, data, name):
    node = doc['nodes'][0]
    result = []
    for primitive in doc['meshes'][node['mesh']]['primitives']:
        if doc['materials'][primitive['material']]['name'] != name:
            continue
        vertices, ids = mesh_arrays(doc, data, primitive, node['scale'], node['translation'])
        extent = (np.array([386., 85.]), np.array([477., 284.]))
        labels, low, high, spans, box = pieces(vertices, ids, extent)
        result.append((primitive, vertices[ids], labels, low, high, spans, box))
    return result


def packed_cap(batches, bodies):
    feet = np.asarray([body['localCenter'] for body in bodies])
    tops = feet[:, 1] + [body['halfExtents'][1] for body in bodies]
    hits = []
    for part, geometry, labels, low, high, spans, box in batches:
        fits = box & (spans[:, 1] > .25) & (spans[:, 1] < 1.65)
        for foot, top in zip(feet, tops):
            fits &= ((low[:, PLAN] - .8 <= foot[PLAN]) & (high[:, PLAN] + .8 >= foot[PLAN])).all(axis=1)
            fits &= abs(low[:, 1] - top) < .24
        hits.extend((part, geometry, labels == i) for i in np.flatnonzero(fits))
    if len(hits) != 1:
        raise ValueError(f'Could not prove a unique cap under {bodies[0]["id"]}')
    return hits[0]


def end_cover(faces, origin, normal):
    from scipy.spatial import ConvexHull

    tangent = np.asarray((-normal[1], normal[0]))
    xyz = np.asarray(faces)[:, :, :3].reshape(-1, 3)
    xyz = xyz[abs((xyz[:, PLAN] - origin) @ normal) < .00001]
    local = np.column_stack(((xyz[:, PLAN] - origin) @ tangent, xyz[:, 1]))
    perimeter = xyz[ConvexHull(local).vertices]
    mesh = builder.MeshBuilder()
    for a, b in zip(perimeter[1:], perimeter[2:]):
        mesh.add_tri('road.curb', perimeter[0], a, b)
        mesh.add_tri('road.curb', perimeter[0], b, a)
    return np.asarray(mesh_faces({0: mesh})['road.curb'])


def recess_cap(faces, bearing, axis, low, high, soffit, *, additional=()):
    """Follow the existing top plane while changing the local underside over the bus."""
    xyz = faces[:, :, :3].reshape(-1, 3)
    basis = np.c_[xyz[:, PLAN] - bearing, np.ones(len(xyz))]
    middle = (xyz[:, 1].min() + xyz[:, 1].max()) / 2.
    upper = np.linalg.lstsq(basis[xyz[:, 1] > middle], xyz[xyz[:, 1] > middle, 1], rcond=None)[0]
    lower = np.linalg.lstsq(basis[xyz[:, 1] < middle], xyz[xyz[:, 1] < middle, 1], rcond=None)[0]
    recesses = [(low, high, soffit, 1.), *additional]
    stops = sorted({station for a, b, _, taper in recesses for station in (a - taper, a, b, b + taper)})
    cut = [stops[0] - 50., *stops, stops[-1] + 50.]
    output = []
    for a, b in zip(cut, cut[1:]):
        start, end = bearing + a * axis, bearing + b * axis
        for face in faces:
            for left in replace_halfspace(face, start, axis):
                output.extend(replace_halfspace(np.asarray(left), end, -axis))
    output = np.asarray(output)
    flat = output.reshape(-1, 8)
    coords = flat[:, PLAN] - bearing
    base = np.c_[coords, np.ones(len(coords))]
    top, bottom = base @ upper, base @ lower
    across = coords @ axis
    rise = np.maximum.reduce([
        np.interp(across, (a - taper, a, b, b + taper), (0., 1., 1., 0.)) * np.maximum(0., floor - bottom)
        for a, b, floor, taper in recesses
    ])
    depth = top - bottom
    if np.min(depth - rise) < .50:
        raise ValueError('The measured B46 cap cannot retain a half-metre web under the clearance recess')
    flat[:, 1] += rise * np.clip((top - flat[:, 1]) / depth, 0., 1.)
    u, v = output[:, 1, :3] - output[:, 0, :3], output[:, 2, :3] - output[:, 0, :3]
    normal = np.cross(u, v)
    length = np.linalg.norm(normal, axis=1)
    output = output[length > 1e-8]
    output[:, :, 3:6] = normal[length > 1e-8, None, :] / length[length > 1e-8, None, None]
    return output


def lower_bus_recess(cap, bearing, axis, lane, surfaces, shafts):
    points = np.asarray(lane['localCenterline'])
    distance = measures(points[:, PLAN])
    _, middle = nearest(bearing, points[:, PLAN])
    tangent = np.asarray((-axis[1], axis[0]))
    section = (cap[:, :, PLAN] - bearing) @ tangent
    lowest, highest = section.min() - .04, section.max() + .04
    stations, pavement = [], []
    for location in np.arange(max(0., middle - 8.), min(distance[-1] - .02, middle + 8.), .05):
        center = at(distance, points, location)
        forward = (at(distance, points, location + .02) - center)[PLAN]
        normal = np.asarray((-forward[1], forward[0])) / np.linalg.norm(forward)
        for offset in np.linspace(-BUS_HALF_WIDTH, BUS_HALF_WIDTH, 21):
            sample = center[PLAN] + offset * normal
            if lowest <= (sample - bearing) @ tangent <= highest:
                heights = [y for surface in surfaces for y in surface.heights(sample) if abs(y - center[1]) < .55]
                if heights:
                    pavement.append(max(heights))
                    stations.append((sample - bearing) @ axis)
    if not stations:
        raise ValueError('The retained B46 cap has no observed lower busway crossing')
    start, end, taper = min(stations) - .08, max(stations) + .08, .50
    for shaft in shafts:
        position = (np.asarray(shaft['localCenter'])[PLAN] - bearing) @ axis
        radius = max(shaft['halfExtents'][::2])
        if position + radius > start - taper and position - radius < end + taper:
            raise ValueError('The lower lane clearance taper would interfere with a B46 shaft seat')
    return start, end, max(pavement) + 4.54, taper


def refit_b46_caps(mesh, packet, origin, ground, north):
    """Refit two packed cap extensions that cross the measured S46 ascent."""
    from bridge_interchange_layouts import PAVEMENT, placed_footing
    from bridge_lane_supports import TravelPaths, building_bounds
    from roadside_fixtures import SurfaceIndex, read_surfaces

    doc, buffer = read_glb(mesh)
    node = doc['nodes'][0]
    scale, translation = np.asarray(node['scale']), np.asarray(node['translation'])
    caps = component_ranges(doc, buffer, 'road.curb')
    shafts = component_ranges(doc, buffer, 'road.separator')
    physics = {row['id']: row for row in packet['physics']}
    data = bytearray(buffer)
    modifications = {}
    result = []
    surfaces = {name: SurfaceIndex() for name in (*PAVEMENT, 'road.busway.asphalt', 'road.busway.pavers',
                                                 'ground.pavement', 'station.glass', 'bridge.deck')}
    read_surfaces(mesh, (0., 0., 0.), surfaces)
    for index in surfaces.values():
        index.finalize()
    paths = TravelPaths(packet['lanes'])
    for reference, moved, fixed, relocate in (
        ((436.400, 187.625), 'interchange-pier-3_-8-63', 'interchange-pier-3_-8-64', True),
        ((440.330, 165.985), 'interchange-pier-3_-8-66', 'interchange-pier-3_-8-65', False),
    ):
        west, east = physics[moved], physics[fixed]
        bearing = np.asarray(reference)
        axis = np.asarray(east['localCenter'])[PLAN] - bearing
        axis /= np.linalg.norm(axis)
        transverse = np.asarray((-axis[1], axis[0]))
        part, geometry, is_cap = packed_cap(caps, (west, east))
        cap = geometry[is_cap]
        poses = north - origin
        direction = np.diff(poses[:, PLAN], axis=0)
        normals = np.column_stack((-direction[:, 1], direction[:, 0])) / np.linalg.norm(direction, axis=1)[:, None]
        offsets = np.concatenate([poses[:-1, PLAN] + delta * normals for delta in (-BUS_HALF_WIDTH, 0., BUS_HALF_WIDTH)])
        is_crossing = abs((offsets - bearing) @ transverse) < 1.08
        span = ((offsets - bearing) @ axis)[is_crossing]
        highest = np.tile(poses[:-1, 1], 3)[is_crossing].max()
        report = {'oldWestShaft': moved, 'eastShaft': fixed}
        if relocate:
            # Keep the existing east footing. The new west footing is the
            # measured dry gap between the two swept bus lanes.
            point = bearing - 2.725 * axis
            radius = float(west['halfExtents'][0])
            cut = bearing + (span.max() + .2) * axis
            if (point - cut) @ axis < radius:
                raise ValueError('The shortened B46 cap would not fully seat the relocated shaft')
            retained = np.asarray([triangle for face in cap for triangle in replace_halfspace(face, cut, axis)])
            cap_at = SurfaceIndex()
            cap_at.add(retained[:, :, :3])
            cap_at.finalize()
            head = min(cap_at.heights(point))
            local_ground = lambda xz: ground(xz + origin[PLAN])
            neighbors = [(np.asarray(body['localCenter'])[PLAN], max(body['halfExtents'][0], body['halfExtents'][2]))
                         for body in physics.values() if body['kind'] == 'pier' and body['id'] not in (moved, fixed)]
            foot = placed_footing(point, radius, head, local_ground, surfaces, paths,
                                   building_bounds(packet['physics']), neighbors, 640.)
            for angle in np.linspace(0., 2 * np.pi, 16, endpoint=False):
                sample = point + radius * np.array([np.cos(angle), np.sin(angle)])
                for name in ('road.busway.asphalt', 'road.busway.pavers'):
                    if any(abs(h - local_ground(sample)) < .35 for h in surfaces[name].heights(sample)):
                        raise ValueError('The relocated B46 shaft would occupy a packed busway shoulder')
            if paths.near(point, foot, head + .27, BUS_HALF_WIDTH + radius + .10, grade_tolerance=.8).size:
                raise ValueError('The relocated B46 shaft would occupy a swept bus lane')
            retained = np.concatenate((retained, end_cover(retained, cut, axis)))
            stem_hits = []
            old = np.asarray(west['localCenter'])
            for p, g, labels, lo, hi, spans, inside in shafts:
                centers = (lo + np.where(np.isfinite(lo), hi, 0.)) / 2.
                near = inside & ((spans[:, PLAN] > .52) & (spans[:, PLAN] < 2.05)).all(axis=1)
                near &= np.linalg.norm(centers[:, PLAN] - old[PLAN], axis=1) < .19
                near &= abs(hi[:, 1] - (old[1] + west['halfExtents'][1])) < .20
                stem_hits.extend((p, g, labels == i) for i in np.flatnonzero(near))
            if len(stem_hits) != 1:
                raise ValueError('The moved B46 stem has no unique attribution in the actual mesh')
            p, g, which = stem_hits[0]
            new_stem = defaultdict(builder.MeshBuilder)
            builder.add_cylinder_clipped(new_stem, 'road.separator', *point, radius, foot, head, segments=10)
            modifications.setdefault(id(p), (p, g, []))[2].append((which, np.asarray(mesh_faces(new_stem)['road.separator'])))
            west['localCenter'] = [float(point[0]), float((foot + head) / 2.), float(point[1])]
            west['halfExtents'][1] = float((head - foot) / 2.)
            doc.setdefault('extras', {}).setdefault('movedBuswaySupports', {})[moved] = point.tolist()
            report.update(footing=point.tolist(), footY=float(foot), seatY=float(head))
        else:
            lower = next(lane for lane in packet['lanes'] if lane['id'] == 'lane-3_-8-tm-way-1424494266-0')
            paving = [surfaces[key] for key in ('road.busway', 'road.busway.asphalt', 'road.busway.pavers')]
            clearance = lower_bus_recess(cap, bearing, axis, lower, paving, (west, east))
            retained = recess_cap(cap, bearing, axis, span.min() - .28, span.max() + .28, highest + 4.60,
                                  additional=(clearance,))
            report.update(clearanceFloor=float(highest + 4.60), lowerLaneFloor=clearance[2])
        modifications.setdefault(id(part), (part, geometry, []))[2].append((is_cap, retained))
        result.append(report)
    for primitive, geometry, entries in modifications.values():
        changed = np.logical_or.reduce([which for which, _ in entries])
        keep = np.concatenate((geometry[~changed], *(faces for _, faces in entries)))
        append_geometry(doc, data, primitive, keep.reshape(-1, 8), translation, scale, add_accessor)
    write_glb(mesh, doc, compact_views(doc, data))
    triangles = sum(doc['accessors'][p['indices']]['count'] // 3 for p in doc['meshes'][node['mesh']]['primitives'])
    return result, triangles

def close_approach_gap(mesh, centerline, origin):
    """Use the adjoining packed pavement to close the uncovered fork seam."""
    points = np.asarray(centerline) + origin
    length = measures(points[:, PLAN])
    pavement = road_surface(mesh, origin)
    width = 1.94
    limits = (11.1, 12.35)
    corners = []
    for distance in limits:
        q = at(length, points, distance)
        ahead = at(length, points, distance + .1)
        forward = (ahead - q)[PLAN]
        forward /= np.linalg.norm(forward)
        n = np.asarray((-forward[1], forward[0]))
        y = top_at(pavement, q[PLAN], q[1])
        corners.extend(position_at_height(q[PLAN] + side * n * width - origin[PLAN], y) for side in (-1, 1))
    source = defaultdict(builder.MeshBuilder)
    builder.add_clipped_bridge_face(source, 'road.busway.asphalt', [corners[i] for i in (0, 1, 3, 2)])
    proposed = np.asarray(mesh_faces(source)['road.busway.asphalt'])
    center = (points[0, PLAN] + points[-1, PLAN]) / 2.
    height = np.mean(proposed[:, :, 1])
    protected = pavement.nearby(center, length[-1] / 2. + width) - origin
    protected = np.unique(protected.reshape(-1, 9), axis=0).reshape(-1, 3, 3)
    a, b, c = protected.transpose(1, 0, 2)
    directions = np.cross(b - a, c - a)
    correct = (directions[:, 1] > .5 * np.linalg.norm(directions, axis=1))
    correct &= np.max(abs(protected[:, :, 1] - height), axis=1) < .20
    new = clip_faces(proposed, [(face, False) for face in protected[correct]], 16., 40)
    new = new[plan_area(new) >= .00001]
    if not len(new):
        return 0
    doc, buffer = read_glb(mesh)
    node = doc['nodes'][0]
    material = next(i for i, row in enumerate(doc['materials']) if row['name'] == 'road.busway.asphalt')
    section = {'material': material, 'mode': 4}
    data = bytearray(buffer)
    append_geometry(doc, data, section, new.reshape(-1, 8), node['translation'], node['scale'], add_accessor)
    doc['meshes'][node['mesh']]['primitives'].append(section)
    write_glb(mesh, doc, compact_views(doc, data))
    return len(new)

def build(args):
    active = args.base_game.resolve()
    south_game = args.south_game.resolve()
    stage = args.stage.resolve()
    if stage.exists() or active in stage.parents or south_game in stage.parents:
        raise ValueError('Use a new preview directory outside both frozen inputs')
    report = json.loads(args.report.read_bytes())
    if sha256(args.survey.read_bytes()).hexdigest() != report['sourceSHA256']:
        raise ValueError('The archived survey does not match the measured report')
    tile = report['tile']
    evidence = report['northernDesign']
    size_frame = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())['frame']
    archive = ElementTree.parse(args.survey).getroot()
    chain = way_chain(archive, report['relation'], report['ways'], size_frame)
    bridge_id, _, trace, _ = chain[2]
    opposing_id = evidence['opposingWay']
    coordinates = {record.get('id'): (float(record.get('lon')), float(record.get('lat')))
                   for record in archive.findall('node')}
    opposing = archive.find(f'./way[@id="{opposing_id}"]')
    parallel = np.asarray([world_xz(coordinates[ref.get('ref')], size_frame) for ref in opposing.findall('nd')])
    frozen_mesh = active / ASSETS / f'{tile}.glb.gz'
    source_mesh = south_game / ASSETS / f'{tile}.glb.gz'
    if sha256(frozen_mesh.read_bytes()).hexdigest() != report['packedMeshSHA256']:
        raise ValueError('The original packed mesh does not match the measured report')
    doc, _ = read_glb(source_mesh)
    if not doc.get('extras', {}).get('surveyedBuswayDeparture'):
        raise ValueError('The selected source has no measured southern departure')
    manifest = json.loads((south_game / ASSETS / 'index.json').read_bytes())
    packet = json.loads((south_game / ASSETS / f'{tile}.json').read_bytes())
    size = manifest['tileSize']
    ox, oz = tile_origin(tile, size)
    origin = np.asarray((ox, 0., oz))

    def ground(xz):
        return ground_at({tile: packet}, size, manifest['groundStep'], *xz)

    builder.DEM = builder.DEMSampler(builder.DEM_PATH)
    known_deck = packed_deck_provenance(frozen_mesh, origin, {bridge_id: trace})[bridge_id][0]
    road = road_surface(frozen_mesh, origin)
    additions, paving, north = north_mesh(evidence, trace, origin, ground, known_deck, road)
    legacy = stock_shell(bridge_id, trace, origin, entrance=True)
    neighbor = stock_shell(opposing_id, parallel, origin, entrance=True)
    station = evidence['tieBackMetres']
    tie, forward, _ = alignment_frame(trace, measures(trace), station)
    owned = owned_supports(doc, packet, trace, parallel, origin, station)
    game = stage / 'game'
    game.mkdir(parents=True)
    stage_paths(south_game, game, {tile})
    destination = game / ASSETS / source_mesh.name
    retired, triangles, draws = replay_north(source_mesh, destination, legacy, neighbor, additions, paving,
                                            owned, tie - origin[PLAN], forward)
    owner_ids = {row['id'] for row in owned}
    packet['physics'] = [row for row in packet['physics'] if row['id'] not in owner_ids]
    metadata = apply_lane_profile(packet, tile, chain, origin, destination, north,
                                  report['departureGeometryOnly']['profile'], ground)
    if report['relation'] != '19550379' or opposing_id != '58075873':
        raise ValueError('This preview supports only the surveyed Calle 92 cap layout')
    support_refits, triangles = refit_b46_caps(destination, packet, origin, ground, north)
    approach = next(lane for lane in packet['lanes'] if lane['id'] == metadata['regraded'][0])
    filled = close_approach_gap(destination, approach['localCenterline'], origin)
    triangles += filled
    draws += bool(filled)
    guide = splice_guide(manifest, report)
    manifest['tiles'][tile].update(triangles=triangles, draws=draws)
    write_json(game / ASSETS / f'{tile}.json', packet)
    write_json(game / ASSETS / 'index.json', manifest)
    write_json(stage / 'active-crossing.json', {'north': north.tolist(), 'retired': retired,
               'removedS46Supports': sorted(owner_ids), 'B46SupportRefits': support_refits,
               'approachGapFaces': filled,
               'lanes': metadata, 'guide': guide,
               'archivedElevatedLanes': evidence['osmLanes'], 'activeElevatedLanes': 1,
               'surveyedSecondLaneRequiresReview': True, 'baseMesh': report['packedMeshSHA256'],
               'tile': tile, 'ways': report['ways'], 'relation': report['relation']})
    print(f'Assembled the surveyed S46 lane in {game}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--base-game', type=Path, required=True)
    parser.add_argument('--south-game', type=Path, required=True)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    build(parser.parse_args())


if __name__ == '__main__':
    main()
