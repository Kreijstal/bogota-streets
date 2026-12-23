"""Fit paved geometry and traffic lanes to source-backed street frontages."""

import math


def clip_road_frontage(asset, ring, add_accessor, write_glb):
    import numpy as np
    from collision_footprints import PlanarGeometry
    from intersection_surfaces import area, compact_views, intersection, mesh_arrays, remove_covered
    from lane_finish import append_geometry
    from roadside_fixtures import read_glb

    geos = PlanarGeometry()
    polygon = geos.polygon(ring)
    masks = []
    for outline in geos.convex_parts(polygon):
        corners = np.asarray(outline)
        center = corners.mean(axis=0)
        shapes = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            edge = b - a
            inward = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            if (center - a) @ inward < 0:
                inward = -inward
            shapes.append([inward[0], 0., inward[1], -(a @ inward)])
        masks.append(np.asarray(shapes))
    geos.lib.GEOSGeom_destroy(polygon)
    if not masks:
        return 0
    doc, raw = read_glb(asset)
    node, = doc['nodes']
    scale, offset = map(np.asarray, (node['scale'], node['translation']))
    parts = doc['meshes'][node['mesh']]['primitives']
    low, high = np.min(ring, axis=0), np.max(ring, axis=0)
    payload = bytearray(raw)
    changed = 0
    for part in parts[:]:
        if doc['materials'][part['material']]['name'] not in {'road.asphalt', 'road.trunk', 'road.curb', 'road.marking'}:
            continue
        values, indices = mesh_arrays(doc, raw, part, scale, offset)
        faces = values[indices]
        projected = faces[:, :, [0, 2]]
        close = ((projected.min(axis=1) < high) & (projected.max(axis=1) > low)).all(axis=1)
        keep = np.ones(len(faces), dtype=bool)
        fragments = []
        for i in np.flatnonzero(close):
            face = faces[i]
            covered = [piece for mask in masks if area(piece := intersection(face, mask)) > 1e-8]
            replacement = remove_covered(geos, face, covered, min_cut=.00001, min_remaining=.00001) if covered else None
            if replacement is not None:
                keep[i] = False
                fragments.extend(replacement)
        part_removed = int(np.count_nonzero(~keep))
        if part_removed:
            # Keep the original attributes and coordinates for every untouched
            # triangle. Only the fragments need new vertex buffers.
            retained_indices = np.ascontiguousarray(indices[keep].ravel())
            if len(retained_indices):
                component_type = doc['accessors'][part['indices']]['componentType']
                part['indices'] = add_accessor(doc, payload, retained_indices, component_type,
                                               len(retained_indices), 'SCALAR', 34963)
            else:
                parts.remove(part)
            if fragments:
                fragment_part = {'mode': part.get('mode', 4), 'material': part['material']}
                append_geometry(doc, payload, fragment_part, np.asarray(fragments).reshape(-1, 8),
                                offset, scale, add_accessor)
                parts.append(fragment_part)
            changed += part_removed
    if changed:
        write_glb(asset, doc, compact_views(doc, payload))
    return changed


def frontage_side_width(point, direction, boundary, normal_width):
    widths = [normal_width]
    px, pz = point
    vx, vz = direction
    for a, b in zip(boundary, boundary[1:]):
        ux, uz = b[0] - a[0], b[1] - a[1]
        ox, oz = a[0] - px, a[1] - pz
        det = vx * uz - vz * ux
        if abs(det) < 1e-9:
            continue
        along = (ox * vz - oz * vx) / det
        distance = (ox * uz - oz * ux) / det
        if 0 <= along <= 1 and distance > 0.:
            widths.append(distance)
    return min(widths)


def frontage_samples(road, ring):
    # Keep the original knots away from the mapped frontage. Near its corners,
    # sample enough points to see the full extent of the narrower pavement.
    xs, zs = zip(*ring)
    low, high = (min(xs) - 25., min(zs) - 25.), (max(xs) + 25., max(zs) + 25.)
    result = [road[0]]
    for a, b in zip(road, road[1:]):
        near = all(max(a[k], b[k]) >= start and min(a[k], b[k]) <= end
                   for k, start, end in zip((0, 2), low, high))
        steps = math.ceil(math.dist(a[::2], b[::2])) if near else 1
        result.extend([v + (w - v) * i / steps for v, w in zip(a, b)] for i in range(1, steps))
        result.append(b)
    return result


def tapered_widths(widths, distances):
    # A crossing can abruptly widen the road at a frontage corner. Begin the
    # lane transition before the narrowing and avoid steering into its curb.
    result = widths[:]
    max_shift_per_metre = .12
    for i, step in enumerate(distances, 1):
        result[i] = min(result[i], result[i - 1] + step * max_shift_per_metre)
    for i in range(len(distances) - 1, -1, -1):
        result[i] = min(result[i], result[i + 1] + distances[i] * max_shift_per_metre)
    return result


def fit_frontage_lanes(packet, surveyed_way, ring, height_at, *, half_width=3.1):
    """Position both legal directions in the real road width beside a mapped footprint."""
    reports = []
    ports = {port['id']: port for port in packet['ports']}
    for lane in packet['lanes']:
        if f'-way-{surveyed_way}-' not in lane['id']:
            continue
        road = frontage_samples(lane['localCenterline'], ring)
        profile = []
        for i, point in enumerate(road):
            px, _, pz = point
            a, b = road[max(0, i - 1)], road[min(len(road) - 1, i + 1)]
            marker = lane['ports'][0] if i == 0 else lane['ports'][1] if i == len(road) - 1 else None
            tangent = ports[marker]['tangent'] if marker in ports else (b[0] - a[0], 0., b[2] - a[2])
            span = math.hypot(tangent[0], tangent[2])
            dx, dz = (-tangent[2] / span, tangent[0] / span) if span else (0., 0.)
            right = frontage_side_width((px, pz), (dx, dz), ring, half_width)
            left = frontage_side_width((px, pz), (-dx, -dz), ring, half_width)
            profile.append((dx, dz, marker, left, right))
        if all(left == half_width and right == half_width for _, _, _, left, right in profile):
            continue
        distances = [math.dist(a[::2], b[::2]) for a, b in zip(road, road[1:])]
        left_side = tapered_widths([left for _, _, _, left, _ in profile], distances)
        right_side = tapered_widths([right for _, _, _, _, right in profile], distances)
        fitted = []
        widths = []
        for i, (point, (dx, dz, marker, _, _), left, right) in enumerate(zip(road, profile, left_side, right_side)):
            px, y, pz = point
            width = (right + left) / 2
            shared_center = (right - left) / 2
            shift = shared_center + width / 2
            x, z = px + dx * shift, pz + dz * shift
            height = height_at(x, z, y)
            if height is None and (i == 0 or i == len(road) - 1) and not marker:
                # The shared junction mouth may be narrower than the adjoining
                # midblock corridor. Keep its known, supported center point.
                x, z = px, pz
                height = height_at(x, z, y)
            if height is None and width < half_width:
                raise ValueError(f'{lane["id"]} lacks mapped pavement after fitting the surveyed frontage')
            fitted.append([round(x, 3), round(y if height is None else height, 3), round(z, 3)])
            widths.append(width)
        lane['trafficCenterline'] = fitted
        reports.append({'lane': lane['id'], 'osmWay': surveyed_way, 'minimumLaneWidthM': round(min(widths), 3)})
    return reports
