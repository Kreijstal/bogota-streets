"""Drape joined same-grade bus lanes over a single pavement surface at merges."""

import math

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, compact_views, intersection, mesh_arrays, remove_covered
from lane_finish import append_geometry
from roadside_fixtures import read_glb, SurfaceIndex
from route_surface import SHARED_PAVEMENT


def weld_shared_pavement(path, size, add_accessor, write_glb):
    tx, tz = (int(value) * size for value in path.name.split('.')[0].split('_'))
    regions = [(x - tx, z - tz, r + 5.) for x, z, r in SHARED_PAVEMENT
               if tx < x + r and tx + size > x - r and tz < z + r and tz + size > z - r]
    if not regions:
        return 0, 0, 0
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('joinedBuswaySurface'):
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    terrain = []
    busway = []
    for part in mesh['primitives']:
        name = doc['materials'][part['material']]['name']
        if name not in ('ground.pavement', 'road.busway'):
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        if name == 'ground.pavement':
            terrain.extend(vertices[ids, :3])
        else:
            busway.append((part, vertices[ids]))
    if not terrain or not busway:
        return 0, 0, 0
    terrain = np.asarray(terrain)
    ground = SurfaceIndex()
    ground.add(terrain)
    ground.finalize()
    previous_road = SurfaceIndex()
    for _, faces in busway:
        previous_road.add(faces[:, :, :3])
    previous_road.finalize()
    geos = PlanarGeometry()
    lib = geos.lib
    removed = 0
    payload = bytearray(data)
    output = []
    portions = [list(faces) for _, faces in busway]
    for x, z, radius in regions:
        center = np.array([x, z])
        # A regular convex clip boundary keeps the transition local and lets
        # the surrounding road keep its existing elevations and material.
        angles = np.linspace(0, -math.tau, 24, endpoint=False)
        ring = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
        edges = np.roll(ring, -1, axis=0) - ring
        inward = np.column_stack((edges[:, 1], np.zeros(len(edges)), -edges[:, 0]))
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        planes = np.column_stack((inward, -np.sum(inward[:, [0, 2]] * ring, axis=1)))
        clipped = []
        for p, faces in enumerate(portions):
            remaining = []
            for face in faces:
                xz = face[:, [0, 2]]
                if np.any(xz.min(axis=0) > center + radius) or np.any(xz.max(axis=0) < center - radius):
                    remaining.append(face)
                    continue
                section = intersection(face, planes)
                if area(section) < .001:
                    remaining.append(face)
                    continue
                middle = np.asarray(section).mean(axis=0)
                floor = ground.heights(middle[[0, 2]])
                if not any(-.12 < middle[1] - h < .50 for h in floor):
                    remaining.append(face)
                    continue
                difference = remove_covered(geos, face, [section])
                if difference is None:
                    remaining.append(face)
                    continue
                removed += 1
                remaining.extend(difference)
                coords = [tuple(q[[0, 2]]) for q in section]
                clipped.append('((' + ','.join(f'{a:.6f} {b:.6f}' for a, b in coords + coords[:1]) + '))')
            portions[p] = remaining
        if not clipped:
            continue
        collection = geos.read('MULTIPOLYGON(' + ','.join(clipped) + ')')
        merged = lib.GEOSUnaryUnion(collection)
        lib.GEOSGeom_destroy(collection)
        if not merged:
            raise ValueError(f'Cannot join pavement in {path.name}')
        try:
            xz = terrain[:, :, [0, 2]]
            near = ((xz.min(axis=1) < center + radius) & (xz.max(axis=1) > center - radius)).all(axis=1)
            for face in terrain[near]:
                n = np.cross(face[1] - face[0], face[2] - face[0])
                if n[1] < .01:
                    continue
                cell = geos.polygon(list(map(tuple, face[:, [0, 2]])))
                result = lib.GEOSIntersection(merged, cell)
                lib.GEOSGeom_destroy(cell)
                if not result:
                    raise ValueError(f'Cannot drape pavement onto {path.name}')
                try:
                    for polygon in geos.convex_parts(result):
                        coordinates = np.asarray(polygon)
                        height = face[0, 1] - (coordinates - face[0, [0, 2]]) @ n[[0, 2]] / n[1]
                        edge_distance = -np.max(-np.column_stack((coordinates[:, 0], np.zeros(len(height)), coordinates[:, 1])) @ planes[:, :3].T - planes[:, 3], axis=1)
                        weight = np.clip(edge_distance / 7., 0., 1.)
                        old_rise = []
                        for pos, y in zip(coordinates, height):
                            candidates = previous_road.heights(pos)
                            old_rise.append(max((h - y for h in candidates if -.10 <= h - y <= .43), default=.15))
                        height += weight * .155 + (1. - weight) * np.asarray(old_rise)
                        xyz = np.column_stack((coordinates[:, 0], height, coordinates[:, 1]))
                        for i in range(1, len(xyz) - 1):
                            top = xyz[[0, i + 1, i]]
                            normal = np.cross(top[1] - top[0], top[2] - top[0])
                            if normal[1] < .00004:
                                continue
                            uv = (top[:, [0, 2]] + [tx, tz]) / 8.
                            output.append(np.column_stack((top, np.tile(normal / np.linalg.norm(normal), (3, 1)), uv)))
                finally:
                    lib.GEOSGeom_destroy(result)
        finally:
            lib.GEOSGeom_destroy(merged)
    if not output:
        return 0, 0, 0
    count_before = sum(len(faces) for _, faces in busway)
    draws_before = len(mesh['primitives'])
    for (part, _), faces in zip(busway, portions):
        if not faces:
            mesh['primitives'].remove(part)
        else:
            append_geometry(doc, payload, part, np.concatenate(faces), origin, scale, add_accessor)
    part = {'material': busway[0][0]['material'], 'mode': 4}
    append_geometry(doc, payload, part, np.concatenate(output), origin, scale, add_accessor)
    mesh['primitives'].append(part)
    added = len(output) + sum(map(len, portions)) - count_before
    doc.setdefault('extras', {})['joinedBuswaySurface'] = len(output)
    write_glb(path, doc, compact_views(doc, payload))
    return removed, added, len(mesh['primitives']) - draws_before
