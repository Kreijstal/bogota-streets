"""Fit the rendered terrain to the DEM grid used by the playable map."""

from collections import defaultdict

import numpy as np

from calle92_supports import pieces
from collision_footprints import PlanarGeometry
from intersection_surfaces import area, compact_views, intersection, mesh_arrays, remove_covered
from lane_finish import append_geometry
from roadside_fixtures import read_glb


GROUND_BELOW_ROAD = .09
MARKER = 'terrainRelief'
PLAN = [0, 2]
PAVEMENT = 'ground.pavement'
LAND_COVER = ('ground.grass', 'ground.dirt')
ROADS = ('road.asphalt', 'road.trunk', 'road.busway')
GLASS = 'station.glass'
FLOOR = 'station.floor'
WATER = 'water.channel'


def grid_faces(ground, step):
    """Use the same diagonal as the tire collision heightfield."""
    x, z = np.indices(ground.shape) * step
    slope_x, slope_z = np.gradient(ground, step)
    normal = np.stack((-slope_x, np.ones_like(ground), -slope_z), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    points = np.stack((x, ground - GROUND_BELOW_ROAD, z), axis=-1)
    vertices = np.concatenate((points, normal, points[:, :, PLAN]), axis=-1)
    nw, sw = vertices[:-1, :-1], vertices[:-1, 1:]
    ne, se = vertices[1:, :-1], vertices[1:, 1:]
    return np.stack((nw, sw, se, nw, se, ne), axis=2).reshape(-1, 3, 8)


def height_at(ground, step, points):
    at = points / step
    cells = np.clip(np.floor(at).astype(int), 0, np.array(ground.shape) - 2)
    i, j = np.moveaxis(cells, -1, 0)
    u, v = np.moveaxis(at - cells, -1, 0)
    nw, sw, ne, se = ground[i, j], ground[i, j+1], ground[i+1, j], ground[i+1, j+1]
    return np.where(u <= v, sw + (se - sw) * u + (nw - sw) * (1 - v),
                    ne + (nw - ne) * (1 - u) + (se - ne) * v)


def cell_keys(low, high, step, count):
    a = np.maximum(0, np.floor(low / step).astype(int))
    b = np.minimum(count - 1, np.floor((high - 1e-6) / step).astype(int))
    return ((x, z) for x in range(a[0], b[0] + 1) for z in range(a[1], b[1] + 1))


def cut_planes(face, *, leave_above):
    a, b, c = face
    dx, dz = (np.roll(face, -1, axis=0) - face)[:, PLAN].T
    x, z = face[:, PLAN].T
    planes = np.column_stack((dz, np.zeros(3), -dx, dx * z - dz * x))
    if leave_above:
        normal = np.cross(b - a, c - a)
        above = [*normal, -(a @ normal) + .008 * normal[1]]
        planes = np.vstack((planes, above))
    return planes


def cutter_index(surfaces, step, cells):
    cutters = defaultdict(list)
    planes = []
    for i, (surface, at_road_level) in enumerate(surfaces):
        low = surface[:, PLAN].min(axis=0)
        high = surface[:, PLAN].max(axis=0)
        planes.append(cut_planes(surface, leave_above=at_road_level))
        for key in cell_keys(low, high, step, cells):
            cutters[key].append(i)
    return cutters, planes


def clip_faces(faces, surfaces, step, cells, *, grid=False):
    cutters, planes = cutter_index(surfaces, step, cells)
    if not cutters:
        return faces

    geos = PlanarGeometry()
    result = []
    for i, face in enumerate(faces):
        bounds = face[:, PLAN]
        keys = [divmod(i // 2, cells)] if grid else cell_keys(bounds.min(axis=0), bounds.max(axis=0), step, cells)
        candidates = sorted({j for key in keys for j in cutters.get(key, ())})
        pieces = [poly for j in candidates if area(poly := intersection(face, planes[j])) > .002]
        trimmed = remove_covered(geos, face, pieces, min_cut=.001, min_remaining=.001) if pieces else None
        result.extend([face] if trimmed is None else trimmed)
    return np.asarray(result).reshape(-1, 3, 8)


def connected_water_areas(areas, channels, step, cells):
    """Find surveyed water polygons that overlap a mapped channel."""
    if not len(areas) or not channels:
        return np.zeros(len(areas), dtype=bool)
    cutters, planes = cutter_index(channels, step, cells)
    components, *_ = pieces(areas.reshape(-1, 8), np.arange(areas.size // 8).reshape(-1, 3),
                            ([0., 0.], [cells * step, cells * step]))
    wet = set()
    for face, component in zip(areas, components):
        if component in wet:
            continue
        xz = face[:, PLAN]
        candidates = {j for key in cell_keys(xz.min(axis=0), xz.max(axis=0), step, cells)
                      for j in cutters.get(key, ())}
        if any(area(intersection(face, planes[j])) > .03 for j in candidates):
            wet.add(component)
    return np.isin(components, list(wet))


def water_surfaces(faces, upward, level, step, cells):
    source = faces[upward]
    channel = np.all(abs(level - .075) < .02, axis=1)
    pool = np.all(abs(level - .584) < .02, axis=1)
    water_cuts = [(face[:, :3], False) for face in source[channel]]
    area_faces = source[pool].copy()
    lowered = connected_water_areas(area_faces, water_cuts, step, cells)
    basins = [(face[:, :3].copy(), False) for face in area_faces[lowered]]
    area_faces[lowered, :, 1] -= .51
    # Where OSM supplies both a linear channel and its outline, render a
    # single water surface through their shared footprint.
    lowered_water = clip_faces(area_faces[lowered], water_cuts, step, cells)
    water = np.concatenate((source[channel], lowered_water, area_faces[~lowered]))
    water_cuts.extend(basins)
    remaining = np.delete(faces, np.flatnonzero(upward)[channel | pool], axis=0)
    return water, remaining, water_cuts, basins


def footprint_key(face):
    return tuple(sorted(map(tuple, np.rint(face[:, PLAN] * 100).astype(int))))


def fit_terrain(path, packet, step, world_height, add_accessor, write_glb, *, core):
    doc, binary = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0
    ground = np.asarray(packet['ground'])
    cells = ground.shape[0] - 1
    tile = path.name.split('.')[0]
    shift = np.array([int(value) * cells * step for value in tile.split('_')])
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]['primitives']
    draws = len(mesh)
    decoded = {}
    for part in mesh:
        name = doc['materials'][part['material']]['name']
        if name in (PAVEMENT, GLASS, FLOOR, *ROADS, *LAND_COVER):
            vertices, indices = mesh_arrays(doc, binary, part, scale, origin)
            decoded[name] = (part, vertices[indices])
    if PAVEMENT not in decoded:
        return 0, 0

    def heights(points):
        xz = points + shift
        unique, indices = np.unique(xz.reshape(-1, 2), axis=0, return_inverse=True)
        return np.fromiter((world_height(x, z) for x, z in unique), dtype=float)[indices].reshape(points.shape[:-1])

    def visible(faces):
        x, z = (faces[:, :, PLAN].mean(axis=1) + shift).T
        return (x < core[0]) | (x > core[1]) | (z < core[2]) | (z > core[3])

    part, pavement = decoded[PAVEMENT]
    relative = pavement[:, :, 1] - heights(pavement[:, :, PLAN])
    # Hard-surface sports courts share the ground material. Only replace
    # the surveyed base, whose source elevation is 0.08 above the DEM.
    base = np.all(abs(relative - .08) < .029, axis=1)
    # Earlier clipping passes split some 20 m source triangles. Their
    # vertices still lie on the source triangle, including at a DEM crest.
    old_step = 20
    old_axis = np.arange(0, cells * step + 1, old_step)
    old_points = np.stack(np.meshgrid(old_axis, old_axis, indexing='ij'), axis=-1)
    old_ground = np.round(heights(old_points) + .08, 2)[:, ::-1]
    reverse = pavement[:, :, PLAN].copy()
    reverse[:, :, 1] = cells * step - reverse[:, :, 1]
    old_level = height_at(old_ground, old_step, reverse)
    base |= np.all(abs(pavement[:, :, 1] - old_level) < .017, axis=1)
    if not base.any():
        return 0, 0

    water_cuts, road_cuts, basins, water = [], [], [], None
    glass_remainder = None
    for name in (GLASS, *ROADS):
        if name not in decoded:
            continue
        faces = decoded[name][1]
        xyz = faces[:, :, :3]
        normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        upward = (normal[:, 1] > .65 * np.linalg.norm(normal, axis=1)) & visible(xyz)
        xyz = xyz[upward]
        if not len(xyz):
            continue
        if name == GLASS:
            level = xyz[:, :, 1] - heights(xyz[:, :, PLAN])
            water, glass_remainder, water_cuts, basins = water_surfaces(faces, upward, level, step, cells)
        else:
            # Most roads clear the new grade everywhere. Evaluate only
            # low faces that can meet the terrain at dips or floodways.
            probes = np.concatenate((xyz, xyz.mean(axis=1, keepdims=True),
                                     (xyz + np.roll(xyz, 1, axis=1)) / 2), axis=1)
            difference = probes[:, :, 1] - height_at(ground, step, probes[:, :, PLAN])
            road_cuts.extend((face, True) for face in xyz[difference.min(axis=1) < -.04])

    terrain = clip_faces(grid_faces(ground, step), water_cuts + road_cuts, step, cells, grid=True)
    retained = clip_faces(pavement[~base], water_cuts, step, cells)
    geometry = np.concatenate((retained, terrain))
    payload = bytearray(binary)
    append_geometry(doc, payload, part, geometry.reshape(-1, 8), origin, scale, add_accessor)
    delta = len(geometry) - len(pavement)
    if water is not None and len(water):
        glass_part = decoded[GLASS][0]
        material = len(doc['materials'])
        doc['materials'].append({
            'name': WATER, 'alphaMode': 'BLEND',
            'pbrMetallicRoughness': {
                'baseColorFactor': [.054, .108, .092, .86], 'roughnessFactor': .24, 'metallicFactor': .02,
            },
        })
        if len(glass_remainder):
            append_geometry(doc, payload, glass_part, glass_remainder.reshape(-1, 8), origin, scale, add_accessor)
            water_part = {'material': material}
            mesh.append(water_part)
        else:
            water_part = glass_part
            water_part['material'] = material
        append_geometry(doc, payload, water_part, water.reshape(-1, 8), origin, scale, add_accessor)
        delta += len(water) + len(glass_remainder) - len(decoded[GLASS][1])
        for name in LAND_COVER:
            if name in decoded:
                overlay_part, overlay = decoded[name]
                cover = clip_faces(overlay, water_cuts, step, cells)
                delta += len(cover) - len(overlay)
                if len(cover):
                    append_geometry(doc, payload, overlay_part, cover.reshape(-1, 8), origin, scale, add_accessor)
                else:
                    mesh.remove(overlay_part)
    if basins and FLOOR in decoded:
        floor_part, floors = decoded[FLOOR]
        raised = np.all(abs(floors[:, :, 1] - heights(floors[:, :, PLAN]) - .384) < .02, axis=1)
        basin_keys = {footprint_key(face) for face, _ in basins}
        covered = floors[raised]
        matched = np.array([footprint_key(face) in basin_keys for face in covered], dtype=bool)
        bed = covered[matched].copy()
        bed[:, :, 1] -= .35
        bed = clip_faces(bed, water_cuts[:-len(basins)], step, cells)
        trimmed = clip_faces(covered[~matched], basins, step, cells)
        floor = np.concatenate((floors[~raised], trimmed, bed))
        delta += len(floor) - len(floors)
        if len(floor):
            append_geometry(doc, payload, floor_part, floor.reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh.remove(floor_part)
    doc.setdefault('extras', {})[MARKER] = {
        'sampleStep': step, 'waterFaces': len(water_cuts),
    }
    write_glb(path, doc, compact_views(doc, payload))
    return delta, len(mesh) - draws
