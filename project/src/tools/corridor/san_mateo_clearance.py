"""Open the passage below the mapped San Mateo bridge roof.

OSM way 1387414661 is a roof on a bridge, not a building extending to ground.
Keep the survey footprint and roof, and trim the baked facade and collision
volume underneath it where the surveyed station platform passes through.
"""
import math
import numpy as np

from collision_footprints import PlanarGeometry, compact_parts, convex_outline
from roadside_fixtures import read_glb, glb_values


TILE = '-22_8'
BRIDGE_ROOF = 'osm-w1387414661'
PLATFORM = 'station--22_8-w1018414481'
CLEARANCE = 4.25


def clip(vertices, normal, threshold, inside):
    result = []
    prev = vertices[-1]
    d0 = np.dot(prev[:3], normal) - threshold
    for point in vertices:
        d1 = np.dot(point[:3], normal) - threshold
        keep0, keep1 = (d0 <= 0, d1 <= 0) if inside else (d0 > 0, d1 > 0)
        if keep0 != keep1:
            result.append(prev + d0 / (d0 - d1) * (point - prev))
        if keep1:
            result.append(point)
        prev, d0 = point, d1
    return result


def near_footprint(faces, parts):
    points = faces[:, :, [0, 2]].reshape(-1, 2)
    hit = np.zeros(len(points), dtype=bool)
    for part in parts:
        ring = np.asarray(part)
        edge = np.roll(ring, -1, axis=0) - ring
        off = points[:, None, :] - ring
        cross = edge[:, 0] * off[:, :, 1] - edge[:, 1] * off[:, :, 0]
        hit |= (cross >= -0.10 * np.linalg.norm(edge, axis=1)).all(axis=1)
    return hit.reshape(-1, 3).all(axis=1)


def open_san_mateo(path, packet, add_accessor, write_glb):
    doc, binary = read_glb(path)
    if doc.get('extras', {}).get('sanMateoClearance'):
        return 0
    ramp = next(item for item in packet['placements'] if item['id'] == PLATFORM)
    body = next(item for item in packet['physics'] if item.get('feature') == BRIDGE_ROOF)
    parts = body['footprintParts']
    x, y, z = ramp['localPosition']
    sn, cs = math.sin(ramp['yaw']), math.cos(ramp['yaw'])
    side = np.array([cs, 0, -sn])
    forward = np.array([sn, 0, cs])
    center = np.array([x, y, z])
    length = ramp['parameters']['len']
    planes = [(side, np.dot(center, side) + 3.35), (-side, -np.dot(center, side) + 3.35),
              (forward, np.dot(center, forward) + length + 1), (-forward, -np.dot(center, forward) + 1),
              (np.array([0, 1, 0]), y + CLEARANCE)]

    node = doc['nodes'][0]
    scale, translation = np.asarray(node['scale']), np.asarray(node['translation'])
    primitive = next(row for row in doc['meshes'][0]['primitives']
                     if doc['materials'][row['material']]['name'] == 'building.concrete')
    attr = primitive['attributes']
    # Preserve the rest of the baked tile byte-for-byte, including its material assignments.
    pos = glb_values(doc, binary, attr['POSITION']) * scale + translation
    a = doc['accessors'][attr['NORMAL']]
    view = doc['bufferViews'][a['bufferView']]
    norm = np.ndarray((len(pos), 3), 'i1', binary, view['byteOffset'], (view['byteStride'], 1)) / 127
    a = doc['accessors'][attr['TEXCOORD_0']]
    view = doc['bufferViews'][a['bufferView']]
    uv = np.ndarray((len(pos), 2), '<f4', binary, view['byteOffset'])
    vertices = np.column_stack((pos, norm, uv))
    faces = glb_values(doc, binary, primitive['indices']).reshape(-1, 3)
    surface = vertices[faces]
    mask = near_footprint(surface, parts)
    output = [vertices]
    indices = [faces[~mask].ravel()]
    count = len(vertices)
    edited = 0
    for tri in surface[mask]:
        remaining = tri
        keep = []
        for normal, threshold in planes:
            if len(remaining) < 3:
                break
            outside = clip(remaining, normal, threshold, False)
            if len(outside) >= 3:
                keep.append(outside)
            remaining = clip(remaining, normal, threshold, True)
        if len(remaining) >= 3:
            edited += 1
        for polygon in keep:
            indices.append(np.asarray([(count, count + j, count + j + 1) for j in range(1, len(polygon)-1)]).ravel())
            output.append(polygon)
            count += len(polygon)
    if not edited:
        raise ValueError('San Mateo roof facade could not be matched to the mapped opening')
    new = np.ascontiguousarray(np.concatenate(output), dtype=np.float32)
    adjusted = np.ascontiguousarray((new[:, :3] - translation) / scale, dtype=np.float32)
    stored = bytearray(binary)
    for tag, values, kind in [('POSITION', adjusted, 'VEC3'), ('NORMAL', new[:, 3:6], 'VEC3'), ('TEXCOORD_0', new[:, 6:], 'VEC2')]:
        limits = [values.min(axis=0).tolist(), values.max(axis=0).tolist()] if tag == 'POSITION' else None
        attr[tag] = add_accessor(doc, stored, np.ascontiguousarray(values), 5126, count, kind, 34962, limits)
    idx = np.ascontiguousarray(np.concatenate(indices), dtype=np.uint32)
    primitive['indices'] = add_accessor(doc, stored, idx, 5125, len(idx), 'SCALAR', 34963)
    doc.setdefault('extras', {})['sanMateoClearance'] = True
    write_glb(path, doc, stored)

    geom = PlanarGeometry()
    opening = geom.polygon([tuple((center + side * u + forward * v)[[0, 2]])
                            for u, v in [(-3.35, -1), (3.35, -1), (3.35, length + 1), (-3.35, length + 1)]])
    collision = []
    for part in parts:
        shell = geom.polygon(part)
        cut = geom.lib.GEOSDifference(shell, opening)
        collision.extend(geom.convex_parts(cut))
        geom.lib.GEOSGeom_destroy(shell)
        geom.lib.GEOSGeom_destroy(cut)
    geom.lib.GEOSGeom_destroy(opening)
    body['footprintParts'] = [convex_outline([(round(a, 3), round(b, 3)) for a, b in part])
                              for part in compact_parts(collision)]
    return len(idx) // 3 - len(faces)
