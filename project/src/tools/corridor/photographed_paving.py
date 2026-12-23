"""Fit street-level paving references to short sections of surveyed paths."""

import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import COLORS, LINE_WIDTHS, WHITE, YELLOW, linear, paint_line, path_data, projection
from roadside_fixtures import read_glb, SurfaceIndex
from route_grade import ground_at
from sidewalk_paving import REPEAT_M, split_face, triangles
from surveyed_road_paint import PavementPaint


SURFACES = {
    'clay-running-bond': 'ground.clayRunningBond',
    'clay-square': 'ground.claySquare',
    'asphalt': 'road.cycleway',
}
PLAN = [0, 2]


def surveyed_segment(osm, survey, project, offset):
    root = ET.parse(osm).getroot()
    way = root.find(f"way[@id='{survey['way']}']")
    tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')} if way is not None else {}
    expected = 'cycleway' if survey['surface'] == 'asphalt' else 'footway'
    if tags.get('highway') != expected or tags.get('footway') == 'crossing':
        raise ValueError(f"Incorrect path type for {survey['way']}")
    refs = [node.get('ref') for node in way.findall('nd')]
    first, last = survey['nodes']
    begin, finish = refs.index(first), refs.index(last)
    if finish <= begin:
        raise ValueError(f"Survey endpoints must follow OSM way {survey['way']}")
    nodes = [root.find(f"node[@id='{ref}']") for ref in refs[begin:finish + 1]]
    points = np.array([project([float(n.get('lon')), float(n.get('lat'))]) for n in nodes]) - offset
    photo = np.asarray(project(survey['position'])) - offset
    if projection(photo, points)[3] > 8:
        raise ValueError(f"Photo {survey['photo']} is too far from the surveyed path")
    if survey['surface'] == 'asphalt':
        return points, None
    start, end = points
    length = np.linalg.norm(end - start)
    along = (end - start) / length
    cross = np.array([-along[1], along[0]])
    station = np.clip((photo - start) @ along, 0, length)
    before, after = survey['extentM']
    photo_start = start + along * max(station - before, 0)
    photo_end = start + along * min(station + after, length)
    return points, (photo_start, photo_end, along, cross)


def section_mask(start, end, half_width, overlap):
    along = end - start
    along /= np.linalg.norm(along)
    cross = np.array([-along[1], along[0]])
    return np.array([[along[0], 0, along[1], overlap - start @ along],
                     [-along[0], 0, -along[1], overlap + end @ along],
                     [cross[0], 0, cross[1], half_width - start @ cross],
                     [-cross[0], 0, -cross[1], half_width + start @ cross]])


def split_sections(face, masks):
    inside, rest = [], [face]
    for mask in masks:
        border = []
        for remaining in rest:
            piece, fragments = split_face(remaining, mask)
            inside.extend(triangles(piece))
            border.extend(tri for fragment in fragments for tri in triangles(fragment))
        rest = border
        if not rest:
            break
    return inside, rest


def raised_walk(start, end, side, level):
    count = int(np.ceil(np.linalg.norm(end - start) / 3.))
    centers = np.linspace(start, end, count + 1)
    top, curb = [], []
    for a, b in zip(centers, centers[1:]):
        points = np.array([a - side, a + side, b + side, b - side])
        heights = np.array([level(point) for point in points])
        high = np.column_stack((points[:, 0], heights + .17, points[:, 1]))
        low = high.copy()
        low[:, 1] = heights - .10
        top.extend((high[[0, 1, 2]], high[[0, 2, 3]]))
        for i, j in ((1, 2), (3, 0)):
            curb.extend((np.array([high[i], low[i], low[j]]),
                         np.array([high[i], low[j], high[j]])))
    return top, curb


def attributes(faces):
    xyz = np.asarray(faces)
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.concatenate((xyz, np.repeat(normal[:, None, :], 3, axis=1), xyz[:, :, PLAN]), axis=2)


def apply_photographed_paving(path, packet, tile, size, step, osm, survey, project, add_accessor, write_glb):
    offset = np.array([int(n) * size for n in tile.split('_')])
    points, clay = surveyed_segment(osm, survey, project, offset)
    half_width = survey['widthM'] / 2
    masks = [section_mask(a, b, half_width, .045) for a, b in zip(points, points[1:])]
    asphalt = survey['surface'] == 'asphalt'
    target = SURFACES[survey['surface']]
    sources = {'ground.brickPavers'} if asphalt else {'ground.sidewalk', 'ground.grass'}
    roads = {'road.asphalt', 'road.trunk', 'road.busway'}

    doc, binary = read_glb(path)
    if 'photographedPaving' in doc.get('extras', {}):
        return 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    before = len(parts)
    palette = {m['name']: i for i, m in enumerate(doc['materials'])}
    payload = bytearray(binary)
    paved = []
    delta = 0
    road = SurfaceIndex()
    lo, hi = points.min(axis=0) - half_width, points.max(axis=0) + half_width

    def level(point):
        return ground_at({tile: packet}, size, step, *(point + offset))

    for part in parts[:]:
        name = doc['materials'][part['material']]['name']
        if name not in sources and (name not in roads or asphalt):
            continue
        vertices, ids = mesh_arrays(doc, binary, part, scale, origin)
        faces = vertices[ids]
        plan = faces[:, :, PLAN]
        candidates = ((plan.max(axis=1) >= lo) & (plan.min(axis=1) <= hi)).all(axis=1)
        candidates &= faces[:, :, 4].mean(axis=1) > .75
        if name in roads:
            road.add(faces[candidates, :, :3])
            continue
        kept, margins = np.ones(len(faces), dtype=bool), []
        for i in np.flatnonzero(candidates):
            center = faces[i, :, :3].mean(axis=0)
            if abs(center[1] - level(center[PLAN])) > .42:
                continue
            removed, border = split_sections(faces[i], masks)
            if not removed:
                continue
            if asphalt:
                paved.extend(removed)
            kept[i] = False
            margins.extend(border)
        if kept.all():
            continue
        remainder = np.concatenate((faces[kept], np.asarray(margins).reshape(-1, 3, 8)))
        delta += len(remainder) - len(faces)
        if len(remainder):
            append_geometry(doc, payload, part, remainder.reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)

    def add_faces(material, faces):
        if material not in palette:
            palette[material] = len(doc['materials'])
            color = linear(COLORS[material]) if material in COLORS else [.26, .18, .13]
            doc['materials'].append({'name': material, 'pbrMetallicRoughness': {
                'roughnessFactor': .9, 'metallicFactor': 0, 'baseColorFactor': [*color, 1]}})
        part = {'material': palette[material]}
        parts.append(part)
        append_geometry(doc, payload, part, np.asarray(faces).reshape(-1, 8), origin, scale, add_accessor)
        return len(faces)

    if asphalt:
        if not paved:
            raise ValueError(f"No existing surface on cycleway {survey['way']}")
        delta += add_faces(target, paved)
        start, end = points[0], points[-1]
        if survey.get('cyclewayMarkings'):
            bike_path = SurfaceIndex()
            bike_path.add(np.asarray(paved)[:, :, :3])
            bike_path.finalize()

            def pavement_height(point):
                return max(bike_path.heights(point), default=None)

            paint = PavementPaint()
            end_station = path_data(points)[2][-1] - .8
            width = LINE_WIDTHS['cyclewayM']
            paint_line(paint, points, pavement_height, YELLOW, width, 0., .8, end_station)
            for side in (-1, 1):
                paint_line(paint, points, pavement_height, WHITE, width,
                           side * (half_width - .14), .8, end_station)
            for material, faces in paint.parts.items():
                if faces:
                    delta += add_faces(material, faces)
    else:
        start, end, along, cross = clay
        road.finalize()
        curb_sides = []
        for a, b, material in ((points[0], start, 'ground.sidewalk'),
                               (start, end, target), (end, points[-1], 'ground.sidewalk')):
            if np.linalg.norm(b - a) < .02:
                continue
            walk, curbs = raised_walk(a, b, cross * half_width, level)
            if any(abs(h - p[1]) < .29 for face in walk for p in (face.mean(axis=0), *face)
                   for h in road.heights(p[PLAN])):
                raise ValueError(f"Footway {survey['way']} overlaps a motor lane")
            faces = attributes(walk)
            if material == target:
                faces[:, :, 6:] = (faces[:, :, PLAN] - start) @ np.column_stack((along, -cross)) / REPEAT_M
            delta += add_faces(material, faces)
            curb_sides.extend(curbs)
        delta += add_faces('road.curb', attributes(curb_sides))

    doc.setdefault('extras', {})['photographedPaving'] = {
        'photo': survey['photo'], 'captured': survey['captured'], 'osmWay': survey['way'],
        'surface': survey['surface'], 'fromXZ': start.round(3).tolist(), 'toXZ': end.round(3).tolist(),
        'pathXZ': points.round(3).tolist(),
    }
    write_glb(path, doc, compact_views(doc, payload))
    return delta, len(parts) - before
