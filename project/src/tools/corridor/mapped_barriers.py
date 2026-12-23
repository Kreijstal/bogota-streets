"""Rebuild surveyed walls and fences on their mapped geometry."""
from argparse import ArgumentParser
from collections import defaultdict
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import ROAD, SUPPORT, SurfaceIndex, read_glb
from route_grade import ground_at
from standards import load_registry


ROOT = Path(__file__).resolve().parents[3]
IRON, BRICK, CONCRETE = 'barrier.iron', 'barrier.masonry', 'road.curb'
PLAN = [0, 2]


def install_texture(root, output):
    textures = output / 'textures'
    textures.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / 'sb/assets/red_brick_03.jpg', textures / 'red_brick_03.jpg')


def barrier_type(tags):
    kind = tags.get('barrier')
    if kind == 'wall':
        return {'brick': 'brick-wall', 'concrete': 'concrete-wall'}.get(
            tags.get('wall', tags.get('material')), 'boundary-wall')
    if kind == 'fence':
        return {'bars': 'bar-fence', 'chain_link': 'chain-link-fence'}.get(tags.get('fence_type'), 'fence')
    return {'retaining_wall': 'retaining-wall', 'handrail': 'pedestrian-railing',
            'guard_rail': 'steel-guardrail', 'jersey_barrier': 'concrete-traffic-barrier'}.get(kind)


def path_offsets(points, line):
    delta = np.diff(line, axis=0)
    offsets = points[..., None, :] - line[:-1]
    fraction = np.clip(np.sum(offsets * delta, axis=-1) / np.sum(delta**2, axis=1), 0, 1)
    return np.linalg.norm(offsets - fraction[..., None] * delta, axis=-1).min(axis=-1)


def path_sections(line, maximum_length):
    for a, b in zip(line[:-1], line[1:]):
        count = math.ceil(np.linalg.norm(b - a) / maximum_length)
        edge = np.linspace(a, b, count + 1)
        yield from zip(edge[:-1], edge[1:])


def prism(mesh, material, a, b, floors, width, height, uv_origin):
    """Make a closed solid with height measured from the ground at both ends."""
    at = (b - a) / np.linalg.norm(b - a)
    right = np.array([-at[1], at[0]])
    vertices = []
    for pos, floor in zip((a, b), floors):
        for offset, level in ((-width / 2, 0), (width / 2, 0), (width / 2, height), (-width / 2, height)):
            p = pos + right * offset
            vertices.append([p[0], floor + level, p[1]])
    vertices = np.asarray(vertices)
    center = vertices.mean(axis=0)
    for quad in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 4, 5, 1),
                 (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        points = vertices[list(quad)]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        if normal @ (points.mean(axis=0) - center) < 0:
            normal = -normal
            points = points[::-1]
        normal /= np.linalg.norm(normal)
        if abs(normal[1]) > .8:
            uv = points[:, PLAN]
        else:
            direction = right if abs(normal[PLAN] @ at) > .5 else at
            uv = np.column_stack(((points[:, PLAN] - uv_origin) @ direction, points[:, 1]))
        data = np.column_stack((points, np.tile(normal, (4, 1)), uv))
        mesh[material].extend((data[[0, 1, 2]], data[[0, 2, 3]]))


def build_feature(mesh, line, height, model, base_height, feature):
    colliders = []
    posts = set()
    brick = model == 'brick-wall'
    thickness = .24 if brick else .05
    for a, b in path_sections(line, 3.2 if brick else 2.45):
        ab = b - a
        length = np.linalg.norm(ab)
        direction = ab / length
        pa, pb = base_height(a), base_height(b)
        if brick:
            prism(mesh, BRICK, a, b, (pa - .035, pb - .035), thickness, height - .02, line[0])
            prism(mesh, CONCRETE, a, b, (pa + height - .058, pb + height - .058),
                  thickness + .052, .058, line[0])
        else:
            for fraction in (.18, .94):
                prism(mesh, IRON, a, b, (pa + height * fraction, pb + height * fraction),
                      .028, .036, line[0])
            for pos in (a, b):
                key = tuple(pos.round(4))
                if key in posts:
                    continue
                posts.add(key)
                base = base_height(pos)
                ends = (pos - direction * .025, pos + direction * .025)
                prism(mesh, IRON, *ends, (base - .02, base - .02), thickness, height + .02, line[0])
                ends = (pos - direction * .06, pos + direction * .06)
                prism(mesh, CONCRETE, *ends, (base - .026, base - .026), .12, .057, line[0])
            divisions = max(1, math.ceil(length / .103))
            for i in range(1, divisions):
                pos = a + ab * (i / divisions)
                base = pa + (pb - pa) * (i / divisions) + .105 * height
                ends = (pos - direction * .008, pos + direction * .008)
                prism(mesh, IRON, *ends, (base, base), .016, height * .895, line[0])
        midpoint = (a + b) / 2
        lower, upper = min(pa, pb) - .025, max(pa, pb) + height
        colliders.append({
            'id': f'{feature}-{len(colliders)}', 'feature': feature, 'kind': 'barrier',
            'localCenter': [round(midpoint[0], 4), round((lower + upper) / 2, 4), round(midpoint[1], 4)],
            'halfExtents': [thickness / 2, round((upper - lower) / 2, 4), round(length / 2, 4)],
            'rotationYXZ': [0, math.atan2(direction[0], direction[1]), 0],
        })
    return colliders


def remove_old_faces(doc, blob, mesh, origin, scale, line, terrain, brick, payload, add_accessor):
    removed = 0
    removed_draws = 0
    materials = (CONCRETE, 'building.brick', 'road.separator') if brick else (CONCRETE, 'station.steel')
    lo, hi = line.min(axis=0) - .28, line.max(axis=0) + .28
    for part in mesh['primitives'][:]:
        material = doc['materials'][part['material']]['name']
        if material not in materials:
            continue
        vertices, ids = mesh_arrays(doc, blob, part, scale, origin)
        faces = vertices[ids, :3]
        xz = faces[:, :, PLAN]
        close = ((xz >= lo) & (xz <= hi)).all(axis=(1, 2))
        candidates = np.flatnonzero(close)
        if not len(candidates):
            continue
        distance = .27 if brick else (.082 if material == 'station.steel' else .195)
        candidates = candidates[path_offsets(xz[candidates], line).max(axis=1) < distance]
        keep = np.ones(len(ids), dtype=bool)
        for i in candidates:
            rel = np.array([v[1] - terrain(v[PLAN]) for v in faces[i]])
            if brick:
                old_profile = .67 < rel.max() < 3.1 and rel.min() > -.29
            elif material == CONCRETE:
                old_profile = .27 < rel.max() < .58 and rel.min() > -.25
            else:
                old_profile = rel.min() > .29 and rel.max() < 2.35
            if old_profile:
                keep[i] = False
        removed += int(np.count_nonzero(~keep))
        if not keep.any():
            mesh['primitives'].remove(part)
            removed_draws += 1
        elif not keep.all():
            remaining = np.ascontiguousarray(ids[keep].ravel())
            component = 5123 if remaining.itemsize == 2 else 5125
            part['indices'] = add_accessor(doc, payload, remaining, component, len(remaining), 'SCALAR', 34963)
    return removed, removed_draws


def apply_barriers(path, packet, tile, size, step, osm_path, survey, project, add_accessor, write_glb):
    doc, blob = read_glb(path)
    if doc.get('extras', {}).get('mappedBarriers'):
        raise ValueError(f'{path} already contains the surveyed barriers')
    parent = doc['nodes'][0]
    origin, scale = np.array(parent['translation']), np.array(parent['scale'])
    mesh = doc['meshes'][parent['mesh']]
    roads, support, water = SurfaceIndex(), SurfaceIndex(), SurfaceIndex()
    for part in mesh['primitives']:
        tag = doc['materials'][part['material']]['name']
        if tag in ROAD | SUPPORT | {'station.glass', 'road.cycleway', 'ground.paversA25'}:
            vertices, ids = mesh_arrays(doc, blob, part, scale, origin)
            surface = roads if tag in ROAD | {'road.cycleway'} else water if tag == 'station.glass' else support
            surface.add(vertices[ids, :3])
    for surface in (roads, support, water):
        surface.finalize()

    start = np.array([int(value) * size for value in tile.split('_')])

    def terrain(pos):
        return ground_at({tile: packet}, size, step, *(pos + start))

    def base_height(pos):
        base = terrain(pos)
        hits = support.heights(pos)
        hits = hits[(abs(hits - base) < .55)]
        return float(hits.max()) if len(hits) else base

    osm = ET.parse(osm_path).getroot()
    nodes = {n.get('id'): n for n in osm.findall('node')}
    profiles = load_registry()['profiles']
    payload = bytearray(blob)
    geometry = defaultdict(list)
    report = {}
    removed = 0
    removed_draws = 0
    for way_id, info in survey.items():
        way = osm.find(f"way[@id='{way_id}']")
        tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')} if way is not None else {}
        model = info['model']
        brick = model == 'brick-wall'
        if barrier_type(tags) != ('brick-wall' if brick else 'bar-fence'):
            raise ValueError(f'Confirm the mapped barrier type for {way_id}')
        line = []
        for ref in way.findall('nd'):
            n = nodes[ref.get('ref')]
            pos = np.asarray(project([float(n.get('lon')), float(n.get('lat'))])) - start
            if not line or np.linalg.norm(pos - line[-1]) >= .1:
                line.append(pos)
        line = np.asarray(line)
        if len(line) < 2 or not np.all((line > .30) & (line < size - .30)):
            raise ValueError(f'Barrier {way_id} requires a complete alignment inside its tile')
        profile = profiles[info['profile']]
        height = float(tags['height']) if 'height' in tags else profile['values']['referenceHeightM']
        if not math.isfinite(height) or height < .3:
            raise ValueError(f'Barrier {way_id} has an invalid height')
        for a, b in path_sections(line, .8):
            p = (a + b) / 2
            if roads.nearest(p, .22)[0] < .20 or np.any(abs(water.heights(p) - terrain(p)) < .20):
                raise ValueError(f'Barrier {way_id} intersects a carriageway or waterway')
        old_count, old_draws = remove_old_faces(doc, blob, mesh, origin, scale, line,
                                               terrain, brick, payload, add_accessor)
        removed += old_count
        removed_draws += old_draws
        feature = f'barrier-osm-{way_id}'
        physics = build_feature(geometry, line, height, model, base_height, feature)
        packet['physics'].extend(physics)
        report[way_id] = {'profile': info['profile'], 'model': model, 'heightM': height,
                          'heightSource': 'OSM' if 'height' in tags else 'historical-reference',
                          'lengthM': round(np.linalg.norm(np.diff(line, axis=0), axis=1).sum(), 3),
                          'replacedFaces': old_count, 'colliders': len(physics)}

    material_specs = {
        IRON: {'baseColorFactor': [.035, .043, .048, 1.], 'metallicFactor': .40, 'roughnessFactor': .62},
        BRICK: {'baseColorFactor': [.46, .22, .15, 1.], 'metallicFactor': 0., 'roughnessFactor': .86},
    }
    palette = {m['name']: i for i, m in enumerate(doc['materials'])}
    for material, faces in geometry.items():
        if material not in palette:
            palette[material] = len(doc['materials'])
            doc['materials'].append({'name': material, 'pbrMetallicRoughness': material_specs[material]})
        part = {'material': palette[material], 'mode': 4}
        append_geometry(doc, payload, part, np.concatenate(faces), origin, scale, add_accessor)
        mesh['primitives'].append(part)
    doc.setdefault('extras', {})['mappedBarriers'] = report
    write_glb(path, doc, compact_views(doc, payload))
    return sum(len(f) for f in geometry.values()) - removed, len(geometry) - removed_draws, report


def main():
    from pack_tiles import add_accessor, read_json, world_xz, write_glb, write_json

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--tile', required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error('write the updated tile to a separate staging directory')
    corridor = ROOT / 'src/prep/corridor'
    survey = read_json(corridor / 'barrier-survey.json')[args.tile]
    frame = read_json(corridor / 'contract.json')['frame']
    manifest = read_json(args.source / 'index.json')
    entry = manifest['tiles'][args.tile]
    args.destination.mkdir(parents=True, exist_ok=True)
    mesh = args.destination / entry['mesh']
    shutil.copyfile(args.source / entry['mesh'], mesh)
    packet = read_json(args.source / entry['data'])
    faces, draws, report = apply_barriers(mesh, packet, args.tile, manifest['tileSize'], manifest['groundStep'],
                                          ROOT / f'osm/candelaria_{args.tile}.osm', survey,
                                          lambda p: world_xz(p, frame), add_accessor, write_glb)
    entry['triangles'] += faces
    entry['draws'] += draws
    write_json(args.destination / entry['data'], packet)
    write_json(args.destination / 'index.json', manifest)
    if any(item['model'] == 'brick-wall' for item in survey.values()):
        install_texture(ROOT, args.destination)
    print(f'{args.tile}: {faces:+} triangles, {draws:+} draws, {report}')


if __name__ == '__main__':
    main()
