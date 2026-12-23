"""Bake modular paver maps and apply them to mapped sidewalk surfaces."""
from argparse import ArgumentParser
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import area, compact_views, intersection, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb
from standards import load_registry


ROOT = Path(__file__).resolve().parents[3]
MATERIAL = 'ground.paversA25'
MODULE_PROFILE = 'bogota-sidewalk-modules-2018'
LAYING_PROFILE = 'idu-paver-laying'
REPEAT_M = 1.6


def paver_cells(x, y, short, pattern):
    """Return each sample's module origin and orientation on the paver lattice."""
    i, j = np.floor(x / short).astype(int), np.floor(y / short).astype(int)
    if pattern == 'herringbone':
        band = (i - j) % 4
        return i - (band == 1), j - (band == 2), band >= 2
    if pattern == 'basketweave':
        vertical = (i // 2 + j // 2) % 2 == 1
        return i - np.where(vertical, 0, i % 2), j - np.where(vertical, j % 2, 0), vertical
    offset = j % 2 if pattern == 'running-bond' else 0
    return (i - offset) // 2 * 2 + offset, j, np.zeros_like(i, dtype=bool)


def bake_maps(destination, pattern='herringbone', finish='concrete', module='A25'):
    """Rasterize a metric, periodic bond with independent PBR channels."""
    from PIL import Image

    registry = load_registry()['profiles']
    long, short = [n / 1000 for n in registry[MODULE_PROFILE]['values'][module]]
    square = math.isclose(long, short)
    laying = registry[LAYING_PROFILE]['values']
    if pattern not in laying['patterns'] or (square and pattern != 'grid') or (
            not square and not math.isclose(long, short * 2)):
        raise ValueError('Choose a supported module and laying pattern')
    joint = (laying['jointMinimumM'] + laying['jointMaximumM']) / 2
    size = 1024
    pixel = REPEAT_M / size
    coord = (np.arange(size) + .5) * pixel
    x, y = np.meshgrid(coord, coord)
    if square:
        i, j = np.floor(x / short).astype(int), np.floor(y / short).astype(int)
        vertical = np.zeros_like(i, dtype=bool)
    else:
        i, j, vertical = paver_cells(x, y, short, pattern)
    lx, ly = x - i * short, y - j * short
    edge = np.minimum.reduce([lx, ly, np.where(vertical, short, long) - lx,
                              np.where(vertical, long, short) - ly])
    bevel = np.clip((edge - joint / 2) / .004, 0, 1)
    bevel = bevel**2 * (3 - 2 * bevel)

    rng = np.random.default_rng(539307005)
    cells = round(REPEAT_M / short)
    paver = rng.normal(0, .035, (cells, cells))[j % cells, i % cells]
    grain = rng.normal(0, 1, (size, size))
    broad = np.sin(math.tau * (3 * x + 5 * y) / REPEAT_M)
    color = np.array([161, 151, 137] if finish == 'concrete' else [173, 98, 71])
    face = color * (1 + paver[..., None] + .013 * broad[..., None]) + 3.2 * grain[..., None]
    mortar = np.array([109, 102, 91]) + grain[..., None] * 2.4
    albedo = mortar + (face - mortar) * bevel[..., None]
    pores = np.sin(math.tau * (83 * x + 23 * y) / REPEAT_M) * np.sin(math.tau * 67 * y / REPEAT_M)
    relief = .001 + .004 * bevel + bevel * (paver * .003 + pores * .000075)
    roughness = np.clip(.92 - .13 * bevel + .012 * pores, .72, .99)

    dx = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) / (2 * pixel)
    dy = (np.roll(relief, -1, axis=0) - np.roll(relief, 1, axis=0)) / (2 * pixel)
    normals = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    destination.mkdir(parents=True, exist_ok=True)
    basename = 'A25_adoquin_rectangular' if finish == 'concrete' else 'rectangular_clay'
    if square:
        basename = f'square_{finish}'
    if pattern != 'herringbone':
        basename += '_' + pattern
    Image.fromarray(np.uint8(np.clip(albedo, 0, 255))).save(destination / f'{basename}_albedo.jpg',
                                                            quality=94, subsampling=0)
    normal_image = Image.fromarray(np.uint8(np.round((normals + 1) * 127.5)))
    normal_image.quantize(colors=256, dither=Image.Dither.NONE).save(destination / f'{basename}_normal.png')
    Image.fromarray(np.uint8(np.round(roughness * 255))).save(destination / f'{basename}_roughness.png')
    Image.fromarray(np.uint8(np.round(np.clip(relief / .006, 0, 1) * 255))).save(
        destination / f'{basename}_height.png')


def split_face(face, planes):
    """Split an existing face into the selected surface and its untouched border."""
    if not intersection(face, planes):
        return [], [face]
    outside = []
    inside = face
    for plane in planes:
        plane = plane[None, :]
        remainder = intersection(inside, -plane)
        if area(remainder) > 1e-8:
            outside.append(remainder)
        inside = intersection(inside, plane)
    return inside, outside


def triangles(polygon):
    return [np.array([polygon[0], polygon[i], polygon[i + 1]]) for i in range(1, len(polygon) - 1)
            if area([polygon[0], polygon[i], polygon[i + 1]]) > 1e-8]


def apply_paving(mesh_path, tile, size, osm_path, survey, project, add_accessor, write_glb):
    way_id = survey['way']
    if survey['module'] != 'A25' or survey['pattern'] != 'herringbone':
        raise ValueError('The packed surface recipe is A25 concrete herringbone')
    osm = ET.parse(osm_path).getroot()
    way = osm.find(f"way[@id='{way_id}']")
    tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')} if way is not None else {}
    if tags.get('surface') != 'paving_stones' or tags.get('highway') != 'footway':
        raise ValueError(f'Confirm the paved footway in OpenStreetMap for {way_id}')
    nodes = {node.get('id'): node for node in osm.findall('node')}
    tx, tz = (int(value) * size for value in tile.split('_'))
    points = []
    for nd in way.findall('nd'):
        node = nodes[nd.get('ref')]
        x, z = project([float(node.get('lon')), float(node.get('lat'))])
        points.append(np.array([x - tx, z - tz]))
    if len(points) != 2:
        raise ValueError(f'The paving survey for {way_id} must have one straight segment')
    start, end = points
    tangent = (end - start) / np.linalg.norm(end - start)
    normal = np.array([-tangent[1], tangent[0]])
    half_width = survey['halfWidthM']
    # Match the raised sidewalk ribbon already present in the compiled tile.
    # A small boundary allowance absorbs the packed mesh's quantization.
    width = half_width + .012
    planes = np.array([[*v, offset] for v, offset in (
        ((tangent[0], 0, tangent[1]), -tangent @ start + .012),
        ((-tangent[0], 0, -tangent[1]), tangent @ end + .012),
        ((normal[0], 0, normal[1]), -normal @ start + width),
        ((-normal[0], 0, -normal[1]), normal @ start + width),
    )])
    angle = math.radians(survey['angleToPathDeg'])
    u = tangent * math.cos(angle) + normal * math.sin(angle)
    v = tangent * math.sin(angle) - normal * math.cos(angle)

    doc, blob = read_glb(mesh_path)
    if doc.get('extras', {}).get('sidewalkPaving'):
        raise ValueError(f'{mesh_path} already has the surveyed paver treatment')
    node = doc['nodes'][0]
    mesh = doc['meshes'][node['mesh']]
    payload = bytearray(blob)
    paved = []
    delta_triangles = 0
    delta_draws = 0
    lo, hi = np.minimum(start, end) - width * 2, np.maximum(start, end) + width * 2
    for primitive in mesh['primitives'][:]:
        if doc['materials'][primitive['material']]['name'] != 'ground.sidewalk':
            continue
        vertices, ids = mesh_arrays(doc, blob, primitive, np.array(node['scale']), np.array(node['translation']))
        faces = vertices[ids]
        centers = faces[:, :, [0, 2]]
        candidates = np.flatnonzero(
            (faces[:, :, 4].mean(axis=1) > .85)
            & (centers.max(axis=1) >= lo).all(axis=1)
            & (centers.min(axis=1) <= hi).all(axis=1)
        )
        kept = np.ones(len(faces), dtype=bool)
        borders = []
        for i in candidates:
            face, outside = split_face(faces[i], planes)
            new_faces = triangles(face)
            if not new_faces:
                continue
            kept[i] = False
            paved.extend(new_faces)
            for fragment in outside:
                borders.extend(triangles(fragment))
        if kept.all():
            continue
        rest = np.concatenate([faces[kept], np.asarray(borders).reshape(-1, 3, 8)])
        delta_triangles += len(rest) - len(faces)
        if len(rest):
            append_geometry(doc, payload, primitive, rest.reshape(-1, 8),
                            np.array(node['translation']), np.array(node['scale']), add_accessor)
        else:
            mesh['primitives'].remove(primitive)
            delta_draws -= 1
    if not paved:
        raise ValueError(f'No raised sidewalk surface matched {way_id} in tile {tile}')
    surface = np.concatenate(paved)
    surface[:, 6:] = (surface[:, [0, 2]] - start) @ np.column_stack([u, v]) / REPEAT_M
    material = len(doc['materials'])
    doc['materials'].append({'name': MATERIAL, 'pbrMetallicRoughness': {
        'baseColorFactor': [.36, .31, .26, 1], 'roughnessFactor': 1., 'metallicFactor': 0.}})
    primitive = {'material': material, 'mode': 4}
    append_geometry(doc, payload, primitive, surface, np.array(node['translation']),
                    np.array(node['scale']), add_accessor)
    mesh['primitives'].append(primitive)
    doc.setdefault('extras', {})['sidewalkPaving'] = {
        'osmWay': way_id, 'module': survey['module'], 'pattern': survey['pattern'],
        'angleToPathDeg': survey['angleToPathDeg'], 'repeatM': REPEAT_M,
        'profiles': [MODULE_PROFILE, LAYING_PROFILE],
    }
    write_glb(mesh_path, doc, compact_views(doc, payload))
    return delta_triangles + len(paved), delta_draws + 1


def main():
    import shutil
    from pack_tiles import add_accessor, read_json, world_xz, write_glb, write_json

    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    textures = commands.add_parser('textures')
    textures.add_argument('destination', type=Path)
    textures.add_argument('--pattern', default='herringbone',
                          choices=('herringbone', 'running-bond', 'basketweave', 'grid'))
    textures.add_argument('--finish', default='concrete', choices=('concrete', 'clay'))
    textures.add_argument('--module', default='A25', choices=('A20', 'A25', 'A27'))
    rebuild = commands.add_parser('rebuild')
    rebuild.add_argument('source', type=Path)
    rebuild.add_argument('destination', type=Path)
    rebuild.add_argument('--tile', required=True)
    args = parser.parse_args()
    if args.command == 'textures':
        bake_maps(args.destination, args.pattern, args.finish, args.module)
        return

    if args.source.resolve() == args.destination.resolve():
        parser.error('write the updated tile to a separate staging directory')
    corridor = ROOT / 'src/prep/corridor'
    survey = read_json(corridor / 'paving-survey.json')[args.tile]
    frame = read_json(corridor / 'contract.json')['frame']
    manifest = read_json(args.source / 'index.json')
    entry = manifest['tiles'][args.tile]
    args.destination.mkdir(parents=True, exist_ok=True)
    mesh = args.destination / entry['mesh']
    shutil.copyfile(args.source / entry['mesh'], mesh)
    faces, draws = apply_paving(mesh, args.tile, manifest['tileSize'],
                                ROOT / f'osm/candelaria_{args.tile}.osm', survey,
                                lambda p: world_xz(p, frame), add_accessor, write_glb)
    entry['triangles'] += faces
    entry['draws'] += draws
    shutil.copyfile(args.source / entry['data'], args.destination / entry['data'])
    write_json(args.destination / 'index.json', manifest)
    bake_maps(args.destination / 'textures')
    print(f'{args.tile} OSM way {survey["way"]}: {faces:+} triangles, {draws:+} draws')


if __name__ == '__main__':
    main()
