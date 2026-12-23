"""Apply the mapped asphalt to the staged S46 deck without changing collision geometry."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree

import numpy as np

from mapped_busway_crossing import ASSETS, ROOT, nearest, way_chain
from pack_tiles import add_accessor, tile_origin, write_glb, write_json
from preview_bridge_profiles import stage_paths
from roadside_fixtures import glb_values, read_glb


ASPHALT = 'road.busway.asphalt'


def geometry_digest(doc, binary):
    """Hash the positions, topology and normals that the stage must preserve."""
    digest = sha256()
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            digest.update(doc['materials'][primitive['material']]['name'].encode())
            for accessor in (primitive['attributes']['POSITION'], primitive['attributes']['NORMAL'], primitive['indices']):
                entry = doc['accessors'][accessor]
                view = doc['bufferViews'][entry['bufferView']]
                offset = view.get('byteOffset', 0)
                digest.update(json.dumps(entry, sort_keys=True).encode())
                digest.update(binary[offset:offset + view['byteLength']])
    return digest.hexdigest()


def scoped_top(positions, profile):
    """Match one complete replacement strip, rejecting adjacent stock deck primitives."""
    low, high = profile.min(axis=0), profile.max(axis=0)
    reach = np.asarray([3.05, .25, 3.05])
    if np.any(positions.min(axis=0) < low - reach) or np.any(positions.max(axis=0) > high + reach):
        return False
    if np.linalg.norm(np.ptp(positions[:, [0, 2]], axis=0)) < .93 * np.linalg.norm(np.ptp(profile[:, [0, 2]], axis=0)):
        return False
    return all(nearest(point, profile[:, [0, 2]])[0] <= 3.05 for point in positions[::12, [0, 2]])


def set_uv(doc, payload, part, points):
    # The neighboring packed busway asphalt already uses game-world X and Z.
    uv = np.ascontiguousarray(points[:, [0, 2]], dtype=np.float32)
    part['attributes']['TEXCOORD_0'] = add_accessor(doc, payload, uv, 5126, len(uv), 'VEC2', 34962)


def surface_decks(source, output, origin, profiles, approach, gap_faces):
    doc, buffer = read_glb(source)
    extras = doc.get('extras', {})
    if not extras.get('surveyedBuswayDeparture') or not extras.get('surveyedBuswayNorthernAscent'):
        raise ValueError('The selected mesh is not the measured S46 crossing stage')
    original_geometry = geometry_digest(doc, buffer)
    node = doc['nodes'][0]
    parts = doc['meshes'][node['mesh']]['primitives']
    payload = bytearray(buffer)
    positions = [glb_values(doc, buffer, part['attributes']['POSITION']) * node['scale']
                 + node['translation'] + origin for part in parts]
    names = [doc['materials'][part['material']]['name'] for part in parts]
    if ASPHALT not in names:
        raise ValueError('There is no adjoining packed busway asphalt to match')
    selected = []
    for profile in profiles:
        matches = [i for i, points in enumerate(positions) if names[i] == 'bridge.deck' and scoped_top(points, profile)]
        if len(matches) != 1:
            raise ValueError(f'Expected a unique verified deck strip, found {matches}')
        selected.extend(matches)
    original = parts[selected[0]]['material']
    material = deepcopy(doc['materials'][original])
    material.setdefault('extras', {})['corridorSurface'] = ASPHALT
    material_index = len(doc['materials'])
    doc['materials'].append(material)
    for i in selected:
        parts[i]['material'] = material_index
        set_uv(doc, payload, parts[i], positions[i])
    gap = []
    if gap_faces:
        for i, (name, points, part) in enumerate(zip(names, positions, parts)):
            if name != ASPHALT or doc['accessors'][part['indices']]['count'] != gap_faces * 3:
                continue
            if all(nearest(point, approach)[0] < 2.0 for point in points[:, [0, 2]]):
                gap.append(i)
        if len(gap) != 1:
            raise ValueError('Could not identify the measured at-grade gap fill')
        set_uv(doc, payload, parts[gap[0]], positions[gap[0]])
    write_glb(output, doc, payload)
    written, binary = read_glb(output)
    if geometry_digest(written, binary) != original_geometry:
        raise ValueError('The texture pass changed packed geometry or collision material names')
    return {'geometrySHA256': original_geometry, 'texturedBridgePrimitives': selected,
            'texturedAtGradePrimitives': gap, 'texture': ASPHALT, 'collisionMaterial': 'bridge.deck'}


def material_hook(source):
    # Apply the reviewed cbee6b0 hook to the frozen preview runtime only.
    changes = {
        '        if (useSurfaces && SURFACES[material.name]) this.applySurfaceTexture(material);':
            '        const surface = material.userData?.corridorSurface || material.name;\n'
            '        if (useSurfaces && SURFACES[surface]) this.applySurfaceTexture(material, surface);',
        '    applySurfaceTexture(material) {\n      const [image, width, length, tint, normal, roughness] = SURFACES[material.name];':
            '    applySurfaceTexture(material, surface = material.name) {\n'
            '      const [image, width, length, tint, normal, roughness] = SURFACES[surface];',
    }
    for original, replacement in changes.items():
        if replacement in source:
            continue
        if source.count(original) != 1:
            raise ValueError('The frozen build does not match the reviewed deck material hook')
        source = source.replace(original, replacement)
    return source


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--crossing-stage', type=Path, required=True)
    parser.add_argument('--survey-report', type=Path, required=True)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    base, stage = args.crossing_stage.resolve(), args.stage.resolve()
    if stage.exists() or base in stage.parents:
        parser.error('Use a new preview directory outside the crossing stage')
    evidence = json.loads((base / 'active-crossing.json').read_bytes())
    report = json.loads(args.survey_report.read_bytes())
    if sha256(args.survey.read_bytes()).hexdigest() != report['sourceSHA256'] or evidence['baseMesh'] != report['packedMeshSHA256']:
        raise ValueError('The survey, geometry stage and departure report do not agree')
    frame = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())['frame']
    chain = way_chain(ElementTree.parse(args.survey).getroot(), evidence['relation'], evidence['ways'], frame)
    surfaces = [row[3].get('surface') for row in chain]
    if surfaces != ['concrete', 'asphalt', 'asphalt', 'asphalt']:
        raise ValueError(f'The archived concrete-to-asphalt transition changed: {surfaces}')
    source = base / 'game'
    target = stage / 'game'
    target.mkdir(parents=True)
    tile = evidence['tile']
    stage_paths(source, target, {tile})
    assets = source / ASSETS
    destination = target / ASSETS
    for name in ('index.json', f'{tile}.json'):
        copyfile(assets / name, destination / name)
    manifest = json.loads((assets / 'index.json').read_bytes())
    ox, oz = tile_origin(tile, manifest['tileSize'])
    runtime = target / 'build/corridor-runtime.js'
    script = material_hook((source / 'build/corridor-runtime.js').read_text(encoding='utf-8'))
    runtime.unlink()
    runtime.write_text(script, encoding='utf-8')
    path = f'{tile}.glb.gz'
    texture = surface_decks(assets / path, destination / path, np.asarray((ox, 0., oz)),
                           [np.asarray(evidence['north']), np.asarray(report['departureGeometryOnly']['profile'])],
                           chain[1][2], evidence['approachGapFaces'])
    texture.update(archivedWays=dict(zip(evidence['ways'], surfaces)), runtimeHook='cbee6b0')
    write_json(stage / 'texture-report.json', texture)
    print(f'Textured both asphalt deck strips with unchanged geometry in {target}', flush=True)


if __name__ == '__main__':
    main()
