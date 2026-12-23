"""Reconcile the original downtown road chunks at every rendering distance."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, intersection, mesh_arrays, remove_covered, road_masks
from junction_paint import JunctionPaint, junctions
from lane_finish import append_geometry
from pavement_layers import replace_faces, weld_pavement_faces
from roadside_fixtures import read_glb


PAVEMENT = {'m7': 0, 'm6': 1, 'm5': 2}  # Busway, main carriageway, local asphalt.
PEDESTRIAN = {'m10', 'm12'}
PAINT = 'm9'
MARKER = 'legacyRoadSurfaceCleanup'
PLAN = [0, 2]


def downtown_parts(document, binary, bounds):
    low, high = map(np.asarray, (bounds[::2], bounds[1::2]))
    for node in document['nodes']:
        if not node.get('name', '').startswith('chunk|roads|') or 'mesh' not in node:
            continue
        mesh = document['meshes'][node['mesh']]
        for part in mesh['primitives']:
            tag = document['materials'][part['material']]['name']
            if tag not in PAVEMENT and tag not in PEDESTRIAN and tag != PAINT:
                continue
            vertices, indices = mesh_arrays(document, binary, part, np.ones(3), np.zeros(3))
            flat = vertices[:, PLAN]
            if np.any(flat.max(axis=0) < low - 10) or np.any(flat.min(axis=0) > high + 10):
                continue
            yield node['name'].rsplit('|', 1)[-1], tag, mesh['primitives'], part, vertices[indices]


def clip_footways(faces, geos, cutters, grid):
    remaining = []
    count = 0
    for face in faces:
        xyz = face[:, :3]
        low, high = xyz.min(axis=0), xyz.max(axis=0)
        neighbors = {i for key in bins(low[PLAN], high[PLAN]) for i in grid.get(key, ())}
        hits = []
        for i in sorted(neighbors):
            left, right, base, top, planes = cutters[i]
            if high[1] < base + .016 or low[1] > top + .22:
                continue
            if np.any(left > high[PLAN]) or np.any(right < low[PLAN]):
                continue
            if area(hit := intersection(face, planes)) > .002:
                hits.append(hit)
        replacement = remove_covered(geos, face, hits, min_cut=.004) if hits else None
        if replacement is None:
            remaining.append(face)
        else:
            count += 1
            remaining.extend(replacement)
    return np.asarray(remaining).reshape(-1, 3, 8), count


def discard_clipped_legacy_chunks(doc, bounds):
    """Release T2 chunks already hidden by the game."""
    for node in doc['nodes']:
        if (not node.get('name', '').startswith('chunk|') or 'mesh' not in node
                or any(key in node for key in ('matrix', 'rotation', 'translation', 'scale'))):
            continue
        if node['name'].startswith('chunk|vehicles|'):
            # The traffic system supplies these vehicles at runtime.
            node.pop('mesh')
            continue
        parts = doc['meshes'][node['mesh']]['primitives']
        positions = [doc['accessors'][part['attributes']['POSITION']] for part in parts]
        if not positions or any('min' not in acc or 'max' not in acc for acc in positions):
            continue
        low = np.min([acc['min'] for acc in positions], axis=0)[PLAN]
        high = np.max([acc['max'] for acc in positions], axis=0)[PLAN]
        if np.any(high < bounds[::2]) or np.any(low > bounds[1::2]):
            node.pop('mesh')
    surviving = sorted({node['mesh'] for node in doc['nodes'] if 'mesh' in node})
    remap = {old: i for i, old in enumerate(surviving)}
    doc['meshes'] = [doc['meshes'][i] for i in surviving]
    for node in doc['nodes']:
        if 'mesh' in node:
            node['mesh'] = remap[node['mesh']]


def compact_legacy_buffers(doc, binary):
    """Keep texture bytes and shared views while discarding replaced meshes."""
    accessors = doc['accessors']
    indirect = {'EXT_meshopt_compression', 'KHR_draco_mesh_compression', 'EXT_mesh_gpu_instancing'}
    if (doc.get('skins') or doc.get('animations') or indirect.intersection(doc.get('extensionsUsed', ()))
            or any('sparse' in accessor for accessor in accessors)):
        return binary
    refs = []
    for mesh in doc['meshes']:
        for part in mesh['primitives']:
            refs.extend((part['attributes'], *part.get('targets', ())))
            refs.append({key: part[key] for key in ('indices',) if key in part})
    used = sorted({i for ref in refs for i in ref.values()})
    mapping = {old: new for new, old in enumerate(used)}
    for mesh in doc['meshes']:
        for part in mesh['primitives']:
            for fields in (part['attributes'], *part.get('targets', ())):
                for key in fields:
                    fields[key] = mapping[fields[key]]
            if 'indices' in part:
                part['indices'] = mapping[part['indices']]
    doc['accessors'] = [accessors[i] for i in used]
    resources = doc['accessors'] + doc.get('images', [])
    views = doc['bufferViews']
    consumers = defaultdict(list)
    for resource in resources:
        if 'bufferView' in resource:
            consumers[resource['bufferView']].append(resource)
    used_views = sorted(consumers)
    view_mapping = {old: new for new, old in enumerate(used_views)}
    doc['bufferViews'] = [views[i] for i in used_views]
    sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    components = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
    packed = bytearray()
    for old in used_views:
        view = views[old]
        start, length = view.get('byteOffset', 0), view['byteLength']
        packed.extend(b'\0' * (-len(packed) % 4))
        view['byteOffset'] = len(packed)
        attached = consumers[old]
        for resource in attached:
            resource['bufferView'] = view_mapping[old]
        if any(resource.get('type') not in components for resource in attached):
            packed.extend(memoryview(binary)[start:start + length])
            continue
        ranges = []
        for resource in attached:
            begin = resource.get('byteOffset', 0)
            unit = sizes[resource['componentType']] * components[resource['type']]
            end = begin + view.get('byteStride', unit) * (resource['count'] - 1) + unit
            ranges.append((begin // 4 * 4, min((end + 3) // 4 * 4, length), resource, begin))
        end_of_range = 0
        for left, right, accessor, begin in sorted(ranges, key=lambda span: span[:2]):
            if left >= end_of_range:
                new_start = len(packed) - view['byteOffset']
                kept_start = left
            if right > end_of_range:
                packed.extend(memoryview(binary)[start + max(left, end_of_range):start + right])
                end_of_range = right
            accessor['byteOffset'] = new_start + begin - kept_start
        view['byteLength'] = len(packed) - view['byteOffset']
    return packed


def clean_tier(paths, paint, bounds, add_accessor, write_glb):
    documents, parts = [], []
    cells = defaultdict(dict)
    for path in paths:
        document, binary = read_glb(path)
        if document.get('extras', {}).get(MARKER):
            raise ValueError(f'Use the original inputs for the whole tier, including {path}')
        index = len(documents)
        documents.append((path, document, binary))
        for cell, tag, parent, part, faces in downtown_parts(document, binary, bounds):
            if tag in PAVEMENT:
                cells[cell][len(parts)] = (PAVEMENT[tag], faces)
            parts.append((index, cell, tag, parent, part, faces))

    updates, coverage = {}, {}
    for cell, layers in cells.items():
        # Older ramp and approach draws have independent rendering rules.
        # Only use pavement in the same draw as a replacement for a face.
        for index, layer in layers.items():
            updates.update(weld_pavement_faces({index: layer}))
        roads = np.concatenate([faces[:, :, :3] for _, faces in layers.values()])
        coverage[cell] = road_masks(roads, .016, .22)
    geos = PlanarGeometry()
    binaries, counts = {}, {}
    for i, (index, cell, tag, parent, part, faces) in enumerate(parts):
        if i in updates:
            remaining = replace_faces(faces, updates[i])
            changed, kind = len(updates[i]), 'pavement'
        elif tag in PEDESTRIAN and cell in coverage:
            remaining, changed = clip_footways(faces, geos, *coverage[cell])
            kind = 'footways'
        elif tag == PAINT:
            remaining, changed = paint.clear(faces)
            kind = 'paint'
        else:
            continue
        if not changed:
            continue
        _, doc, source = documents[index]
        if index not in binaries:
            binaries[index] = bytearray(source)
            counts[index] = Counter()
        counts[index][kind] += changed
        counts[index]['delta'] += len(remaining) - len(faces)
        if len(remaining):
            append_geometry(doc, binaries[index], part, remaining.reshape(-1, 8),
                            np.zeros(3), np.ones(3), add_accessor)
        else:
            parent.remove(part)

    applied = []
    for index, binary in binaries.items():
        path, doc, _ = documents[index]
        if any(not mesh['primitives'] for mesh in doc['meshes']):
            surviving = [i for i, mesh in enumerate(doc['meshes']) if mesh['primitives']]
            mapping = {old: new for new, old in enumerate(surviving)}
            doc['meshes'] = [doc['meshes'][i] for i in surviving]
            for node in doc['nodes']:
                if 'mesh' in node and (old := node.pop('mesh')) in mapping:
                    node['mesh'] = mapping[old]
        if path.name == 'world.glb':
            discard_clipped_legacy_chunks(doc, bounds)
        doc.setdefault('extras', {})[MARKER] = dict(counts[index])
        write_glb(path, doc, compact_legacy_buffers(doc, binary), compress=False)
        applied.append((path, counts[index]))
    return applied


def main():
    from pack_tiles import DOWNTOWN_BOUNDS, add_accessor, read_json, world_xz, write_glb, write_json

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('assets', type=Path, help='staged build/assets with the original legacy meshes')
    parser.add_argument('survey', type=Path, help='packed corridor with surveyed lanes')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    frame = read_json(root / 'src/prep/corridor/contract.json')['frame']
    meta = read_json(args.assets / 'world_meta.json')
    chunk_size = meta['chunkSize']
    centers = {item['cell']: item for item in meta['tiers']['cells']}
    xmin, xmax, zmin, zmax = DOWNTOWN_BOUNDS
    cells = [cell for cell, item in centers.items()
             if xmin - chunk_size <= item['center'][0] <= xmax + chunk_size
             and zmin - chunk_size <= item['center'][1] <= zmax + chunk_size]
    marks = {}
    directory = args.survey
    manifest = read_json(directory/'index.json')
    size = manifest['tileSize']
    for tile, spec in manifest['tiles'].items():
        ox, oz = (int(value) * size for value in tile.split('_'))
        if ox > xmax or ox + size < xmin or oz > zmax or oz + size < zmin:
            continue
        lanes = read_json(directory/spec['data'])['lanes']
        osm = root / f'osm/candelaria_{tile}.osm'
        for point, y, radius in junctions(osm, lambda p: world_xz(p, frame), lanes,
                                         lambda x, z: meta['groundY'] if xmin <= x <= xmax and zmin <= z <= zmax else None):
            marks[tuple(np.round(point, 2))] = (point, y, radius)
    paint = JunctionPaint(marks.values())
    counts = Counter()
    for tier in range(3):
        paths = ([args.assets / 'world.glb'] if tier == 2 else
                 [args.assets / 'chunks' / f't{tier}' / f'{cell}.glb' for cell in cells])
        touched = clean_tier((path for path in paths if path.is_file()), paint, DOWNTOWN_BOUNDS, add_accessor, write_glb)
        for path, metrics in touched:
            if tier == 2:
                meta['tiers']['worldBytes'] = path.stat().st_size
            else:
                centers[path.stem]['tris'][tier] += metrics['delta']
                centers[path.stem]['bytes'][tier] = path.stat().st_size
            meta['tiers']['stats'][f'T{tier}']['roads'] += metrics['delta']
            counts.update(metrics)
            print(tier, path.name, dict(metrics), flush=True)
    write_json(args.assets / 'world_meta.json', meta)
    from carrera33_paving import apply as reconcile_turns
    reconcile_turns(args.assets, root / 'osm', lambda p: world_xz(p, frame), add_accessor, write_glb)
    # A standalone corridor pack is assembled separately from these meshes.
    import eldorado_approach as dorado
    if dorado.TILE in manifest['tiles']:
        packet = read_json(directory / manifest['tiles'][dorado.TILE]['data'])
        approach = dorado.model(root, manifest, {dorado.TILE: packet}, lambda p: world_xz(p, frame))
        dorado.station(args.assets, approach, add_accessor, write_glb)
    print('TOTAL', dict(counts))


if __name__ == '__main__':
    main()
