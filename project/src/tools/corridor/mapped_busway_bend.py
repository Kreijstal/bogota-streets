"""Fit the outside of the surveyed Calle 92 busway bend in an isolated packed stage."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree

import numpy as np

from mapped_busway_crossing import ASSETS, ROOT, at, builder, mesh_levels, measures, nearest, way_chain, world_xz
from mapped_busway_stage import match_shell, stock_shell
from mapped_busway_texture import geometry_digest
from intersection_surfaces import mesh_arrays
from pack_tiles import add_accessor, tile_origin, write_glb, write_json
from preview_bridge_profiles import stage_paths
from roadside_fixtures import SurfaceIndex, glb_values, read_glb, read_surfaces


PLAN = [0, 2]
# Tapers follow the actual surveyed nodes. The offset is a playable fit from the
# recorded swept envelope and does not establish the original fascia coordinate.
BEND = {'4662328861': 0., '4662328860': .35, '9052507681': .35,
        '4662328859': .35, '9052507680': .18, '4662328858': 0.}


def displace(points, trace, span, stations, offsets):
    miter = np.asarray(builder.offset_polyline(trace.tolist(), 1.)) - trace
    moved = points.copy()
    for i, point in enumerate(points):
        _, station = nearest(point, trace)
        widen = float(np.interp(station, stations, offsets, left=0., right=0.))
        if not widen:
            continue
        center, outside = at(span, trace, station), at(span, miter, station)
        lateral = float((point - center) @ outside / (outside @ outside))
        # The full deck edge, parapet and outer soffit translate together.
        moved[i] += widen * np.clip(lateral / 2.15, 0., 1.) * outside
    return moved


def edit_faces(source, output, origin, trace, opposing, nodes):
    doc, buffer = read_glb(source)
    stock = stock_shell('751369462', trace, origin)
    protected = stock_shell('58075873', opposing, origin)
    node = doc['nodes'][0]
    translation, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    parts = doc['meshes'][node['mesh']]['primitives']
    payload = bytearray(buffer)
    span = measures(trace)
    stations = np.asarray([span[nodes.index(node)] for node in BEND])
    offsets = np.asarray(list(BEND.values()))
    changes = Counter()
    exposed = {key: SurfaceIndex() for key in ('deck', 'soffit', 'fascia', 'parapet', 'opposing')}
    for part in parts:
        name = doc['materials'][part['material']]['name']
        if name not in ('bridge.deck', 'road.separator', 'road.curb'):
            continue
        vertices, ids = mesh_arrays(doc, buffer, part, scale, translation)
        geometry = vertices[ids]
        neighbors = match_shell(geometry, protected[name], fascia=name != 'bridge.deck')
        if name == 'bridge.deck':
            exposed['opposing'].add(geometry[neighbors, :, :3] + origin)
        matched = match_shell(geometry, stock[name], fascia=name != 'bridge.deck') & ~neighbors
        xz = vertices[:, PLAN] + origin[PLAN]
        eligible = np.unique(ids[matched])
        shifted = xz.copy()
        shifted[eligible] = displace(xz[eligible], trace, span, stations, offsets)
        changed = np.linalg.norm(shifted - xz, axis=1) > 1e-5
        if not changed.any():
            continue
        touched = changed[ids].any(axis=1)
        if np.any(touched & ~matched):
            raise ValueError(f'The scoped bridge edge shares vertices with unrelated {name} faces')
        new = glb_values(doc, buffer, part['attributes']['POSITION']).astype(np.float32, copy=True)
        new[changed, 0] += (shifted[changed, 0] - xz[changed, 0]) / scale[0]
        new[changed, 2] += (shifted[changed, 1] - xz[changed, 1]) / scale[2]
        part['attributes']['POSITION'] = add_accessor(
            doc, payload, new, 5126, len(new), 'VEC3', 34962,
            [new.min(axis=0).tolist(), new.max(axis=0).tolist()])
        packed = new.astype(float) * scale + translation + origin
        faces = packed[ids[matched]]
        a, b, c = faces.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        horizontal = abs(normals[:, 1]) > .5 * np.linalg.norm(normals, axis=1)
        if name == 'bridge.deck':
            exposed['deck'].add(faces)
        elif name == 'road.separator':
            exposed['soffit'].add(faces[horizontal])
            exposed['fascia'].add(faces[~horizontal])
        else:
            exposed['parapet'].add(faces)
        changes[name] += int(touched.sum())
    if changes.keys() != {'bridge.deck', 'road.curb', 'road.separator'}:
        raise ValueError(f'The complete source-attributed bridge shell was not found: {changes}')
    for surface in exposed.values():
        surface.finalize()
    write_glb(output, doc, payload)
    return changes, exposed, stations


def bounds(surface, center, normal):
    occupied = [offset for offset in np.arange(2.2, 3.31, .005)
                if len(surface.heights(center + offset * normal))]
    if not occupied:
        raise ValueError('The fitted shell is missing an outer cross section')
    return float(max(occupied))


def verify(source, edited, origin, trace, stations, shell):
    original = mesh_levels(source, origin)['bridge.deck', 1]
    fixtures = {name: SurfaceIndex() for name in ('utility.pole', 'signal.parametric', 'bridge.footdeck',
                                                  'station.steel', 'vegetation.tree', 'building.facade')}
    roads = {name: SurfaceIndex() for name in ('road.trunk', 'road.busway', 'road.busway.asphalt',
                                              'road.asphalt', 'road.concrete')}
    read_surfaces(edited, origin, fixtures | roads)
    for surface in (fixtures | roads).values():
        surface.finalize()
    span = measures(trace)
    clear, gap = float('inf'), float('inf')
    fascia_gap, cap_gap = 0., 0.
    paved = []
    for station in np.arange(stations[0] + .25, stations[-1] - .15, .25):
        center = at(span, trace, station)
        tangent = at(span, trace, station + .01) - at(span, trace, station - .01)
        normal = np.asarray((-tangent[1], tangent[0])) / np.linalg.norm(tangent)
        outer = bounds(shell['deck'], center, normal)
        previous = bounds(original, center, normal)
        paved.append(outer - previous)
        soffit = bounds(shell['soffit'], center, normal)
        reach, _ = shell['fascia'].nearest(center + outer * normal, .08)
        fascia_gap = max(fascia_gap, reach)
        cap, _ = shell['parapet'].nearest(center + outer * normal, .08)
        cap_gap = max(cap_gap, cap)
        if not .27 < outer - soffit < .50:
            raise ValueError(f'The girder setback is discontinuous at station {station:.2f} m')
        for offset in np.linspace(previous, outer, 5):
            point = center + offset * normal
            deck = shell['deck'].heights(point)
            if not len(deck):
                continue
            y = float(max(deck))
            gap = min(gap, shell['opposing'].nearest(point, 10.)[0])
            for surface in roads.values():
                for road in surface.heights(point):
                    if road < y - .10:
                        clear = min(clear, y - .78 - float(road))
            for name, surface in fixtures.items():
                faces = surface.nearby(point, .05)
                candidates = faces[(faces[:, :, 1].min(axis=1) <= y + .95)
                                   & (faces[:, :, 1].max(axis=1) >= y - .78)]
                if len(candidates) and surface.nearest(point, .05)[0] < .05:
                    raise ValueError(f'{name} enters the estimated outside shell at {station:.2f} m')
    if not np.isfinite(clear + gap) or clear < 4.5 or gap < .25 or max(fascia_gap, cap_gap) > .035 or max(paved) < .32:
        raise ValueError(f'Outside fit failed clearance or continuity: {clear}, {gap}, {fascia_gap}, {cap_gap}, {max(paved)}')
    return {'extensionMaximumMetres': max(paved), 'lowestClearanceMetres': clear,
            'opposingPackedDeckClearanceMetres': gap, 'largestFasciaPlanJoinMetres': fascia_gap,
            'largestParapetPlanJoinMetres': cap_gap, 'wayStationRange': stations[[0, -1]].tolist()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--crossing-stage', required=True, type=Path)
    parser.add_argument('--texture-stage', required=True, type=Path)
    parser.add_argument('--survey', required=True, type=Path)
    parser.add_argument('--stage', required=True, type=Path)
    args = parser.parse_args()
    source = args.texture_stage.resolve() / 'game'
    target = args.stage.resolve() / 'game'
    if target.parent.exists() or source.parent in target.parents:
        parser.error('Use a new preview directory outside the texture stage')
    crossing = json.loads((args.crossing_stage / 'active-crossing.json').read_bytes())
    texture = json.loads((args.texture_stage / 'texture-report.json').read_bytes())
    if crossing['relation'] != '19550379' or crossing['tile'] != '3_-8':
        raise ValueError('The fit only covers the surveyed Calle 92 busway bend')
    survey = ElementTree.parse(args.survey).getroot()
    frame = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())['frame']
    _, _, (bridge, nodes, trace, tags), _ = way_chain(survey, crossing['relation'], crossing['ways'], frame)
    if bridge != '751369462' or tags.get('lanes') != '2' or tags.get('width') or tags.get('surface') != 'asphalt':
        raise ValueError('The archived bridge survey changed and needs a new outside fit')
    coords = {row.get('id'): world_xz((float(row.get('lon')), float(row.get('lat'))), frame)
              for row in survey.findall('node')}
    opposing = np.asarray([coords[row.get('ref')] for row in survey.find('./way[@id="58075873"]').findall('nd')])
    asset = source / ASSETS
    tile = crossing['tile']
    path = f'{tile}.glb.gz'
    if geometry_digest(*read_glb(asset / path)) != texture['geometrySHA256']:
        raise ValueError('The source no longer matches the verified texture preview')
    manifest = json.loads((asset / 'index.json').read_bytes())
    ox, oz = tile_origin(tile, manifest['tileSize'])
    origin = np.asarray((ox, 0., oz))
    builder.DEM = builder.DEMSampler(builder.DEM_PATH)
    target.mkdir(parents=True)
    stage_paths(source, target, {tile})
    result = target / ASSETS
    changes, shell, stations = edit_faces(asset / path, result / path, origin, trace, opposing, nodes)
    metrics = verify(asset / path, result / path, origin, trace, stations, shell)
    for name in ('index.json', f'{tile}.json'):
        copyfile(asset / name, result / name)
    write_json(target.parent / 'outside-fit.json', dict(metrics, faces=dict(changes),
               inputMesh=sha256((asset / path).read_bytes()).hexdigest(),
               outputMesh=sha256((result / path).read_bytes()).hexdigest(), nodes=BEND,
               exactFasciaSurveyed=False, activeLanes=1, archivedLanes=2))
    print(f'Checked the outside fit on {path} in {target}', flush=True)


if __name__ == '__main__':
    main()
