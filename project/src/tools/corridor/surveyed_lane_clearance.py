"""Remove raised fragments and duplicate pavement in surveyed travel lanes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from calle92_supports import fit_supports
from collision_footprints import PlanarGeometry
from intersection_surfaces import (
    area, bins, compact_views, intersection, lane_masks, mesh_arrays, remove_covered,
    road_masks, trim_overlays,
)
from lane_finish import append_geometry
from pavement_layers import PRIORITY
from regulatory_signage import path_data, position_at, tags
from roadside_fixtures import read_glb
from route_grade import ground_at


GRADE_TOLERANCE = .025
MARKER = 'surveyedLaneClearance'
PLAN = [0, 2]


def clearance_lane(packet, tile, size, step, osm, survey, project):
    root = ET.parse(osm).getroot()
    way = next(w for w in root.findall('way') if w.get('id') == survey['way'])
    way_tags = tags(way)
    if way_tags.get('oneway') != 'yes' or way_tags.get('bridge', 'no') != 'no':
        raise ValueError(f'Confirm the at-grade directional approach on way {survey["way"]}')
    if not any(lane['id'].startswith(f'lane-{tile}-way-{survey["way"]}-') for lane in packet['lanes']):
        raise ValueError(f'No packed traffic lane for way {survey["way"]}')
    refs = [node.get('ref') for node in way.findall('nd')]
    offset = np.array([int(value) * size for value in tile.split('_')])
    nodes = {
        n.get('id'): np.asarray(project([float(n.get('lon')), float(n.get('lat'))])) - offset
        for n in root.findall('node') if n.get('id') in refs
    }
    points = np.array([nodes[ref] for ref in refs])
    stations = path_data(points)[2]
    first, last = survey['stationsM']
    if not 0 <= first < last <= stations[-1]:
        raise ValueError(f'Clearance limits exceed surveyed way {survey["way"]}')
    anchors = []
    cuts = sorted(set([first, last, *stations[(stations > first) & (stations < last)],
                       *np.arange(first + 3., last, 3.)]))
    for station in cuts:
        point, _ = position_at(points, stations, station)
        height = ground_at({tile: packet}, size, step, *(point + offset))
        if height is None:
            raise ValueError(f'No surveyed grade for {survey["way"]} at {station} m')
        anchors.append([point[0], height, point[1]])
    return {'kind': 'traffic-lane', 'localCenterline': anchors}


def weld_lane_pavement(path, lane, half_width, add_accessor, write_glb):
    """Apply the existing surface priority to triangles within one lane footprint."""
    doc, data = read_glb(path)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    before = len(mesh['primitives'])
    centers = np.array(lane['localCenterline'])
    lane_grid_bounds = set(bins(centers[:, PLAN].min(axis=0) - half_width,
                                centers[:, PLAN].max(axis=0) + half_width))
    bands, band_grid = lane_masks([lane], lane_grid_bounds, half_width=half_width, height=.45, depth=.30)
    # Select only upward faces that reach the surveyed grade and road width.
    batches, candidates = {}, []
    for i, part in enumerate(mesh['primitives']):
        material = doc['materials'][part['material']]['name']
        if material not in PRIORITY:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        faces = vertices[ids]
        batches[i] = (part, faces)
        xyz = faces[:, :, :3]
        normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        for k in np.flatnonzero(normal[:, 1] > .82 * np.linalg.norm(normal, axis=1)):
            corners = xyz[k]
            lo, hi = corners.min(axis=0), corners.max(axis=0)
            keys = tuple(bins(lo[PLAN], hi[PLAN]))
            possible = {j for key in keys for j in band_grid.get(key, ())}
            inside = [bands[j] for j in sorted(possible) if area(intersection(faces[k], bands[j])) > .005]
            if inside:
                candidates.append((PRIORITY[material], -corners[:, 1].mean(), i, k, lo, hi, keys, inside))

    geos = PlanarGeometry()
    seen, grid = [], defaultdict(set)
    replacements = defaultdict(dict)
    for _, _, i, k, lo, hi, keys, inside in sorted(candidates, key=lambda row: row[:4]):
        face = batches[i][1][k]
        nearby = {row for key in keys for row in grid[key]}
        covered = []
        for j in sorted(nearby):
            low, high, below, above, planes = seen[j]
            if (high <= lo[PLAN]).any() or (low >= hi[PLAN]).any():
                continue
            if below - GRADE_TOLERANCE > hi[1] or above + GRADE_TOLERANCE < lo[1]:
                continue
            fragment = intersection(face, planes)
            if area(fragment) <= .002:
                continue
            covered.extend(hit for band in inside if area(hit := intersection(fragment, band)) > .002)
        remaining = remove_covered(geos, face, covered, min_cut=.004) if covered else None
        if remaining is not None:
            replacements[i][k] = remaining
        # The union of accepted surfaces supports clipped portions of this face.
        # Index that rendered union, keeping the replacement elevations exact.
        accepted = [face] if remaining is None else remaining
        if accepted:
            cutters, cells = road_masks(np.asarray(accepted)[:, :, :3], -GRADE_TOLERANCE, GRADE_TOLERANCE)
            for cell, indices in cells.items():
                grid[cell].update(index + len(seen) for index in indices)
            seen.extend(cutters)

    binary = bytearray(data)
    delta = 0
    for i, updates in replacements.items():
        part, faces = batches[i]
        remaining = [face for k, face in enumerate(faces) if k not in updates]
        remaining.extend(piece for pieces in updates.values() for piece in pieces)
        delta += len(remaining) - len(faces)
        if remaining:
            append_geometry(doc, binary, part, np.concatenate(remaining), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
    count = sum(map(len, replacements.values()))
    if count:
        write_glb(path, doc, compact_views(doc, binary))
    return count, delta, len(mesh['primitives']) - before


def apply_lane_clearance(path, packet, tile, size, step, osm, survey, project, add_accessor, write_glb):
    doc, _ = read_glb(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0, {}
    lane = clearance_lane(packet, tile, size, step, osm, survey, project)
    width = survey['clearHalfWidthM']
    fragment_area = survey.get('overlayFragmentAreaM2', .016)
    overlays, faces, draws = trim_overlays(path, [lane], size, add_accessor, write_glb,
                                          busway='surveyed lane repair', half_width=width, fragment_area=fragment_area)
    pavement, welded_faces, welded_draws = weld_lane_pavement(path, lane, width, add_accessor, write_glb)
    result = {'osmWay': survey['way'], 'overlays': overlays, 'overlappingPavementFaces': pavement}
    if 'supportBoundsLocalXZ' in survey:
        # Sample the lane edges as well as the packed traffic paths for footings.
        points = np.array(lane['localCenterline'])
        tangent = np.gradient(points[:, PLAN], axis=0)
        side = tangent[:, ::-1] * [1., -1.]
        side /= np.linalg.norm(side, axis=1)[:, None]
        support_probe = survey['supportProbeOffsetM']
        outer_lanes = []
        for offset in (-support_probe, support_probe):
            line = points.copy()
            line[:, PLAN] += offset * side
            outer_lanes.append({**lane, 'localCenterline': line.tolist()})
        result['refittedSupports'] = fit_supports(
            path, packet, size, step, add_accessor, write_glb,
            driven=outer_lanes, bounds=survey['supportBoundsLocalXZ'], headroom=survey['supportHeadroomM'])
    doc, binary = read_glb(path)
    doc.setdefault('extras', {})[MARKER] = result
    write_glb(path, doc, bytearray(binary))
    return faces + welded_faces, draws + welded_draws, result


def main():
    from pack_tiles import read_json, write_json, add_accessor, write_glb, world_xz

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tile', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    tile = args.tile
    survey = read_json(root / 'src/prep/corridor/lane-clearance-survey.json')[tile]
    frame = read_json(root / 'src/prep/corridor/contract.json')['frame']
    manifest = read_json(args.source / 'index.json')
    spec = manifest['tiles'][tile]
    if args.source.resolve() == args.output.resolve():
        parser.error('write the updated tile to a separate staging directory')
    packet = args.source / spec['data']
    loaded_packet = read_json(packet)
    args.output.mkdir(parents=True, exist_ok=True)
    mesh = args.output / spec['mesh']
    mesh.write_bytes((args.source / spec['mesh']).read_bytes())
    faces, draws, report = apply_lane_clearance(
        mesh, loaded_packet, tile, manifest['tileSize'], manifest['groundStep'],
        root / f'osm/candelaria_{tile}.osm', survey, lambda p: world_xz(p, frame), add_accessor, write_glb,
    )
    spec['triangles'] += faces
    spec['draws'] += draws
    if report.get('refittedSupports'):
        write_json(args.output / spec['data'], loaded_packet)
    else:
        (args.output / spec['data']).write_bytes(packet.read_bytes())
    write_json(args.output / 'index.json', manifest)
    print(tile, report, f'{faces:+} triangles, {draws:+} draws')


if __name__ == '__main__':
    main()
