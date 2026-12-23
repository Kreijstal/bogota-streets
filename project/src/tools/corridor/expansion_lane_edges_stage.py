"""Clear the measured raised road edges on reachable lanes of expansion tile -7_6."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from mapped_canal_bridge_stage import ASSETS, ROOT, TILE
from audit.map_expansion import compiled_budget
from intersection_surfaces import compact_views, mesh_arrays, trim_overlays
from lane_finish import append_geometry
from mapped_busway_crossing import at, measures, nearest
from mapped_water_footbridge_stage import open_jersey_ribbon
from pack_tiles import add_accessor, tile_origin, write_glb, write_json
from preview_bridge_profiles import stage_paths
from roadside_fixtures import read_glb


# Measured positions in the frozen full-tile audit. The lane IDs below refer
# to the reachable, right-offset game lane that actually crosses the face.
EDGES = (
    (TILE, 'road.curb', '90057710-2', (-4364.750, 4227.997)),
    ('-6_6', 'ground.sidewalk', '91499446-1', (-3839.448, 4332.784)),
    (TILE, 'road.curb', '52445005-2', (-4296.410, 4187.880)),
    (TILE, 'road.curb', '636181215-0', (-3994.194, 4064.956)),
    (TILE, 'road.curb', '636181215-0', (-4112.067, 3945.133)),
    (TILE, 'road.curb', '30141912-rev-1', (-4415.117, 3919.697)),
    (TILE, 'road.curb', '90057710-0', (-4283.771, 4122.175)),
    (TILE, 'road.curb', '636181215-rev-1', (-4072.777, 4008.980)),
    (TILE, 'road.curb', '90057710-0', (-4336.364, 4190.276)),
    (TILE, 'road.curb', '52445005-2', (-4291.432, 4183.148)),
)


def measure_sections(graph, size):
    selected = defaultdict(list)
    for tile, material, lane, point in EDGES:
        prefix = f'lane-{TILE}-way-{lane}:'
        approaches = [np.asarray(row['points']) for row in graph
                      if row['key'].startswith(prefix) and row['reachableFromSpawn']]
        if not approaches:
            raise ValueError(f'{lane} no longer belongs to a reachable traffic lane')
        points = min(approaches, key=lambda a: nearest(point, a[:, [0, 2]])[0])
        plan = points[:, [0, 2]]
        width, station = nearest(point, plan)
        if width > 1.45:
            raise ValueError(f'The lane at {point} is no longer near the measured obstruction')
        stations = measures(plan)
        start, end = max(0., station - 1.8), min(stations[-1], station + 1.8)
        start, end = float(start), float(end)
        # Sample the original segments and their exact breaks. This preserves
        # the runtime side offset as the lane curves past the low edge.
        values = np.unique(np.r_[np.linspace(start, end, 8), stations[(stations > start) & (stations < end)]])
        x, z = tile_origin(tile, size)
        path = [list(at(stations, points, s) - [x, 0., z]) for s in values]
        selected[tile, material].append({'id': prefix, 'kind': 'traffic-lane', 'localCenterline': path})
    return selected


def trim_carrera_40a(asset, lanes):
    """Clear the remaining vertical wall where it crosses a render cell edge."""
    lane = next(l for l in lanes if '30141912-rev-1' in l['id'])
    local = np.asarray(lane['localCenterline'])
    xz = local[:, [0, 2]]
    lower, upper = xz.min(0) - 1.55, xz.max(0) + 1.55
    doc, raw = read_glb(asset)
    node = doc['nodes'][0]
    offset, scale = map(np.asarray, (node['translation'], node['scale']))
    part = next(p for p in doc['meshes'][node['mesh']]['primitives']
                if doc['materials'][p['material']]['name'] == 'road.curb')
    vertices, indices = mesh_arrays(doc, raw, part, scale, offset)
    faces = vertices[indices]
    plan = faces[:, :, [0, 2]]
    candidates = ((plan.max(1) >= lower) & (plan.min(1) <= upper)).all(1)
    candidates &= (faces[:, :, 1].min(1) >= local[:, 1].min() - .28)
    candidates &= (faces[:, :, 1].max(1) <= local[:, 1].max() + .42)
    revised, count = open_jersey_ribbon(faces[candidates], xz.tolist(), 1.55)
    if not count:
        return 0
    data = bytearray(raw)
    combined = np.concatenate((faces[~candidates], revised))
    append_geometry(doc, data, part, combined.reshape(-1, 8), offset, scale, add_accessor)
    write_glb(asset, doc, compact_views(doc, data))
    return count


def apply(base, output):
    source = base / ASSETS
    manifest = json.loads((source / 'index.json').read_bytes())
    contract = json.loads((ROOT / 'src/prep/corridor/contract.json').read_bytes())
    size = manifest['tileSize']
    graph = json.loads(subprocess.check_output(['node', ROOT / 'audit/traffic_runtime.cjs', base, source, '--points']))['graph']
    sections = measure_sections(graph, size)
    tiles = {tile for tile, _ in sections}
    game = output / 'game'
    game.mkdir(parents=True)
    stage_paths(base, game, tiles)
    assets = game / ASSETS
    report = {}
    for (tile, material), lanes in sections.items():
        filename = f'{tile}.glb.gz'
        asset = assets / filename
        shutil.copyfile(source / filename, asset)
        removed, _, draws = trim_overlays(asset, lanes, size, add_accessor, write_glb,
                                           busway='surveyed lane repair', half_width=1.55, fragment_area=.00005,
                                           drop_collapsed_ground=True, only_materials={material})
        if tile == TILE:
            removed += trim_carrera_40a(asset, lanes)
        if not removed:
            raise ValueError(f'No measured {material} intersection was found in {tile}')
        (assets / f'{tile}.json').symlink_to(source / f'{tile}.json')
        doc, _ = read_glb(asset)
        triangles = sum(doc['accessors'][p['indices']]['count'] // 3
                        for mesh in doc['meshes'] for p in mesh['primitives'])
        peak = compiled_budget(asset, size, contract['frame']['renderCellMeters'])
        if peak > contract['triangleBudget']['t0']:
            raise ValueError(f'{tile} exceeds the render cell budget at {peak} triangles')
        manifest['tiles'][tile].update(triangles=triangles, draws=draws, peakCellTriangles=peak)
        report[tile] = {'material': material, 'changedFaces': removed, 'meshSHA256': sha256(asset.read_bytes()).hexdigest()}
    write_json(assets / 'index.json', manifest)
    write_json(output / 'lane-edges.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    apply(args.game.resolve(), args.stage.resolve())


if __name__ == '__main__':
    main()
