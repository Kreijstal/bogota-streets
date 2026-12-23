"""Preview surveyed junction geometry inside a copy of a packed tile."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from math import cos, dist, radians
from pathlib import Path
import shutil
import sys
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, compact_views, intersection, mesh_arrays, remove_covered, road_masks
from lane_finish import append_geometry
from pack_tiles import add_accessor, write_glb
from roadside_fixtures import read_glb


ROOT = Path(__file__).resolve().parents[3]
RESIDENTIAL = {'residential', 'unclassified', 'living_street'}
RESIDENTIAL_MATERIALS = {'road.asphalt', 'road.curb', 'ground.sidewalk'}
CUT_EDGE_PAD = .00015


def _batches(faces, origin):
    groups = defaultdict(list)
    for face in faces:
        pos = np.asarray(face.points) - origin
        normal = np.cross(pos[1] - pos[0], pos[2] - pos[0])
        magnitude = np.linalg.norm(normal)
        if magnitude > 1e-8:
            normals = np.tile(normal / magnitude, (3, 1))
            groups[face.material].append(np.column_stack((pos, normals, face.uv)))
    return {name: np.asarray(triangles).reshape(-1, 3, 8) for name, triangles in groups.items()}


def _trim_faces(faces, masks, grid, geos):
    minimum = faces[:, :, [0, 2]].min(axis=1)
    maximum = faces[:, :, [0, 2]].max(axis=1)
    low = np.min([mask[0] for mask in masks], axis=0)
    high = np.max([mask[1] for mask in masks], axis=0)
    affected = np.flatnonzero(np.all(maximum >= low, axis=1) & np.all(minimum <= high, axis=1))
    keep = np.ones(len(faces), dtype=bool)
    fragments = []
    for i in affected:
        face = faces[i]
        candidates = sorted({m for cell in bins(minimum[i], maximum[i]) for m in grid.get(cell, ())})
        # The small prism expansion includes faces lying on a shared edge of
        # two masks after packed-coordinate rounding.
        hits = [hit for m in candidates if area(hit := intersection(face, masks[m][4])) > .00002]
        if hits:
            pieces = remove_covered(geos, face, hits, min_cut=.00001, min_remaining=.00001)
            if pieces is not None:
                keep[i] = False
                fragments.extend(pieces)
    return np.concatenate((faces[keep], np.asarray(fragments).reshape(-1, 3, 8))), int((~keep).sum())


def preview_packed_junction(source, destination, patch_faces, tile_origin, trim_materials):
    """Trim the junction footprint's near-grade layers and insert the supplied faces.

    The caller chooses ordinary road, sidewalk and kerb materials for this
    sourced join. Raised structures and all other draws are carried through.
    The affected input geometry remains read-only. Returns the triangle and
    draw changes for the staged manifest, and the number of source cuts.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists() or destination.is_symlink():
        raise ValueError('the junction preview needs a new, separate destination')
    origin = np.asarray(tile_origin)
    batches = _batches(patch_faces, origin)
    if not batches:
        raise ValueError('no junction faces in the tile')
    masks, grid = road_masks(np.concatenate(list(batches.values()))[:, :, :3], -.18, .24)
    if not masks:
        raise ValueError('no upward junction surface to bound the replacement')
    for _, _, _, _, planes in masks:
        planes[:3, 3] += CUT_EDGE_PAD
    doc, data = read_glb(source)
    node = doc['nodes'][0]
    translation, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    payload = bytearray(data)
    original_draws = len(mesh['primitives'])
    delta_triangles, cuts = 0, 0
    geos = PlanarGeometry()
    materials = {item['name']: i for i, item in enumerate(doc['materials'])}
    if any(name not in materials for name in batches):
        raise ValueError('new junction faces must use materials already in the tile')

    for part in mesh['primitives'][:]:
        name = doc['materials'][part['material']]['name']
        if name not in trim_materials:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, translation)
        updated, changed = _trim_faces(vertices[ids], masks, grid, geos)
        cuts += changed
        if changed:
            delta_triangles += len(updated) - len(ids)
            if len(updated):
                append_geometry(doc, payload, part, updated.reshape(-1, 8), translation, scale, add_accessor)
            else:
                mesh['primitives'].remove(part)

    for name, triangles in batches.items():
        part = {'material': materials[name], 'mode': 4}
        append_geometry(doc, payload, part, triangles.reshape(-1, 8), translation, scale, add_accessor)
        mesh['primitives'].append(part)
        delta_triangles += len(triangles)
    write_glb(destination, doc, compact_views(doc, payload))
    return delta_triangles, len(mesh['primitives']) - original_draws, cuts


@dataclass(frozen=True)
class _DemProfile:
    stations: tuple[float, float]
    points: tuple[tuple[float, float, float], tuple[float, float, float]]
    ground: Callable[[float, float], float]
    roles: tuple[str, ...] = ('road',)

    def height_at(self, station):
        a, b = self.points
        t = station / self.stations[-1]
        return self.ground(a[0] + (b[0] - a[0]) * t, a[2] + (b[2] - a[2]) * t) + .17


def _residential_arms(osm, node, ground, frame):
    from carriageway_surface import RoadArm

    source = ET.parse(osm).getroot()
    lon0, lat0 = frame['datum']
    lon_m = frame['longitudeMetersAtEquator'] * cos(radians(lat0))
    lat_m = frame['latitudeMetersPerDegree']
    points = {row.get('id'): ((float(row.get('lon')) - lon0) * lon_m, (lat0 - float(row.get('lat'))) * lat_m)
              for row in source.iter('node')}
    center = points[node]
    arms = []
    for way in source.iter('way'):
        refs = [row.get('ref') for row in way.iter('nd')]
        if node not in refs:
            continue
        tags = {row.get('k'): row.get('v') for row in way.iter('tag')}
        if 'highway' not in tags:
            continue
        if (tags['highway'] not in RESIDENTIAL or tags.get('bridge', 'no') != 'no'
                or tags.get('tunnel', 'no') != 'no' or tags.get('layer', '0') != '0'
                or tags.get('area', 'no') != 'no'):
            raise ValueError(f'way {way.get("id")} is outside the residential preview scope')
        i = refs.index(node)
        neighbors = [(direction, points[refs[i + direction]]) for direction in (-1, 1)
                     if 0 <= i + direction < len(refs)]
        for direction, endpoint in neighbors:
            length = dist(center, endpoint)
            path = (center, endpoint) if direction > 0 else (endpoint, center)
            profile = _DemProfile((0., length), tuple((x, ground(x, z) + .17, z) for x, z in path), ground)
            # Defaults match the source generator's residential widths.
            arms.append(RoadArm(way.get('id'), 0. if direction > 0 else length, direction,
                                length - .01, 3.1, 'road.asphalt', profile, .32, 2.2))
    return center, arms


def stage_residential_junction(game, osm, tile, node, stage):
    """Build a one-tile game preview from an ordinary mapped residential intersection."""
    sys.path.insert(0, str(ROOT / 'src/prep/corridor'))
    from build_candelaria_tiles import DEMSampler
    from carriageway_surface import build_junction

    dem = DEMSampler(osm / 'dem_bogota.json')
    if not dem.enabled:
        raise ValueError('the junction preview requires the corridor DEM')
    frame = json.loads((ROOT / 'src/prep/corridor/contract.json').read_text())['frame']
    center, arms = _residential_arms(osm / f'candelaria_{tile}.osm', node, dem.elev, frame)
    patch = build_junction(node, center, arms, crossfall=dem.elev)
    size = frame['tileMeters']
    x, z = (int(value) * size for value in tile.split('_'))
    if any(not (x <= vx <= x + size and z <= vz <= z + size)
           for face in patch.faces for vx, _, vz in face.points):
        raise ValueError('the preview junction extends into a neighbor tile')

    stage.mkdir(parents=True, exist_ok=False)
    site = stage / 'game'
    shutil.copytree(game, site)
    corridor = Path('build/assets/corridor')
    manifest_path = site / corridor / 'index.json'
    manifest = json.loads(manifest_path.read_text())
    entry = manifest['tiles'][tile]
    output = stage / entry['mesh']
    triangles, draws, cuts = preview_packed_junction(game / corridor / entry['mesh'], output,
                                                    patch.faces, (x, 0., z), RESIDENTIAL_MATERIALS)
    output.replace(site / corridor / entry['mesh'])
    entry['triangles'] += triangles
    entry['draws'] += draws
    manifest_path.write_text(json.dumps(manifest, separators=(',', ':')))
    report = dict(osmNode=node, center=center, tile=tile, source=str(osm / f'candelaria_{tile}.osm'),
                  cuts=cuts, triangleDelta=triangles, drawDelta=draws,
                  mouth=[asdict(mouth) for mouth in patch.mouths])
    (stage / 'junction.json').write_text(json.dumps(report, indent=2) + '\n')
    return site, report


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--game', type=Path, default=ROOT / 'game')
    parser.add_argument('--osm', type=Path, default=ROOT / 'osm')
    parser.add_argument('--tile', required=True)
    parser.add_argument('--node', required=True)
    args = parser.parse_args()
    site, report = stage_residential_junction(args.game, args.osm, args.tile, args.node, args.stage)
    print(f'{report["cuts"]} source faces cut. {report["triangleDelta"]:+} triangles, '
          f'{report["drawDelta"]:+} draws. Preview site {site}')
