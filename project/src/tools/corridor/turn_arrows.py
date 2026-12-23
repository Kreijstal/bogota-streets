"""White lane-use arrows on surveyed urban one-way approaches."""
import xml.etree.ElementTree as ET

import numpy as np

from regulatory_signage import PLAN, REGISTRY, WHITE, Paint, normal2, path_data, position_at, tags
from route_grade import ground_at
from stop_symbols import append_symbols, levels, load_surfaces, nearby

MARKER = 'mappedLaneArrows'
PROFILE = REGISTRY['profiles']['direction-arrows-50']['values']


def arrow(kind):
    """Triangle coordinates in metres, right and forward from the tail."""
    length, head = PROFILE['lengthM'], PROFILE['headLengthM']
    half = PROFILE['shaftWidthM'] / 2
    wing, band = PROFILE['wingM'], PROFILE['branchWidthM']
    branch = half + .60
    faces = []

    def strip(x0, x1, bottom, top):
        # Short strips follow the packed road surface through grade changes.
        ys = np.linspace(bottom, top, int(np.ceil((top - bottom) / .5)) + 1)
        for a, b in zip(ys, ys[1:]):
            faces.extend([[(x0, a), (x1, a), (x1, b)], [(x0, a), (x1, b), (x0, b)]])

    if 'through' in kind:
        strip(-half, half, 0, length - head)
        faces.append([(-half-wing, length-head), (half+wing, length-head), (0, length)])
        if kind != 'through':
            strip(half, branch, 1.25 - band/2, 1.25 + band/2)
            faces.append([(branch, 0), (branch+wing, 1.25), (branch, 2.5)])
    else:
        strip(-half, half, 0, 2.60)
        faces.extend([[(-half, 2.60), (half, 2.60), (-half, 2.60+band)],
                      [(-half, 2.60+band), (half, 2.60), (branch, 3.20)],
                      [(-half, 2.60+band), (branch, 3.20), (branch, 4.20)],
                      [(branch, 2.50), (branch+wing, 3.70), (branch, length)]])
    result = np.asarray(faces)
    if 'left' in kind:
        result = result[:, ::-1] * [-1., 1.]
    return result


def approaches(osm, project, offset, size):
    if not osm.exists() or b'turn:lanes' not in osm.read_bytes():
        return
    root = ET.parse(osm).getroot()
    nodes = {n.get('id'): n for n in root.findall('node')}
    for way in root.findall('way'):
        info = tags(way)
        kinds = info.get('turn:lanes', '').split('|')
        if (info.get('oneway') not in ('yes', '1', '-1') or info.get('maxspeed') not in ('30', '50')
                or info.get('lanes') != str(len(kinds)) or info.get('layer', '0') != '0'
                or any(info.get(k, 'no') != 'no' for k in ('bridge', 'tunnel'))
                or not set(kinds) <= {'through', 'left', 'right', 'through;left', 'through;right'}):
            continue
        refs = [nd.get('ref') for nd in way.findall('nd')]
        if len(refs) < 2 or not set(refs) <= nodes.keys():
            continue
        if info['oneway'] == '-1':
            refs.reverse()
        points = np.array([project([float(nodes[r].get('lon')), float(nodes[r].get('lat'))])
                           for r in refs]) - offset
        if np.all((points[-1] >= 0) & (points[-1] < size)):
            yield way.get('id'), kinds, points


def apply_arrows(path, packet, tile, size, step, osm, project, add_accessor, write_glb):
    offset = np.array([int(n) * size for n in tile.split('_')])
    candidates = list(approaches(osm, project, offset, size))
    if not candidates:
        return 0, 0, []
    doc, data, road, blocked, paint = load_surfaces(path)
    if MARKER in doc.get('extras', {}):
        return 0, 0, []
    rows, faces = [], []
    for way, kinds, points in candidates:
        distance = path_data(points)[2]
        if np.any(np.diff(distance) < .01):
            continue
        templates = [arrow(kind) + [(i + .5 - len(kinds)/2) * 3.5, -2.5]
                     for i, kind in enumerate(kinds)]
        # The OSM way end is an approximate junction anchor. Move the entire
        # row upstream together if a crossing or another marking occupies it.
        for setback in (10., 14., 18., 22.):
            if distance[-1] < setback + 4:
                break
            center, fwd = position_at(points, distance, distance[-1] - setback)
            grade = ground_at({tile: packet}, size, step, *(center + offset))
            if grade is None:
                continue
            basis = np.array([normal2(fwd), fwd])
            obstacles = np.concatenate([nearby(index, center, 10., grade) for index in (blocked, paint)])
            local = (obstacles[:, :, PLAN] - center) @ basis.T
            lo, hi = local.min(axis=1), local.max(axis=1)
            if any(((lo < a.max(axis=(0, 1)) + [.08, 2.]) &
                    (hi > a.min(axis=(0, 1)) - [.08, .3])).all(axis=1).any() for a in templates):
                continue
            footprint = center + np.concatenate(templates).reshape(-1, 2) @ basis
            unique, inverse = np.unique(footprint, axis=0, return_inverse=True)
            y = levels(nearby(road, center, 10., grade), unique, grade)
            if not np.isfinite(y).all() or np.ptp(y) > .40:
                continue
            xyz = np.column_stack((unique[:, 0], y + .009, unique[:, 1]))[inverse].reshape(-1, 3, 3)
            batch = Paint()
            for tri in xyz:
                batch.triangle(WHITE, *tri)
            faces.extend(batch.parts[WHITE])
            x, z = center + offset
            rows.append(dict(way=way, center=[x, float(np.mean(y)), z], forward=fwd.tolist(), lanes=kinds))
            break
    if not faces:
        return 0, 0, []
    append_symbols(path, doc, data, faces, MARKER, rows, add_accessor, write_glb)
    return len(faces), 1, rows
