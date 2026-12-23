"""Use surveyed TransMilenio pavement on the packed roadway."""

from collections import defaultdict
import re
import xml.etree.ElementTree as ET

import numpy as np

from busway_joins import subtract
from intersection_surfaces import bins, compact_views, intersection, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import SurfaceIndex, read_glb


PLAN = [0, 2]
BUSWAY = 'road.busway'
MATERIAL = {'asphalt': 'road.busway.asphalt', 'paving_stones': 'road.busway.pavers'}
CLASSES = (BUSWAY, *MATERIAL.values())
BUS_WAY_ID = re.compile(r'-tm-way-(\d+)(?:-rev)?-\d+$')
MARKER = 'mappedBuswaySurfaces'


class BuswaySurvey:
    def __init__(self, path, packet, project, offset, size):
        source = ET.parse(path).getroot()
        bus_ids = {match[1] for lane in packet['lanes'] if lane['kind'] == 'bus-lane'
                   if (match := BUS_WAY_ID.search(lane['id']))}
        points = {row.get('id'): row for row in source.findall('node')}
        projected = {}
        segments = []
        self.crossing = None
        self.grid = defaultdict(list)

        def position(ref):
            if ref not in projected:
                point = points[ref]
                projected[ref] = np.asarray(project((float(point.get('lon')), float(point.get('lat'))))) - offset
            return projected[ref]

        eje = {}
        for way in source.findall('way'):
            tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
            if way.get('id') not in bus_ids and tags.get('name', '').casefold() != 'transmilenio':
                continue
            if tags.get('highway') in ('construction', 'proposed') or tags.get('route') == 'bus':
                continue
            refs = [node.get('ref') for node in way.findall('nd') if node.get('ref') in points]
            if way.get('id') in ('1511779717', '1511779715') and len(refs) >= 2:
                eje[way.get('id')] = [position(ref) for ref in refs]
            material = MATERIAL.get(tags.get('surface'), BUSWAY)
            single = tags.get('lanes') == '1' and tags.get('oneway') in ('yes', '1', 'true')
            for first, last in zip(refs, refs[1:]):
                a, b = position(first), position(last)
                delta = b - a
                length = np.linalg.norm(delta)
                if length < .2:
                    continue
                lo, hi = np.minimum(a, b) - 3.25, np.maximum(a, b) + 3.25
                if (hi < 0.).any() or (lo > size).any():
                    continue
                segment = a, delta / length, length, material, single
                for key in bins(lo, hi):
                    self.grid[key].append(len(segments))
                segments.append(segment)
        for key, ids in self.grid.items():
            rows = [segments[i] for i in ids]
            start, axes, lengths, materials, single = map(tuple, zip(*rows))
            self.grid[key] = (np.array(start), np.array(axes), np.array(lengths),
                              np.array([CLASSES.index(name) for name in materials]), single)
        if len(eje) == 2:
            # The two mapped asphalt branches meet the concrete Carrera 10
            # at the Eje Ambiental crossing. Keep the shared turnout paved
            # continuously across the parallel asphalt lanes.
            west, east = eje['1511779717'][0], eje['1511779717'][-1]
            across, other = eje['1511779715'][0], eje['1511779715'][-1]
            along = (east - west) / np.linalg.norm(east - west)
            right = np.array([-along[1], along[0]])
            center = (east + across) * .5
            radius = (abs((across - east) @ right) / 2 + 2.75) * right
            span = max(np.linalg.norm(east - west), np.linalg.norm(across - other)) * 1.8 * along
            ring = (center - span - radius, center + span - radius,
                    center + span + radius, center - span + radius)
            if np.all(np.max(ring, axis=0) >= 0.) and np.all(np.min(ring, axis=0) <= size):
                normals = [np.array([a[1] - b[1], 0., b[0] - a[0]]) for a, b in zip(ring, ring[1:] + ring[:1])]
                self.crossing = ring, np.array([(*n, -n[PLAN] @ a) for n, a in zip(normals, ring)])

    def distances(self, point):
        key = next(bins(point, point))
        nearby = self.grid.get(key)
        if nearby is None:
            return None
        start, axes, lengths, materials, single = nearby
        relative = point - start
        along = np.clip(np.sum(relative * axes, axis=1), 0., lengths)
        distance = np.linalg.norm(relative - along[:, None] * axes, axis=1)
        return distance, materials, single, axes

    def material_distances(self, point):
        scores = np.full(len(CLASSES), 3.25)
        scores[0] = 2.67  # Leave ambiguous shoulders on their original pavement.
        if (result := self.distances(point)) is not None:
            distances, materials, _, _ = result
            np.minimum.at(scores, materials, distances)
        return scores + np.arange(len(CLASSES)) * 1e-6

    def unwanted_dash(self, face, pavement):
        corners = face[:, :3]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        if normal[1] <= .85 * np.linalg.norm(normal):
            return False
        edges = corners[:, PLAN] - np.roll(corners[:, PLAN], 1, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        j = lengths.argmax()
        length = lengths[j]
        if length < .25 or normal[1] > .22 * length:
            return False
        center = corners.mean(axis=0)
        result = self.distances(center[PLAN])
        if result is None:
            return False
        distances, _, single, axes = result
        nearest = distances.argmin()
        if not single[nearest] or distances[nearest] > .36 or abs(edges[j] @ axes[nearest]) < .96 * length:
            return False
        return any(-.025 < center[1] - y < .09 for y in pavement.heights(center[PLAN]))


def material_faces(faces, survey):
    asphalt = []
    if survey.crossing:
        ring, planes = survey.crossing
        lo, hi = np.min(ring, axis=0), np.max(ring, axis=0)
        points = faces[:, :, PLAN]
        affected = ((points.max(axis=1) > lo) & (points.min(axis=1) < hi)).all(axis=1)
        outside = list(faces[~affected])
        for face in faces[affected]:
            inside = intersection(list(face), planes)
            if len(inside) < 3:
                outside.append(face)
                continue
            asphalt.extend([inside[0], a, b] for a, b in zip(inside[1:], inside[2:]))
            for polygon in subtract(list(face), ring):
                outside.extend([polygon[0], a, b] for a, b in zip(polygon[1:], polygon[2:]))
        faces = np.asarray(outside).reshape(-1, 3, 8)
    # Interpolate distance to the mapped ways across a face. Both triangles
    # on a shared edge then put the pavement transition at the same point.
    points, inverse = np.unique(faces[:, :, PLAN].reshape(-1, 2), axis=0, return_inverse=True)
    scores = np.array([survey.material_distances(point) for point in points])[inverse].reshape(-1, 3, len(CLASSES))
    winners = scores.argmin(axis=2)
    uniform = (winners == winners[:, :1]).all(axis=1)
    groups = {name: list(faces[uniform & (winners[:, 0] == i)]) for i, name in enumerate(CLASSES)}
    groups[MATERIAL['asphalt']].extend(asphalt)
    for face, distance in zip(faces[~uniform], scores[~uniform]):
        data = np.column_stack((face, distance))
        for i, name in enumerate(CLASSES):
            polygon = list(data)
            for j in range(len(CLASSES)):
                if i == j:
                    continue
                clipped = []
                previous = polygon[-1]
                d0 = previous[8 + j] - previous[8 + i]
                for row in polygon:
                    d1 = row[8 + j] - row[8 + i]
                    if (d0 >= 0.) != (d1 >= 0.):
                        clipped.append(previous + d0 / (d0 - d1) * (row - previous))
                    if d1 >= 0.:
                        clipped.append(row)
                    previous, d0 = row, d1
                polygon = clipped
                if len(polygon) < 3:
                    break
            for a, b in zip(polygon[1:], polygon[2:]):
                root = polygon[0]
                if np.linalg.norm(np.cross(a[:3] - root[:3], b[:3] - root[:3])) > 1e-7:
                    groups[name].append(np.array((root[:8], a[:8], b[:8])))
    return {name: np.asarray(rows).reshape(-1, 3, 8) for name, rows in groups.items()}


def apply_busway_surfaces(path, packet, tile, size, osm, project, add_accessor, write_glb):
    """Match mapped paving and remove center dashes on explicitly single-lane ways."""
    doc, old = read_glb(path)
    if doc.get('extras', {}).get(MARKER):
        return 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    mesh = doc['meshes'][node['mesh']]
    materials = {item['name']: i for i, item in enumerate(doc['materials'])}
    if BUSWAY not in materials:
        return 0, 0

    offset = np.asarray([int(value) * size for value in tile.split('_')])
    survey = BuswaySurvey(osm, packet, project, offset, size)
    if not survey.grid:
        return 0, 0
    routes = []
    pavement = SurfaceIndex()
    for part in mesh['primitives']:
        if part['material'] != materials[BUSWAY]:
            continue
        vertices, ids = mesh_arrays(doc, old, part, scale, origin)
        faces = vertices[ids]
        pavement.add(faces[:, :, :3])
        routes.append((part, faces))
    if not routes:
        return 0, 0
    pavement.finalize()

    payload = bytearray(old)
    moved = defaultdict(list)
    removed = surface_delta = 0
    draws = len(mesh['primitives'])
    for part, faces in routes:
        groups = material_faces(faces, survey)
        keep = groups[BUSWAY]
        surface_delta += sum(map(len, groups.values())) - len(faces)
        for material in MATERIAL.values():
            chosen = groups[material]
            if chosen.size:
                chosen[:, :, 6:8] = chosen[:, :, PLAN] + offset
                moved[material].append(chosen)
        if len(keep) == len(faces) and not any(len(groups[name]) for name in MATERIAL.values()):
            continue
        if len(keep):
            append_geometry(doc, payload, part, keep.reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
    for material, batches in moved.items():
        doc['materials'].append({**doc['materials'][materials[BUSWAY]], 'name': material})
        part = {'material': len(doc['materials']) - 1, 'mode': 4}
        append_geometry(doc, payload, part, np.concatenate(batches).reshape(-1, 8), origin, scale, add_accessor)
        mesh['primitives'].append(part)

    for part in mesh['primitives'][:]:
        if part['material'] != materials.get('road.marking'):
            continue
        vertices, ids = mesh_arrays(doc, old, part, scale, origin)
        faces = vertices[ids]
        keep = np.array([not survey.unwanted_dash(face, pavement) for face in faces])
        if keep.all():
            continue
        removed += len(keep) - int(keep.sum())
        if keep.any():
            append_geometry(doc, payload, part, faces[keep].reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh['primitives'].remove(part)
    if moved or removed:
        counts = {name: sum(len(faces) for faces in batches) for name, batches in moved.items()}
        doc.setdefault('extras', {})[MARKER] = {'paving': counts, 'singleLaneDashes': removed}
        write_glb(path, doc, compact_views(doc, payload))
    return surface_delta - removed, len(mesh['primitives']) - draws
