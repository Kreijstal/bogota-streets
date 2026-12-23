"""Clear generated longitudinal dashes inside mapped at-grade junctions."""

from collections import defaultdict
import re
import xml.etree.ElementTree as ET

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, bins, compact_views, intersection, mesh_arrays, remove_covered
from lane_finish import append_geometry
from roadside_fixtures import read_glb
from route_grade import ground_at


PLAN = [0, 2]
APPROACH = re.compile(r'^lane-.+-way-(\d+)(?:-rev)?-\d+$')
MARKER = 'clearedJunctionPaint'
TILTED_ROAD = {'bridge', 'tunnel', 'covered'}
RING = np.linspace(0, 2 * np.pi, 16, endpoint=False)
INWARD = np.column_stack((np.cos(RING), np.zeros_like(RING), np.sin(RING)))


def junctions(osm, project, lanes, height_at):
    """Require a shared OSM node and crossing directions on the same road level."""
    root = ET.parse(osm).getroot()
    ways = {match[1] for lane in lanes if lane['kind'] in ('traffic-lane', 'bus-lane')
            and (match := APPROACH.fullmatch(lane['id']))}
    approaches = defaultdict(list)
    points = {}
    for way in root.findall('way'):
        wid = way.get('id')
        if wid not in ways:
            continue
        tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
        if tags.get('layer', '0') != '0' or any(tags.get(name, 'no') != 'no' for name in TILTED_ROAD):
            continue
        highway = tags.get('highway', '')
        if highway in ('motorway', 'motorway_link') or tags.get('junction') in ('roundabout', 'circular'):
            continue
        refs = [node.get('ref') for node in way.findall('nd')]
        for i, ref in enumerate(refs):
            for other in refs[max(i - 1, 0):i] + refs[i + 1:i + 2]:
                approaches[ref].append((wid, other, highway))
    for node in root.findall('node'):
        ref = node.get('id')
        points[ref] = node

    projected = {}
    def position(ref):
        if ref not in projected:
            node = points[ref]
            projected[ref] = np.asarray(project((float(node.get('lon')), float(node.get('lat')))))
        return projected[ref]

    for node, arms in approaches.items():
        if node not in points or len({wid for wid, _, _ in arms}) < 2:
            continue
        center = position(node)
        directions = []
        for wid, neighbor, category in arms:
            if neighbor not in points:
                continue
            vector = position(neighbor) - center
            distance = np.linalg.norm(vector)
            if distance > .30:
                directions.append((wid, vector / distance, category))
        crossing = [(a, b) for i, (wid, u, a) in enumerate(directions)
                    for peer, v, b in directions[:i] if peer != wid and abs(np.dot(u, v)) < .80]
        if not crossing or (y := height_at(*center)) is None:
            continue
        major = {'trunk', 'primary', 'secondary', 'tertiary'}
        # A driveway or local road joining an avenue needs a shorter break.
        radius = 4.3 if any(a in major and b in major for a, b in crossing) else 3.2
        yield center, y, radius


class JunctionPaint:
    def __init__(self, locations):
        self.masks = []
        self.grid = defaultdict(list)
        for center, height, radius in locations:
            planes = np.column_stack((INWARD, radius - INWARD[:, PLAN] @ center))
            planes = np.vstack((planes, [0., 1., 0., .22 - height], [0., -1., 0., height + .33]))
            for key in bins(center - radius - .1, center + radius + .1):
                self.grid[key].append(len(self.masks))
            self.masks.append(planes)
        self.geos = PlanarGeometry()

    def clear(self, faces):
        if not self.masks:
            return faces, 0
        xyz = faces[:, :, :3]
        normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        horizontally = xyz[:, :, PLAN]
        span = np.max(np.linalg.norm(horizontally - np.roll(horizontally, 1, axis=1), axis=2), axis=1)
        # Broad zebra stripes, arrows and elevated structures use a different
        # shape even in the original assets where they share the paint material.
        narrow = (normals[:, 1] > .85 * np.linalg.norm(normals, axis=1))
        narrow &= (span > .25) & (normals[:, 1] < .24 * span)
        remaining, changed = [], 0
        for i, face in enumerate(faces):
            replacement = None
            if narrow[i]:
                plane = horizontally[i]
                candidates = {j for key in bins(plane.min(axis=0), plane.max(axis=0))
                              for j in self.grid.get(key, ())}
                covered = [hit for j in sorted(candidates) if area(hit := intersection(face, self.masks[j])) > .0008]
                if covered:
                    replacement = remove_covered(self.geos, face, covered, min_cut=.001)
            if replacement is None:
                remaining.append(face)
            else:
                changed += 1
                remaining.extend(replacement)
        return np.asarray(remaining).reshape(-1, 3, 8), changed


def clear_junction_paint(path, locations, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get('extras', {}).get(MARKER):
        return 0, 0, 0
    paint = JunctionPaint(locations)
    if not paint.masks:
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    parts = doc['meshes'][node['mesh']]['primitives']
    before = len(parts)
    binary = bytearray(data)
    delta, changed = 0, 0
    for part in parts[:]:
        if doc['materials'][part['material']]['name'] != 'road.marking':
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        remaining, removed = paint.clear(vertices[ids])
        if not removed:
            continue
        changed += removed
        delta += len(remaining) - len(ids)
        if len(remaining):
            append_geometry(doc, binary, part, remaining.reshape(-1, 8), origin, scale, add_accessor)
        else:
            parts.remove(part)
    if changed:
        doc.setdefault('extras', {})[MARKER] = changed
        write_glb(path, doc, compact_views(doc, binary))
    return changed, delta, len(parts) - before


def tile_junctions(osm, project, packets, tile, size, step):
    offset = np.array([int(value) * size for value in tile.split('_')])
    return [(point - offset, y, radius) for point, y, radius in junctions(
        osm, project, packets[tile]['lanes'], lambda x, z: ground_at(packets, size, step, x, z))
        if np.all(offset - radius <= point) and np.all(point <= offset + size + radius)]
