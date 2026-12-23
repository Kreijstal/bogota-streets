"""Fit a graded bridge approach along a connected, surveyed busway."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from collision_footprints import PlanarGeometry
from intersection_surfaces import area, compact_views, intersection, mesh_arrays, remove_covered
from lane_finish import append_geometry
from pack_tiles import add_accessor, read_json, world_xz, write_glb, write_json
from roadside_fixtures import SurfaceIndex, read_glb, read_surfaces
from route_grade import ground_at


PLAN = [0, 2]
DECK = 'bridge.deck'
ASPHALT = 'road.busway.asphalt'
BUSWAY = ('road.busway', 'road.busway.asphalt', 'road.busway.pavers')
TRIM = ('road.curb', 'road.separator', 'road.marking', 'road.paint.white', 'road.paint.yellow')
GRADE_LIMIT = .08
LANE_SPACING = 4.


def survey_joint(osm, project, bridge, continuation):
    root = ET.parse(osm).getroot()
    ways = {way.get('id'): [ref.get('ref') for ref in way.findall('nd')]
            for way in root.findall('way') if way.get('id') in (bridge, continuation)}
    incoming, outgoing = ways[bridge], ways[continuation]
    if incoming[-1] != outgoing[0]:
        raise ValueError('The mapped bridge and its continuation no longer share a junction')
    refs = {incoming[-2], *outgoing[:2]}
    nodes = {node.get('id'): np.asarray(project((float(node.get('lon')), float(node.get('lat')))))
             for node in root.findall('node') if node.get('id') in refs}
    joint = nodes[outgoing[0]]
    return joint, nodes[incoming[-2]], nodes[outgoing[1]]


class Approach:
    def __init__(self, joint, previous, following, deck, pavement, ground):
        self.joint = joint
        self.axis = following - joint
        self.available = np.linalg.norm(self.axis)
        self.axis /= self.available
        self.side = self.axis[::-1] * [-1., 1.]
        old_axis = joint - previous
        self.old_axis = old_axis / np.linalg.norm(old_axis)
        self.old_side = self.old_axis[::-1] * [-1., 1.]
        self.start = -1.
        self.start_width = 2.6
        self.lane_width = 3.8

        def cross_section(s, radius, index, raised=False):
            offsets = np.array([-radius, 0., radius])
            heights = []
            for offset in offsets:
                point = self.point(s, offset)
                level = ground(point)
                candidates = [y for y in index.heights(point) if (y > level + 3. if raised else abs(y - level) < .3)]
                if not candidates:
                    raise ValueError(f'No surveyed approach surface at {point}')
                heights.append(max(candidates))
            return np.polyfit(offsets, heights, 1)

        self.inlet = cross_section(self.start, 2.4, deck, raised=True)
        self.in_slope = (self.inlet[1] - cross_section(self.start - 1., 2.4, deck, raised=True)[1])
        for end in np.arange(60., self.available - 1., 2.):
            self.end = end
            self.taper = end - 14.
            for radius in np.arange(self.start_width, self.lane_width / 2 - .001, -.01):
                try:
                    before, self.outlet, after = [cross_section(s, radius, pavement) for s in (end - .5, end, end + .5)]
                except ValueError:
                    continue
                self.end_width = radius
                break
            else:
                continue
            before, after = before[1], after[1]
            self.out_slope = after - before
            stations = np.linspace(self.start, end, 1001)
            levels = np.array([self.height(stations, self.width(stations) * factor) for factor in (-1., 0., 1.)])
            self.max_grade = np.max(np.abs(np.diff(levels, axis=1))) / (stations[1] - stations[0])
            if self.max_grade <= GRADE_LIMIT:
                break
        else:
            raise ValueError('Mapped continuation has no grade-compliant straight approach')

    def point(self, station, lateral):
        return self.joint + self.axis * station + self.side * lateral

    def width(self, station):
        return np.interp(station, (self.taper, self.end), (self.start_width, self.end_width))

    def height(self, station, lateral):
        length = self.end - self.start
        t = (station - self.start) / length
        return ((1 - t)**2 * ((1 + 2*t) * np.polyval(self.inlet, lateral) + t * length * self.in_slope)
                + t**2 * ((3 - 2*t) * np.polyval(self.outlet, lateral) + (t - 1) * length * self.out_slope))

    def align_guide(self, route):
        points = np.asarray(route)
        station = (points - self.joint) @ self.axis
        lateral = (points - self.joint) @ self.side
        selected = np.flatnonzero((station >= self.start) & (station < self.available) & (abs(lateral) < 3.))
        if (len(selected) < 2 or np.any(np.diff(selected) != 1)
                or np.any(np.diff(station[selected]) <= 0.) or station[selected[-1]] < self.end):
            raise ValueError('The selected bus guide does not follow the mapped approach')
        # Move the steering guide onto the surveyed centre through the high
        # retaining walls, then return to the existing low guide at the bend.
        blend_in = np.clip((station[selected] - self.start) / 22., 0., 1.)
        blend_out = np.clip((self.available - station[selected]) / (self.available - self.end), 0., 1.)
        weight = np.minimum(blend_in, blend_out)
        points[selected] -= (lateral[selected] * weight**2 * (3 - 2*weight))[:, None] * self.side
        return points.tolist()


def rectangle(axis, side, origin, start, end, half_width):
    return np.array([[axis[0], 0, axis[1], -origin @ axis - start],
                     [-axis[0], 0, -axis[1], origin @ axis + end],
                     [side[0], 0, side[1], -origin @ side + half_width],
                     [-side[0], 0, -side[1], origin @ side + half_width]])


def face(points, *, upward=False):
    tri = np.asarray(points)
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    length = np.linalg.norm(n)
    if length < 1e-8:
        return None
    if upward and n[1] < 0:
        tri, n = tri[[0, 2, 1]], -n
    uv = tri[:, PLAN] if upward else np.column_stack((tri[:, 0] + tri[:, 2], tri[:, 1]))
    return np.column_stack((tri, np.tile(n / length, (3, 1)), uv))


def pieces(ramp, ground):
    groups = defaultdict(list)

    def quad(tag, points, *, upward=False, double=False):
        for tri in ((points[0], points[1], points[2]), (points[0], points[2], points[3])):
            drawn = face(tri, upward=upward)
            if drawn is not None:
                groups[tag].append(drawn)
                if double:
                    reverse = drawn[::-1].copy()
                    reverse[:, 3:6] *= -1
                    groups[tag].append(reverse)

    def xyz(station, lateral, y):
        x, z = ramp.point(station, lateral)
        return x, y, z

    stations = np.unique(np.r_[np.linspace(ramp.start, ramp.end, int(np.ceil(ramp.end - ramp.start)) + 1), ramp.taper])
    for a, b in zip(stations, stations[1:]):
        wa, wb = ramp.width(a), ramp.width(b)
        quad(DECK, [xyz(a, -wa, ramp.height(a, -wa)), xyz(b, -wb, ramp.height(b, -wb)),
                    xyz(b, wb, ramp.height(b, wb)), xyz(a, wa, ramp.height(a, wa))], upward=True)
        for sign in (-1, 1):
            sa, sb = sign * wa, sign * wb
            pa, pb = ramp.point(a, sa), ramp.point(b, sb)
            ha, hb = ramp.height(a, sa), ramp.height(b, sb)
            ga, gb = ground(pa), ground(pb)
            quad('road.separator', [xyz(a, sa, ga - .18), xyz(b, sb, gb - .18),
                                    xyz(b, sb, hb), xyz(a, sa, ha)], double=True)
            ra, rb = np.interp([ha - ga, hb - gb], [.12, .42, 1.25], [0., .25, .92])
            ra, rb = np.array([ra, rb]) * np.clip((ramp.end - np.array([a, b])) / 6., 0., 1.)
            ia, ib = sa - sign * .22, sb - sign * .22
            quad('road.curb', [xyz(a, sa, ha), xyz(b, sb, hb), xyz(b, sb, hb + rb), xyz(a, sa, ha + ra)], double=True)
            quad('road.curb', [xyz(a, ia, ha), xyz(b, ib, hb), xyz(b, ib, hb + rb), xyz(a, ia, ha + ra)], double=True)
            quad('road.curb', [xyz(a, sa, ha + ra), xyz(b, sb, hb + rb),
                               xyz(b, ib, hb + rb), xyz(a, ia, ha + ra)], upward=True)
    return groups


def edit_tile(path, tile, size, ramp, ground, added):
    doc, binary = read_glb(path)
    node = doc['nodes'][0]
    origin, scale = map(np.asarray, (node['translation'], node['scale']))
    offset = np.array([int(value) * size for value in tile.split('_')])
    shift = np.array([offset[0], 0., offset[1]])
    mesh = doc['meshes'][node['mesh']]['primitives']
    materials = {material['name']: i for i, material in enumerate(doc['materials'])}
    binary = bytearray(binary)
    old_footprint = rectangle(ramp.old_axis, ramp.old_side, ramp.joint - offset, ramp.start, 30., 2.75)
    new_footprint = rectangle(ramp.axis, ramp.side, ramp.joint - offset, ramp.start, ramp.end, ramp.end_width)
    old_footprint[0] = new_footprint[0]
    # Long approach triangles can reach past the join while their centres lie
    # metres upstream. Cut their measured inlet surface through the same XZ
    # boundary as the new deck, without touching any separated roadway.
    inlet_end = ramp.start + 2.
    inlet_levels = [ramp.height(station, lateral) for station in (ramp.start, inlet_end)
                    for lateral in (-ramp.start_width, ramp.start_width)]
    inlet = np.vstack((rectangle(ramp.axis, ramp.side, ramp.joint - offset,
                                 ramp.start, inlet_end, ramp.start_width),
                       [0., 1., 0., -min(inlet_levels) + .18],
                       [0., -1., 0., max(inlet_levels) + .18]))
    boundary = np.array([[1,0,0,0],[-1,0,0,size],[0,0,1,0],[0,0,-1,size]], dtype=float)
    geos = PlanarGeometry()
    for part in mesh[:]:
        material = doc['materials'][part['material']]['name']
        if material not in (DECK, *BUSWAY, *TRIM):
            continue
        vertices, ids = mesh_arrays(doc, binary, part, scale, origin)
        faces = vertices[ids]
        centers = faces.mean(axis=1)
        world = centers[:, PLAN] + offset
        s = (world - ramp.joint) @ ramp.axis
        lateral = (world - ramp.joint) @ ramp.side
        near = (s > ramp.start - 4.) & (s < (ramp.end + 4. if material in BUSWAY else 34.)) & (abs(lateral) < 6.)
        if material == DECK:
            vertex_positions = faces[:, :, PLAN] + offset - ramp.joint
            stations, sides = vertex_positions @ ramp.axis, vertex_positions @ ramp.side
            near |= ((stations.max(axis=1) >= ramp.start) & (stations.min(axis=1) <= inlet_end)
                     & (sides.max(axis=1) >= -ramp.start_width) & (sides.min(axis=1) <= ramp.start_width))
        remaining = list(faces[~near])
        for triangle, distance, cross in zip(faces[near], s[near], lateral[near]):
            point = triangle[:, PLAN].mean(axis=0) + offset
            above_ground = triangle[:, 1].max() - ground(point)
            if material in TRIM:
                if not (ramp.start < distance < 30 and abs(cross) < 2.75 and above_ground > .55):
                    remaining.append(triangle)
                continue
            clips = []
            if material == DECK:
                clips.append(intersection(triangle, inlet))
            if material in BUSWAY or above_ground <= 6.4:
                clips.append(intersection(triangle, new_footprint if material in BUSWAY else old_footprint))
            clips = [clip for clip in clips if len(clip) >= 3 and area(clip) > .0001]
            leftovers = remove_covered(geos, triangle, clips, min_cut=.0001) if clips else None
            remaining.extend([triangle] if leftovers is None else leftovers)
        if len(remaining):
            append_geometry(doc, binary, part, np.asarray(remaining).reshape(-1, 8), origin, scale, add_accessor)
        else:
            mesh.remove(part)

    for material, triangles in added.items():
        rows = []
        for world in triangles:
            local = world.copy()
            local[:, :3] -= shift
            if ((local[:, PLAN].max(axis=0) < 0.) | (local[:, PLAN].min(axis=0) > size)).any():
                continue
            polygon = intersection(local, boundary)
            for index in range(1, len(polygon) - 1):
                rows.extend((polygon[0], polygon[index], polygon[index + 1]))
        if rows:
            number = materials[material]
            if material == DECK:
                asphalt_deck = deepcopy(doc['materials'][number])
                asphalt_deck.setdefault('extras', {})['corridorSurface'] = ASPHALT
                number = len(doc['materials'])
                doc['materials'].append(asphalt_deck)
            part = {'material': number, 'mode': 4}
            append_geometry(doc, binary, part, np.asarray(rows), origin, scale, add_accessor)
            mesh.append(part)
    doc.setdefault('extras', {})['surveyedRouteApproach'] = {'lengthMetres': float(ramp.end - ramp.start),
                                                             'maximumGrade': float(ramp.max_grade)}
    write_glb(path, doc, compact_views(doc, binary))
    return sum(doc['accessors'][part['indices']]['count'] // 3 for part in mesh), len(mesh)


def approach_lanes(packets, size, ramp, deck, bridge, continuation):
    features = {f'tm-way-{bridge}', f'tm-way-{continuation}'}
    for tile, packet in packets.items():
        shift = np.array([int(tile.split('_')[0]) * size, 0., int(tile.split('_')[1]) * size])

        def surface(point, way):
            relative = point - ramp.joint
            station = relative @ ramp.axis
            if ramp.start <= station <= ramp.end:
                return ramp.height(station, relative @ ramp.side)
            if way == bridge:
                heights = deck.heights(point)
                if len(heights):
                    return max(heights)
                raise ValueError(f'No rendered bridge deck for lane at {point}')
            return None

        ports = {port['id']: port for port in packet['ports'] if port['feature'] in features}
        for port in ports.values():
            way = port['feature'].removeprefix('tm-way-')
            point = np.array(port['world'])[PLAN]
            level = surface(point, way)
            if level is None:
                continue
            port['world'][1] = round(float(level), 5)
            direction = np.array(port['tangent'])[PLAN]
            direction /= np.linalg.norm(direction)
            y0, y1 = [surface(point + delta * direction, way) for delta in (-.35, .35)]
            tangent = np.array([direction[0], (y1 - y0) / .7, direction[1]])
            port['tangent'] = np.round(tangent / np.linalg.norm(tangent), 6).tolist()

        for lane in packet['lanes']:
            way = next((way for way in (bridge, continuation) if f'-tm-way-{way}-' in lane['id']), None)
            if way is None or lane['kind'] != 'bus-lane':
                continue
            points = np.asarray(lane['localCenterline']) + shift
            vertices = [points[0]]
            for a, b in zip(points, points[1:]):
                stations = (np.array([a, b])[:, PLAN] - ramp.joint) @ ramp.axis
                span = np.linalg.norm((b - a)[PLAN])
                parts = np.linspace(0., 1., int(np.ceil(span / LANE_SPACING)) + 1)[1:]
                if stations[1] != stations[0]:
                    joins = (np.array([ramp.start, ramp.end]) - stations[0]) / (stations[1] - stations[0])
                    parts = np.unique(np.r_[parts, joins[(joins > 0.) & (joins < 1.)]])
                for t in parts:
                    point = a + t * (b - a)
                    if way == bridge or t == 1. or surface(point[PLAN], way) is not None:
                        vertices.append(point)
            for point in vertices:
                level = surface(point[PLAN], way)
                if level is not None:
                    point[1] = level
            for index, port_id in zip((0, -1), lane['ports']):
                if port_id in ports:
                    vertices[index][1] = ports[port_id]['world'][1]
            lane['localCenterline'] = np.round(vertices - shift, 5).tolist()


def repair(input_game, output_game, tiles, osm, bridge, continuation):
    asset_path = Path('build/assets/corridor')
    source = input_game / asset_path
    contract = Path(__file__).resolve().parents[2] / 'prep/corridor/contract.json'
    frame = read_json(contract)['frame']
    project = lambda point: world_xz(point, frame)
    joint, previous, following = survey_joint(osm, project, bridge, continuation)
    manifest = read_json(source / 'index.json')
    size, step = manifest['tileSize'], manifest['groundStep']
    packets = {}
    for tile, entry in manifest['tiles'].items():
        data = read_json(source / entry['data'])
        if tile in tiles or any(any(f'-tm-way-{way}-' in lane['id'] for way in (bridge, continuation))
                                for lane in data['lanes']):
            packets[tile] = data
    deck, pavement = SurfaceIndex(), SurfaceIndex()
    for tile in packets:
        x, z = (int(value) * size for value in tile.split('_'))
        read_surfaces(source / manifest['tiles'][tile]['mesh'], (x, 0, z), {DECK: deck, **dict.fromkeys(BUSWAY, pavement)})
    deck.finalize()
    pavement.finalize()
    ground = lambda point: ground_at(packets, size, step, *point)
    ramp = Approach(joint, previous, following, deck, pavement, ground)
    geometry = pieces(ramp, ground)
    manifest['reverseRoute'] = ramp.align_guide(manifest['reverseRoute'])
    approach_lanes(packets, size, ramp, deck, bridge, continuation)
    shutil.copytree(input_game, output_game)
    output = output_game / asset_path
    for tile in tiles:
        entry = manifest['tiles'][tile]
        entry['triangles'], entry['draws'] = edit_tile(output / entry['mesh'], tile, size, ramp, ground, geometry)
    for tile, packet in packets.items():
        write_json(output / manifest['tiles'][tile]['data'], packet)
    write_json(output / 'index.json', manifest)
    print(f'{bridge} to {continuation}: {ramp.end - ramp.start:.1f} m approach at {ramp.max_grade:.2%} maximum grade')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('input_game', type=Path)
    parser.add_argument('output_game', type=Path)
    parser.add_argument('osm', type=Path)
    parser.add_argument('bridge')
    parser.add_argument('continuation')
    parser.add_argument('tiles', nargs='+')
    args = parser.parse_args()
    repair(args.input_game, args.output_game, args.tiles, args.osm, args.bridge, args.continuation)
