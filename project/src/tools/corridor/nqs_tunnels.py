"""Recess the mapped Plaza de la Hoja and Calle 92 connections below the city."""
from collections import defaultdict
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely import LineString, Point, Polygon, constrained_delaunay_triangles, union_all

from shapely.ops import substring

from busway_layout import replace_faces
from intersection_surfaces import bins, compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import Paint, PLAN, unit, normal2
from roadside_fixtures import read_glb
from route_grade import ground_at
from stop_symbols import clip_tile

HOJA = ('-2_2', '-2_3')
CALLE92 = '3_-8'
SOUTH = ('553430780', '712426697', '712426695', '712426705', '712426696')
NORTH = ('553430787', '1003825056', '1003825057')
RAMP = ('29859140', '369685474', '29859289')
DEPOT = ('712426691', '712426692', '712426693', '712426694', '712426699',
         '712426701', '712426702', '712426703', '712426704')
MARKER = 'nqsTunnel'
WALL, ROOF, FLOOR, BUS = 'tunnel.wall', 'tunnel.roof', 'tunnel.floor', 'tunnel.busway'
WHITE, YELLOW = 'tunnel.stripe', 'tunnel.yellow'
LIGHT, JOINT = 'tunnel.light', 'tunnel.joint'
COLORS = {LIGHT: [.95,.9,.72], JOINT: [.084,.078,.073], WALL: [.46, .44, .40], ROOF: [.36, .34, .33], FLOOR: [.16, .15, .14],
          BUS: [.49, .47, .42], WHITE: [.9911]*3, YELLOW: [1., .60383, .02217]}


def surveyed_paths(osm, ids, project):
    root = ET.parse(osm).getroot()
    nodes = {n.get('id'): n for n in root.findall('node')}
    result = {}
    for way in root.findall('way'):
        wid = way.get('id')
        if wid in ids:
            refs = [nodes[n.get('ref')] for n in way.findall('nd')]
            result[wid] = LineString([project([float(n.get('lon')), float(n.get('lat'))]) for n in refs])
    return result


def line_point(path, s):
    return np.array(path.interpolate(max(0., s)).coords[0])


def join(paths, ways):
    return LineString([p for wid in ways for p in paths[wid].coords])


def smooth_ramp(s, length):
    """Linear grade with short parabolic crests and sags."""
    s = np.clip(s, 0., length)
    run = min(length*.15, 13.)
    if s < run:
        return s*s / (2*run*(length-run))
    if length-s < run:
        return 1. - (length-s)**2 / (2*run*(length-run))
    return (s - run*.5) / (length-run)


class Passage:
    def __init__(self, packets, size, step, paths, bus):
        self.packets, self.size, self.step = packets, size, step
        self.bus = bus
        self.paint = Paint()
        self.cuts, self.paint_cuts, self.walls = [], [], []
        self.paths = paths
        if bus:
            a = join(paths, SOUTH)
            b = join(paths, NORTH).reverse()
            self.line = LineString([(line_point(a, t*a.length) + line_point(b, t*b.length))*.5
                                    for t in np.linspace(0., 1., 90)])
            self.start, self.end = 0., self.line.length
            self.entry, self.exit = 116., self.end - 119.
            self.width = 4.42
            self.branch = union_all([paths[wid].buffer(2.35, cap_style='flat') for wid in DEPOT])
            self.depth = min(self.ground(line_point(self.line, s)) for s in np.linspace(115., 192., 25))-5.65
        else:
            self.line = join(paths, RAMP)
            self.entry = paths[RAMP[0]].length
            self.exit = self.entry + paths[RAMP[1]].length
            self.start, self.end = self.entry-96., self.exit+99.
            self.width = 2.85
            self.depth = min(self.ground(line_point(self.line, s))
                             for s in np.linspace(self.entry, self.exit, 20))-5.55

    def ground(self, p):
        return ground_at(self.packets, self.size, self.step, *p)

    def level(self, s):
        if self.entry <= s <= self.exit:
            return self.depth
        first = s < self.entry
        origin = self.start if first else self.end
        limit = self.entry if first else self.exit
        surface = self.ground(line_point(self.line, origin))
        return surface + (self.depth-surface)*smooth_ramp((s-origin)*np.sign(limit-origin), abs(limit-origin))

    def point(self, s, u=0.):
        f = unit(line_point(self.line, s+2.)-line_point(self.line, s-2.))
        return line_point(self.line, s) + normal2(f)*u

    def xyz(self, s, u, y):
        x, z = self.point(s, u)
        return np.array([x, y, z])

    def panel(self, name, corners, reverse=False):
        if reverse:
            corners = corners[::-1]
        self.paint.quad(name, *corners)
        if name in (WALL, ROOF):
            for face in self.paint.parts[name][-2:]:
                if abs(face[0, 4]) < .5:
                    face[:, 6:] = np.column_stack((face[:, 0]*face[0, 5] - face[:, 2]*face[0, 3], face[:, 1]))

    def strip(self, material, a, b, low, high, y0, y1, reverse=False):
        # Horizontal face ordered from the right edge to the next station.
        self.panel(material, [self.xyz(a, low, y0), self.xyz(a, high, y0),
                              self.xyz(b, high, y1), self.xyz(b, low, y1)], reverse)
        if material == BUS:
            for face in self.paint.parts[material][-2:]:
                for vertex in face:
                    coord = vertex[PLAN]
                    s = self.line.project(Point(coord))
                    side = self.point(s, 1.) - self.point(s)
                    vertex[6:] = [(coord-self.point(s)) @ side / 4.4, s/9.]

    def vertical(self, p, q, y, z, top, end, reverse=False, material=WALL):
        self.panel(material, [np.array([p[0], y, p[1]]), np.array([q[0], z, q[1]]),
                          np.array([q[0], end, q[1]]), np.array([p[0], top, p[1]])], reverse)

    def barrier(self, a, b, bottom, top):
        if top-bottom > .10:
            self.walls.append((a, b, bottom, top))

    def cut(self, a, b, covered):
        # The exact swept trapezoid clips even the large background triangles.
        half = self.width+.14
        quad = [self.point(a, -half), self.point(a, half), self.point(b, half), self.point(b, -half)]
        center = np.mean(quad, axis=0)
        planes = []
        for p, q in zip(quad, quad[1:]+quad[:1]):
            n = normal2(unit(q-p))
            if n @ (center-p) < 0:
                n *= -1
            planes.append([n[0], 0., n[1], .005-n@p])
        g = self.ground(center)
        planes.extend(([0., 1., 0., 1.5-g], [0., -1., 0., g+1.25]))
        cuts = self.paint_cuts if covered else self.cuts
        cuts.append((np.array(quad), np.array(planes)))

    def span(self, a, b):
        w = self.width
        y, z = self.level(a), self.level(b)
        s = (a+b)*.5
        covered = not self.bus and self.entry < s < self.exit
        self.cut(a, b, covered)
        self.strip(BUS if self.bus else FLOOR, a, b, -w, w, y, z)
        if self.bus:
            self.strip(YELLOW, a, b, -.06, .06, y+.014, z+.014)
        for side in (-1, 1):
            u = side*w
            p, q = self.point(a, u), self.point(b, u)
            if self.bus and side == 1 and self.branch.contains(Point((p+q)*.5)):
                self.vertical(p, q, y+4.99, z+4.99, self.ground(p)+.46, self.ground(q)+.46, True)
                self.strip(WALL, a, b, u, u+.32, self.ground(p)+.46, self.ground(q)+.46)
                continue
            edge = side*(w-.38)
            self.strip(WHITE, a, b, edge-.065, edge+.065, y+.013, z+.013)
            top = y+5.03 if covered else self.ground(p)+.46
            end = z+5.03 if covered else self.ground(q)+.46
            self.vertical(p, q, y-.05, z-.05, top, end, side > 0)
            outside = u+side*.32
            self.vertical(self.point(a, outside), self.point(b, outside),
                          top-.85, end-.85, top, end, side < 0)
            self.strip(WALL, a, b, min(u, outside), max(u, outside), top, end)
            self.barrier(self.point(a, u+side*.16), self.point(b, u+side*.16), min(y,z)-.1, min(top,end))
            curb = u-side*.18
            self.strip(WALL, a, b, min(curb,u), max(curb,u), y+.18, z+.18)
            self.vertical(self.point(a,curb), self.point(b,curb),
                          y, z, y+.18, z+.18, side>0, JOINT)
            if int(a/8) != int(b/8) and min(top-y,end-z) > 1.15:
                # Reflective studs on the retaining wall's expansion joints.
                for width, inset, lo, hi, material in (
                        (.023,.014,.18,min(top-y,end-z)-.02,JOINT),
                        (.16,.024,.72,.98,JOINT), (.12,.034,.76,.94,YELLOW)):
                    x = u - side*inset
                    self.vertical(self.point(s-width,x), self.point(s+width,x),
                                  y+lo,z+lo,y+hi,z+hi,side>0,material)
        if covered:
            self.strip(ROOF, a, b, -w, w, y+5.02, z+5.02, True)
            if int(s-self.entry) % 10 < 2:
                self.strip(LIGHT, a, b, -.19, .19, y+5., z+5., True)

    def beam(self, s, full):
        w = self.width+.31
        a, b = s-.25, s+.25
        y = self.level(s)+5.02 if full else self.ground(self.point(s))-.08
        height = self.ground(self.point(s))+.46-y
        self.strip(ROOF, a, b, -w, w, y, y, True)
        self.strip(ROOF, a, b, -w, w, y+height, y+height)
        for t in [a, b]:
            self.vertical(self.point(t, -w), self.point(t, w), y, y, y+height, y+height, t == a)

    def depot(self):
        # Trim the curved underground junction against the two-way trench.
        bank = [self.point(s, self.width) for s in self.stations]
        extent = Polygon(bank + [self.point(s, 55.) for s in self.stations[::-1]])
        branch = self.branch.intersection(extent)
        gate = self.paths['712426690']
        y = self.depth
        axis = unit(np.array(self.paths['712426703'].coords[-1])-self.paths['712426692'].coords[0])
        for tri in constrained_delaunay_triangles(branch).geoms:
            points = np.array([[x,y,z] for x,z in list(tri.exterior.coords)[:3]])
            if np.cross(points[1]-points[0], points[2]-points[0])[1] < 0:
                points = points[::-1]
            self.paint.triangle(BUS, *points)
            self.paint.parts[BUS][-1][:, 6:] = (points[:, PLAN] @ np.array([axis, normal2(axis)]).T) / [4.4, 9.]
            self.paint.triangle(ROOF, *(points[::-1]+[0., 5., 0.]))
        for poly in getattr(branch, 'geoms', [branch]):
            if poly.geom_type != 'Polygon':
                continue
            for ring in [poly.exterior, *poly.interiors]:
                coords = np.array(ring.coords)
                for p, q in zip(coords, coords[1:]):
                    center = Point((p+q)*.5)
                    if LineString(bank).distance(center) < .02 or np.linalg.norm(q-p)<.02:
                        continue
                    self.vertical(p, q, y-.02, y-.02, y+5.05, y+5.05)
                    self.vertical(q, p, y-.02, y-.02, y+5.05, y+5.05)
                    self.barrier(p, q, y-.1, y+5.)
                    if gate.distance(center) < .5:
                        inset = normal2(unit(q-p))*.04
                        if not branch.contains(Point((p+q)*.5+inset)):
                            inset *= -1
                        for k in np.arange(.16, 4.9, .24):
                            for reverse in (False,True):
                                self.vertical(p+inset,q+inset,y+k,y+k,y+k+.04,y+k+.04,reverse,JOINT)
        for wid in ('712426692','712426703'):
            path = self.paths[wid]
            for s in np.arange(2., path.length-1, 5.):
                p = line_point(path, s)
                d = unit(line_point(path,s+1.)-p)
                right = normal2(d)*.14
                self.panel(LIGHT, [np.array([v[0], y+4.98, v[1]]) for v in
                                   (p-right, p+right, p+right+d, p-right+d)], True)

    def build(self):
        self.stations = np.unique(np.r_[self.start, np.arange(self.start+2., self.end-.1, 2.),
                                        self.entry, self.exit, self.end])
        if self.bus:
            bank = LineString([self.point(s,self.width) for s in self.stations])
            hits = bank.intersection(self.branch.boundary)
            # Merge the two turning envelopes into one opening. The overlap
            # otherwise produces a 15 cm concrete spike at the lane split.
            edges = sorted(bank.project(p) for p in hits.geoms)
            mouth = substring(bank, edges[0]+.5, edges[-1]-.5)
            self.branch = self.branch.union(mouth.buffer(.24))
            self.stations = np.unique(np.r_[self.stations, [self.line.project(p) for p in
                                                          bank.intersection(self.branch.boundary).geoms]])
        for a,b in zip(self.stations, self.stations[1:]):
            self.span(a,b)
        if self.bus:
            self.depot()
            for s in np.arange(self.entry, self.exit, 18.):
                self.beam(s, False)
        else:
            for s in (self.entry, self.exit):
                self.beam(s, True)

    def adjust_packet(self, tile, offset):
        packet = self.packets[tile]
        packet['tunnelFloors'] = True
        for lane in packet['lanes']:
            match = re.search(r'-way-(\d+)-', lane['id'])
            if not match or match[1] not in self.paths or match[1] == '712426690':
                continue
            wid = match[1]
            lane['underground'] = True
            for key in ('localCenterline', 'trafficCenterline'):
                if not lane.get(key):
                    continue
                points = np.array(lane[key])
                path = LineString(points[:, PLAN]+offset)
                distances = np.unique(np.r_[0., path.length, np.arange(2., path.length, 2.),
                                             np.cumsum(np.linalg.norm(np.diff(points[:, PLAN],axis=0),axis=1))])
                result = []
                for distance in distances:
                    p = line_point(path, distance)
                    if result and np.linalg.norm(np.array(result[-1])[PLAN]+offset-p)<.01:
                        continue
                    s = self.line.project(Point(p))
                    if wid in DEPOT:
                        height = self.depth
                    elif self.start <= s <= self.end:
                        height = self.level(s)
                    else:
                        height = float(np.interp(distance, np.r_[0., np.cumsum(np.linalg.norm(
                            np.diff(points[:, PLAN],axis=0),axis=1))], points[:, 1]))
                    x,z = p-offset
                    result.append([round(x,4), round(height,4), round(z,4)])
                lane[key] = result
        for port in packet['ports']:
            if port['feature'].split('-')[-1] in self.paths:
                x,y,z = port['world']
                s = self.line.project(Point(x,z))
                if self.start < s < self.end:
                    port['world'][1] = round(self.level(s),4)
                    port['tangent'][1] = 0.
        for i,(p,q,low,high) in enumerate(self.walls):
            center = (p+q)*.5-offset
            if (center<0.).any() or (center>=self.size).any():
                continue
            d = q-p
            packet['physics'].append(dict(id=f'nqs-wall-{tile}-{i}', kind='wall', feature=f'nqs-wall-{tile}-{i}',
                localCenter=[*map(float, (center[0],(low+high)*.5,center[1]))],
                halfExtents=[.15, (high-low)*.5, np.linalg.norm(d)*.5+.01],
                rotationYXZ=[0.,math.atan2(d[0],d[1]),0.]))

    def export(self, tile, path, add_accessor, write_glb):
        doc, raw = read_glb(path)
        if MARKER in doc.get('extras', {}):
            return 0, 0
        offset = np.array([int(n)*self.size for n in tile.split('_')])
        self.adjust_packet(tile, offset)
        node = doc['nodes'][0]
        origin, scale = map(np.asarray, (node['translation'], node['scale']))
        parts = doc['meshes'][node['mesh']]['primitives']
        data = bytearray(raw)
        grid = defaultdict(list)
        for quad, planes in self.cuts:
            local = planes.copy()
            local[:,3] += planes[:,PLAN] @ offset
            for key in bins(quad.min(axis=0)-offset-.02,quad.max(axis=0)-offset+.02):
                grid[key].append(local)
        paint_grid = defaultdict(list)
        for quad, planes in self.paint_cuts:
            local = planes.copy()
            local[:,3] += planes[:,PLAN] @ offset
            for key in bins(quad.min(axis=0)-offset-.02,quad.max(axis=0)-offset+.02):
                paint_grid[key].append(local)
        draws = len(parts)
        delta = 0
        for part in list(parts):
            name = doc['materials'][part['material']]['name']
            if not name.startswith(('road.', 'ground.')):
                continue
            v,ix = mesh_arrays(doc,raw,part,scale,origin)
            faces = v[ix]
            kept = replace_faces(faces, grid, np.ones(len(faces), dtype=bool))
            if paint_grid and name.startswith(('road.marking','road.paint.')):
                # Retain transversal paint belonging to the surface intersection.
                current = np.asarray(kept) if kept is not None else faces
                edges = current[:,:,PLAN] - np.roll(current[:,:,PLAN],1,axis=1)
                lengths = np.linalg.norm(edges,axis=2)
                direction = edges[np.arange(len(edges)),lengths.argmax(axis=1)]
                direction /= np.maximum(lengths.max(axis=1)[:,None],1e-8)
                trimmed = replace_faces(current,paint_grid,np.ones(len(current),dtype=bool),direction)
                if trimmed is not None:
                    kept = trimmed
            if kept is None:
                continue
            delta += len(kept)-len(faces)
            if kept:
                append_geometry(doc,data,part,np.concatenate(kept),origin,scale,add_accessor)
            else:
                parts.remove(part)
        for name, tiles in self.paint.parts.items():
            vertices = np.asarray(tiles).copy()
            vertices[:,:,PLAN] -= offset
            clipped = clip_tile(vertices,self.size)
            if not clipped:
                continue
            part = {'material':len(doc['materials']), 'mode':4}
            doc['materials'].append({'name':name, 'pbrMetallicRoughness':{
                'baseColorFactor':[*COLORS[name],1.], 'metallicFactor':0., 'roughnessFactor':.86}})
            if name == LIGHT:
                doc['materials'][-1]['emissiveFactor'] = [.98,.90,.72]
            append_geometry(doc,data,part,np.concatenate(clipped),origin,scale,add_accessor)
            parts.append(part)
            delta += len(clipped)
        doc.setdefault('extras',{})[MARKER] = dict(ways=sorted(self.paths), floor=self.depth)
        write_glb(path,doc,compact_views(doc,data))
        return delta,len(parts)-draws


def apply_nqs_tunnels(output, indexed, packets, size, step, osm, project, add_accessor, write_glb, manifest=None):
    for tiles, refs, bus in ((HOJA, SOUTH+NORTH+DEPOT+('712426690','712426700'), True),
                             ((CALLE92,), RAMP, False)):
        if not all(t in indexed for t in tiles):
            continue
        paths = surveyed_paths(osm/f'candelaria_{tiles[-1]}.osm', refs, project)
        passage = Passage(packets,size,step,paths,bus)
        passage.build()
        if bus and manifest is not None:
            align_nqs(manifest, passage)
        for tile in tiles:
            spec = indexed[tile]
            delta, draws = passage.export(tile,output/spec['mesh'],add_accessor,write_glb)
            spec['triangles'] += delta
            spec['draws'] += draws
            spec['peakCellTriangles'] += max(delta,0)


def align_nqs(manifest, passage):
    """Keep the articulated bus centered through each transition and curve."""
    for name in ('route','reverseRoute'):
        guide = np.asarray(manifest[name])
        line = LineString(guide)
        bounds = [line.project(Point(passage.point(d))) for d in (0., passage.end)]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
        for i in np.flatnonzero((distance >= min(bounds)-32.) & (distance <= max(bounds)+32.)):
            u = (distance[i]-bounds[0])*passage.end/(bounds[1]-bounds[0])
            s = np.clip(u,0.,passage.end)
            across = 2.15 if name == 'route' else -6.86
            center = passage.point(s)
            normal = passage.point(s,1.)-center
            weight = 1.-smooth_ramp(abs(u-s),32.)
            guide[i] += normal*(across - normal@(guide[i]-center))*weight
        manifest[name] = guide.tolist()
