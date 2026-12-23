"""OSM bus underpasses in Soacha and at the NQS / Calle 80 interchange.

The short connections at the bus-only roundabout limit the available ramp
length. The vertical curves are fitted to the terrain and mapped crossings.
Carrera 68 already has raised decks over both service ways (1489199994/6).
"""
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh
from shapely.ops import substring

from regulatory_signage import tags
from route_grade import ground_at
from tunnel_calle26 import Crossing, corridor, triangles, union, xyz

TILES = ('-17_6', '-17_7', '-16_6', '-16_7', '1_-7', '2_-7')
# Incoming way, covered way, outgoing way, approach lengths and vertical runs.
# The additional 405056630 branch diverges immediately beyond 74458383.
GROUPS = (
    ((252142873, 553901261, 553901262, 77, 80, 77, 80),
     (1167192094, 553901265, 553901263, 61, 78, 61, 78)),
    ((1157069823, 74458383, 74458396, 79, 82, 79, 82),
     (1157069823, 74458383, 405056630, 79, 83, 79, 83),
     (1426290050, 74458409, 1180760959, 67, 76, 57, 76)),
    ((525013312, 67827542, 525013311, 76, 31, 76, 28),
     (525013309, 78275540, 525013310, 36, 71, 34, 71),
     (1017913987, 67828438, 375277378, 28, 83, 30, 83),
     (574905275, 67828440, 1017913988, 84, 27, 84, 30)),
)
# Half-widths of the transverse road ribbons removed by the original busway cut.
RING = range(1421172431, 1421172437)
FEEDERS = (500282186, 1422743844)
UPPER = {
    90873302: 5.25, 180493497: 3.5, 472166699: 3.5, 541054240: 5.25,
    913410251: 5.25, 1155265826: 5.25, 24234025: 3.5, 89976912: 3.5,
    913410250: 7., 1459310295: 3.5,
}
OVER_BUS = {252180141: 2.45, 1016300855: 3.6, 1459310297: 2.2, 1459310299: 2.2}


def survey(osm_dir, project):
    required = set(UPPER) | set(OVER_BUS) | set(RING) | set(FEEDERS)
    required.update(w for group in GROUPS for chain in group for w in chain[:3])
    covered = {chain[1] for group in GROUPS for chain in group}
    ways, nodes = {}, {}
    for tile in TILES:
        root = ET.parse(osm_dir / f'candelaria_{tile}.osm')
        for way in root.findall('way'):
            key = int(way.get('id'))
            if key in required:
                if key in covered and tags(way).get('tunnel') != 'yes':
                    raise ValueError(f'Check changed TransMilenio tunnel {key}')
                ways[key] = [ref.get('ref') for ref in way.findall('nd')]
        for n in root.findall('node'):
            nodes[n.get('id')] = (float(n.get('lon')), float(n.get('lat')))
    return {i: sh.LineString([project(nodes[r]) for r in ways[i]]) for i in required}


def align_surface_route(route, ways):
    # The sampled westbound trace partly follows the descending branch.
    # Return it to the through service way before the two tracks diverge.
    axis = ways[252180141]
    for i, (x, z) in enumerate(route):
        if -9710 < x < -9570:
            p = sh.Point(x, z)
            q = axis.interpolate(axis.project(p))
            if q.distance(p) < 6:
                t = min(1., (x+9710)/36., (-9570-x)/36.)
                route[i] = [round(x+t*(q.x-x), 3), round(z+t*(q.y-z), 3)]


def align_reverse_route(route, ways):
    """Keep the original stop sequence, blend onto the actual two ramp axes."""
    for before, wid, after in ((1167192094, 553901265, 553901263),
                               (1157069823, 74458383, 74458396)):
        path = sh.line_merge(sh.MultiLineString([ways[i] for i in (before, wid, after)]), directed=True)
        a = ways[before].length
        b = a + ways[wid].length
        for i, (x, z) in enumerate(route):
            if x > -9500 or x < -10500:
                continue
            point = sh.Point(x, z)
            s = path.project(point)
            if a-112 < s < b+112 and point.distance(path) < 6:
                q = path.interpolate(s)
                t = min(1., (s-a+112)/28, (b+112-s)/28)
                route[i] = [round(x+t*(q.x-x), 3), round(z+t*(q.y-z), 3)]


class BusCrossing(Crossing):
    def __init__(self, number, ways, ground):
        self.name, self.ground = f'bus{number}', ground
        self.profile = None
        self.service = {}
        self.service_road = sh.Polygon()
        self.ids, self.paths, self.ramps = set(), [], []
        self.depth = 5.45 if number < 2 else 5.18
        caps, cuts, shapes = [], [], []
        for before, wid, after, start, end, run_in, run_out in GROUPS[number]:
            self.ids.update(map(str, (before, wid, after)))
            chain = [substring(ways[before], -start, ways[before].length),
                     ways[wid], substring(ways[after], 0, end)]
            line = sh.line_merge(sh.MultiLineString(chain), directed=True)
            if line.geom_type != 'LineString':
                raise ValueError(f'Disconnected busway links at {wid}')
            width = 2.28
            self.paths.append((line, 0, width))
            shapes.append(corridor(line, width))
            for length, arm in ((run_in, line), (run_out, line.reverse())):
                a = np.asarray(arm.coords[0])
                d = np.asarray(arm.interpolate(1.).coords[0]) - a
                across = np.array([d[1], -d[0]]) * (width + .1)
                cap = sh.LineString([a-across, a+across])
                if length > 40:
                    caps.append(cap)
                self.ramps.append((cap, length, arm))
                cuts.append(corridor(substring(arm, 0., length), width+.1))
        self.ring = None
        self.shared = sh.Polygon()
        if number == 2:
            # Both southern tunnel pairs feed the same bus-only rotary.
            # Lower it as one unit so the ramps have room below the NQS
            # slip road without a step at the four short OSM connectors.
            self.ids.update(map(str, (*RING, *FEEDERS)))
            # The paired Calle 80 busways share a cut at their narrowest.
            # Draw one opposing-flow stripe midway between their OSM axes.
            a, b = self.paths[-2][0], self.paths[-1][0]
            midpoints = []
            for p in a.segmentize(1.5).coords:
                q = b.interpolate(b.project(sh.Point(p)))
                if q.distance(sh.Point(p)) < 5.2:
                    midpoints.append((np.asarray(p) + q.coords[0]) / 2)
            if len(midpoints) >= 2:
                self.shared = corridor(sh.LineString(midpoints), .075)
            self.ring = sh.line_merge(sh.MultiLineString([ways[i] for i in RING]))
            self.feeds = (substring(ways[FEEDERS[0]], -44., ways[FEEDERS[0]].length),
                          substring(ways[FEEDERS[1]], 0., 44.).reverse())
            for line in (self.ring, *self.feeds):
                area = corridor(line, 2.4)
                shapes.append(area)
                cuts.append(area)
            for line in self.feeds:
                a = np.asarray(line.coords[0])
                d = np.asarray(line.interpolate(1.).coords[0]) - a
                across = np.array([d[1], -d[0]]) * 2.5
                caps.append(sh.LineString([a-across, a+across]))
        self.shape = union(shapes).buffer(.48).buffer(-.48).simplify(.01)
        self.bus = self.shape if number < 2 else sh.Polygon()
        self.axes = [path for path, _, _ in self.paths]
        # Light the soffits, then paint only outer edges at shared merges.
        self.paths = [(axis, 1, 2.28) for axis in self.axes]
        if number == 1:
            self.paths.pop(1)  # 405056630 branches beyond the covered span.
        self.caps = union(caps)
        self.open = self.shape.intersection(union(cuts).buffer(.2))
        self.cover = self.shape.difference(self.open)
        self.upper_bus = union([corridor(ways[i], w) for i,w in OVER_BUS.items()]).intersection(self.cover)
        self.upper = union([corridor(ways[i], w) for i,w in UPPER.items()]).intersection(self.cover)
        self.upper = self.upper.union(self.upper_bus)
        self.bounds = self.shape.bounds

    @lru_cache(maxsize=25000)
    def drop(self, x, z):
        # Opposite portals can be offset by 20 m in plan. A nearby ramp
        # must never distort the vertical profile of this carriageway.
        p = sh.Point(x, z)
        if self.ring is not None:
            base = 3.55
            if self.ring.distance(p) < 2.55:
                return base
            for line in self.feeds:
                if line.distance(p) < 2.6:
                    return base * min(1., line.project(p)/37.)
        f, initial = 1., 0.
        for _, length, arm in self.ramps:
            if arm.distance(p) > 3.1:
                continue
            s = arm.project(p)
            if s < length and s / length < f:
                if length <= 40:
                    initial = base
                    # At a fork the wall and the floor of the rotary meet
                    # the ramp along a curve, several metres past its axis.
                    start = 11. if length == 30 and arm.coords[0][0] > 1200 else 8.
                    f = max(0., (s-start) / (length-start))
                else:
                    f = s / length
        eased = 5*f*f if f < .1 else f-.05 if f < .9 else .9 - 5*(1.-f)**2
        return initial + (self.depth-initial) * eased / .9

    def floor(self, p):
        return self.ground(*p) - self.drop(*p) + .04

    def mesh(self, tile_bounds):
        faces, boxes = super().mesh(tile_bounds)
        # Set the panel UVs in lane coordinates rather than global XZ.
        # Keep the actual articulated bus tracks clear of stripes at forks.
        for tri in faces['tunnel.busway']:
            axes = (self.axes[0], self.axes[-1])
            axis = min(axes, key=lambda a: a.distance(sh.Point(tri[:, [0,2]].mean(axis=0))))
            for v in tri:
                p = sh.Point(v[0], v[2])
                s = axis.project(p)
                tangent = np.array(axis.interpolate(min(axis.length, s+.5)).coords[0]) - np.array(
                    axis.interpolate(max(0, s-.5)).coords[0])
                side = tangent[::-1] * [1, -1] / np.linalg.norm(tangent)
                v[6:] = [np.dot(v[[0,2]]-axis.interpolate(s).coords[0], side)/4., s/9.]
        for tri in triangles(self.shared.intersection(self.shape.buffer(-.75)).intersection(tile_bounds), 2):
            self.face('tunnel.yellow', [xyz(p, self.floor(p)+.025) for p in tri])
        edges = self.shape.buffer(-.38).difference(self.shape.buffer(-.53))
        edges = edges.difference(self.caps.buffer(1.)).intersection(tile_bounds)
        for tri in triangles(edges, 2):
            self.face('tunnel.stripe', [xyz(p, self.floor(p)+.025) for p in tri])
        faces['ground.grass'].extend(faces.pop('ground.brickPavers', []))
        # Reconnect the bus lanes on the upper level, with their own paving.
        for tri in triangles(self.upper_bus.intersection(tile_bounds), 3):
            self.face('road.busway', [xyz(p, self.ground(*p)+.04) for p in tri])
        return faces, boxes


def crossings(ways, packets, size, step):
    def ground(x, z):
        return ground_at(packets, size, step, x, z)
    return [BusCrossing(i, ways, ground) for i in range(len(GROUPS))]


def apply_tunnels(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb, reverse_route, route):
    from tunnel_calle26 import rebuild
    if not all(t in indexed for t in TILES):
        return 0, 0
    ways = survey(osm_dir, project)
    groups = crossings(ways, packets, size, step)
    total = added = 0
    for tile in TILES:
        spec = indexed[tile]
        delta, draws, boxes = rebuild(output/spec['mesh'], tile, packets[tile], size,
                                      groups, add_accessor, write_glb)
        spec['triangles'] += delta
        spec['draws'] += draws
        spec['peakCellTriangles'] += max(0, delta)
        total += delta
        added += boxes
    if total:
        align_reverse_route(reverse_route, ways)
        align_surface_route(route, ways)
    return total, added
