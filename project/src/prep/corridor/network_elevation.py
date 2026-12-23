"""Solve vertical profiles on surveyed OSM paths before generating geometry.

Heights are absolute game Y. Profile knots are shared by OSM node ID, not
by horizontal proximity. Geometric crossings impose clearance only when
the mapped layer ordering puts a bridge above another path. A component
that cannot satisfy its constraints is reported with no substitute ramp.
"""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import heapq
import math

from scipy.optimize import linprog
from scipy.sparse import coo_matrix


DRIVABLE = frozenset({
    'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link',
    'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'unclassified',
    'residential', 'living_street', 'service', 'busway',
})
WALKABLE = frozenset({'footway', 'steps', 'pedestrian', 'cycleway', 'path'})
NOT_PRESENT = frozenset({'', 'no', 'false', '0', 'proposed', 'construction'})
# Geometry contract: 4.5 m vehicle envelope, plus the generator's deck shell.
VEHICLE_CLEARANCE = 4.5
WALK_CLEARANCE = 2.5
ROAD_DECK_DEPTH = .78
FOOT_DECK_DEPTH = .38
# Allow for the packed centimetre grid and the measured road finish above the DEM datum.
VEHICLE_CLEARANCE_ALLOWANCE = .03
SAMPLE_SPACING = 4.
MAX_GRADE_CHANGE_PER_M = .006


@dataclass(frozen=True)
class ElevationAnchor:
    way: str
    station: float
    height: float
    source: str


@dataclass(frozen=True)
class ElevationFloor:
    way: str
    station: float
    height: float
    source: str


@dataclass(frozen=True)
class GradeException:
    way: str
    max_grade: float
    source: str


@dataclass(frozen=True)
class ElevationIssue:
    kind: str
    ways: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class WayProfile:
    stations: tuple[float, ...]
    points: tuple[tuple[float, float, float], ...]
    roles: tuple[str, ...]

    def point_at(self, station):
        """Interpolate the surveyed centerline between its render knots."""
        station = min(max(station, self.stations[0]), self.stations[-1])
        i = min(bisect_right(self.stations, station) - 1, len(self.stations) - 2)
        a, b = self.stations[i:i + 2]
        amount = (station - a) / (b - a)
        return tuple(v + amount * (w - v) for v, w in zip(self.points[i], self.points[i + 1]))

    def height_at(self, station):
        return self.point_at(station)[1]

    def station_at_xz(self, x, z):
        """Project a lateral mesh vertex to the nearest point of this particular way."""
        best = (math.inf, 0.)
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            dx, dz = b[0] - a[0], b[2] - a[2]
            amount = min(1., max(0., ((x - a[0]) * dx + (z - a[2]) * dz) / (dx * dx + dz * dz)))
            distance = (x - a[0] - amount * dx)**2 + (z - a[2] - amount * dz)**2
            station = self.stations[i] + amount * (self.stations[i + 1] - self.stations[i])
            best = min(best, (distance, station))
        return best[1]

    def height_at_xz(self, x, z):
        return self.height_at(self.station_at_xz(x, z))


@dataclass(frozen=True)
class NetworkElevation:
    profiles: dict[str, WayProfile]
    issues: tuple[ElevationIssue, ...]
    crossings: tuple["Crossing", ...]


@dataclass(frozen=True)
class _Path:
    id: str
    refs: tuple[str, ...]
    xz: tuple[tuple[float, float], ...]
    stations: tuple[float, ...]
    highway: str
    layer: int
    bridge: bool
    busway: bool
    crossing: bool

    @property
    def drives(self):
        return self.highway in DRIVABLE or self.busway

    @property
    def nominal(self):
        return .21 if self.busway else .17 if self.drives or self.crossing else .34

    @property
    def role(self):
        if self.highway == 'steps':
            return 'stairs'
        if self.bridge:
            return 'bridge' if self.drives else 'footbridge'
        return 'busway' if self.busway else 'road' if self.drives else 'walk'


@dataclass(frozen=True)
class Crossing:
    upper: str
    lower: str
    upper_station: float
    lower_station: float
    position: tuple[float, float]
    rise: float


@dataclass(frozen=True)
class _Segment:
    path: _Path
    i: int

    @property
    def ends(self):
        return self.path.xz[self.i:self.i + 2]

    def station(self, t):
        low, high = self.path.stations[self.i:self.i + 2]
        return round(low + t * (high - low), 6)


def _paths(nodes, ways, bus_ways):
    result = {}
    for key, (refs, tags) in sorted(ways.items()):
        highway = tags.get('highway', '')
        if (highway not in DRIVABLE and highway not in WALKABLE and key not in bus_ways
                or highway in NOT_PRESENT or tags.get('area') == 'yes'):
            continue
        if any(ref not in nodes for ref in refs):
            continue
        distinct = []
        xz = []
        stations = []
        for ref in refs:
            point = tuple(nodes[ref][:2])
            if xz and math.dist(point, xz[-1]) < 1e-5:
                continue
            stations.append(stations[-1] + math.dist(xz[-1], point) if xz else 0.)
            xz.append(point)
            distinct.append(ref)
        if len(xz) < 2:
            continue
        bridge = tags.get('bridge', '') not in NOT_PRESENT
        tunnel = tags.get('tunnel') in ('yes', 'avalanche_protector')
        default_layer = 1 if bridge else -1 if tunnel else 0
        try:
            layer = int(tags.get('layer', default_layer))
        except ValueError:
            layer = default_layer
        crossing = tags.get('footway') == 'crossing' or tags.get('cycleway') == 'crossing' or 'crossing' in tags
        result[key] = _Path(key, tuple(distinct), tuple(xz), tuple(stations), highway,
                            layer, bridge, key in bus_ways or highway == 'busway', crossing)
    return result


def _bins(segment):
    a, b = segment.ends
    size = 40.
    for x in range(math.floor(min(a[0], b[0]) / size), math.floor(max(a[0], b[0]) / size) + 1):
        for z in range(math.floor(min(a[1], b[1]) / size), math.floor(max(a[1], b[1]) / size) + 1):
            yield x, z


def _intersection(upper, lower):
    start, end = upper.ends
    other, finish = lower.ends
    ux, uz = end[0] - start[0], end[1] - start[1]
    vx, vz = finish[0] - other[0], finish[1] - other[1]
    dx, dz = other[0] - start[0], other[1] - start[1]
    cross = ux * vz - uz * vx
    if abs(cross) < 1e-8:
        return None
    u, v = (dx * vz - dz * vx) / cross, (dx * uz - dz * ux) / cross
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    thickness = ROAD_DECK_DEPTH if upper.path.drives else FOOT_DECK_DEPTH
    clearance = VEHICLE_CLEARANCE + VEHICLE_CLEARANCE_ALLOWANCE if lower.path.drives else WALK_CLEARANCE
    return Crossing(upper.path.id, lower.path.id, upper.station(u), lower.station(v),
                    (start[0] + u * ux, start[1] + u * uz), clearance + thickness)


def _crossings(paths):
    bins = defaultdict(list)
    for path in paths.values():
        if path.bridge:
            for i in range(len(path.refs) - 1):
                segment = _Segment(path, i)
                for key in _bins(segment):
                    bins[key].append(segment)
    found = {}
    for path in paths.values():
        for i in range(len(path.refs) - 1):
            lower = _Segment(path, i)
            candidates = {(segment.path.id, segment.i): segment
                          for key in _bins(lower) for segment in bins.get(key, ())}
            for upper in candidates.values():
                if upper.path.id == path.id or upper.path.layer <= path.layer:
                    continue
                if set(upper.path.refs[upper.i:upper.i + 2]).intersection(path.refs[i:i + 2]):
                    continue
                crossing = _intersection(upper, lower)
                if crossing:
                    key = (crossing.upper, crossing.lower, crossing.upper_station, crossing.lower_station)
                    found[key] = crossing
    return tuple(found[key] for key in sorted(found))


def _neighbors(paths):
    graph = defaultdict(dict)
    users = defaultdict(set)
    for path in paths.values():
        for ref in path.refs:
            users[ref].add(path.id)
        for i, (a, b) in enumerate(zip(path.refs, path.refs[1:])):
            length = path.stations[i + 1] - path.stations[i]
            graph[a][b] = graph[b][a] = length
    return graph, users


def _bridge_groups(paths, users, crossings, seeds):
    links = defaultdict(set)
    bridges = {key for key, way in paths.items() if way.bridge}
    for way in bridges:
        for ref in paths[way].refs:
            links[way].update(users[ref] & bridges)
    for crossing in crossings:
        if crossing.lower in bridges:
            links[crossing.upper].add(crossing.lower)
            links[crossing.lower].add(crossing.upper)
    groups = []
    seen = set()
    for seed in sorted(bridges if seeds is None else seeds & bridges):
        if seed in seen:
            continue
        group = {seed}
        pending = [seed]
        while pending:
            new = links[pending.pop()] - group
            group.update(new)
            pending.extend(sorted(new))
        groups.append(group)
        seen.update(group)
    return groups


def _distances(graph, seeds, limit):
    distances = dict.fromkeys(seeds, 0.)
    queue = [(0., ref) for ref in seeds]
    heapq.heapify(queue)
    while queue:
        distance, ref = heapq.heappop(queue)
        if distance != distances[ref]:
            continue
        for other, length in graph[ref].items():
            candidate = distance + length
            if candidate < limit and candidate < distances.get(other, math.inf):
                distances[other] = candidate
                heapq.heappush(queue, (candidate, other))
    return distances


@dataclass(frozen=True)
class _Knot:
    key: tuple
    station: float
    point: tuple[float, float]
    moves: bool


def _approach_regions(groups, paths, graph, users, crossings, influence):
    """Merge solves whenever their movable or crossing ways would interact."""
    regions = []
    parents = {}
    ownership = {}

    def root(index):
        while index in parents:
            index = parents[index]
        return index

    for index, group in enumerate(groups):
        distances = _distances(graph, {ref for key in group for ref in paths[key].refs}, influence)
        affected = {key for ref in distances for key in users[ref]}
        crossing_ways = {crossing.lower for crossing in crossings if crossing.upper in group}
        for key in sorted(affected | crossing_ways):
            previous = root(ownership.setdefault(key, index))
            current = root(index)
            if previous != current:
                parents[previous] = current
        regions.append((group, distances, affected))
    merged = {}
    for index, (group, distances, affected) in enumerate(regions):
        bridges, shared_distances, shared_ways = merged.setdefault(root(index), (set(), {}, set()))
        bridges.update(group)
        shared_ways.update(affected)
        for ref, distance in distances.items():
            shared_distances[ref] = min(distance, shared_distances.get(ref, math.inf))
    return merged.values()


def _knots(path, distances, extras, influence):
    first = path.refs[0]
    knots = [_Knot(('node', first), 0., path.xz[0], first in distances)]
    for i, (a, b) in enumerate(zip(path.refs, path.refs[1:])):
        lo, hi = path.stations[i:i + 2]
        da, db = (distances.get(ref, math.inf) for ref in (a, b))
        cuts = [max(lo, min(hi, lo + influence - da)), min(hi, max(lo, hi - influence + db))]
        if min(da, db) < influence:
            pieces = math.ceil((hi - lo) / SAMPLE_SPACING)
            cuts.extend(lo + (hi - lo) * j / pieces for j in range(1, pieces))
        cuts.extend(s for s in extras if lo < s < hi)
        pa, pb = path.xz[i:i + 2]
        for s in sorted({round(k, 6) for k in cuts if lo + 1e-5 < k < hi - 1e-5}):
            t = (s - lo) / (hi - lo)
            point = (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t)
            moves = min(da + s - lo, db + hi - s) < influence - 1e-5
            knots.append(_Knot(('way', path.id, s), s, point, moves))
        knots.append(_Knot(('node', b), hi, pb, b in distances))
    return knots


def _station_key(knots, station):
    return min(knots, key=lambda knot: abs(knot.station - station)).key


class _System:
    def __init__(self):
        self.targets = {}
        self.variable = set()
        self.rows = []
        self.terrain_transitions = []

    def add(self, key, target, active):
        self.targets[key] = min(self.targets.get(key, math.inf), target)
        if active:
            self.variable.add(key)

    def limit(self, deltas, maximum):
        active = defaultdict(float)
        for key, coefficient in deltas:
            if key in self.variable:
                active[key] += coefficient
            else:
                maximum -= coefficient * self.targets[key]
        self.rows.append(({key: value for key, value in active.items() if value}, maximum))

    def symmetric(self, deltas, maximum):
        self.limit(deltas, maximum)
        self.limit([(key, -value) for key, value in deltas], maximum)

    def transition(self, deltas, maximum, *, bridge):
        terrain = abs(sum(self.targets[key] * value for key, value in deltas))
        if not bridge and terrain > maximum + 1e-8:
            # Natural streets at the edge of a solve retain their sampled slope.
            # An interval changed by the ramp must satisfy the actual ramp limit.
            self.terrain_transitions.append((deltas, maximum))
            self.symmetric(deltas, terrain)
        else:
            self.symmetric(deltas, maximum)

    def solve(self):
        pending = self.terrain_transitions
        while True:
            heights = self._run()
            if heights is None:
                return None
            remaining, changed = [], False
            for deltas, maximum in pending:
                amount = abs(sum(heights[key] * fraction for key, fraction in deltas))
                modified = any(abs(heights[key] - self.targets[key]) > .005 for key, _ in deltas)
                if amount > maximum + 1e-8 and modified:
                    self.symmetric(deltas, maximum)
                    changed = True
                else:
                    remaining.append((deltas, maximum))
            if not changed:
                return heights
            pending = remaining

    def _run(self):
        if any(not row and limit < -1e-8 for row, limit in self.rows):
            return None
        order = sorted(self.variable)
        if not order:
            return self.targets.copy()
        columns = {key: i for i, key in enumerate(order)}
        rows, cols, values, bounds = [], [], [], []
        for row, limit in self.rows:
            if not row:
                continue
            rows.extend([len(bounds)] * len(row))
            cols.extend(columns[key] for key in row)
            values.extend(row.values())
            bounds.append(limit)
        n = len(order)
        for i, key in enumerate(order):
            k = len(bounds)
            rows.extend((k, k, k + 1, k + 1))
            cols.extend((i, n + i, i, n + i))
            values.extend((1., -1., -1., -1.))
            target = self.targets[key]
            bounds.extend((target, -target))
        matrix = coo_matrix((values, (rows, cols)), shape=(len(bounds), 2 * n)).tocsc()
        result = linprog([0.] * n + [1.] * n, A_ub=matrix, b_ub=bounds,
                         bounds=[(None, None)] * n + [(0., None)] * n, method='highs')
        return {**self.targets, **dict(zip(order, result.x[:n]))} if result.success else None


def _bend(system, a, b, c, u, v, *, bridge):
    system.transition([(a, 1 / u), (b, -1 / u - 1 / v), (c, 1 / v)],
                      MAX_GRADE_CHANGE_PER_M * (u + v) / 2., bridge=bridge)


def _continues(a, b, c):
    u = (a[0] - b[0], a[1] - b[1])
    v = (c[0] - b[0], c[1] - b[1])
    return (u[0] * v[0] + u[1] * v[1]) < -.94 * math.hypot(*u) * math.hypot(*v)


def _profile_constraints(system, paths, knots, exceptions, strict_approaches):
    arms = defaultdict(list)
    for key, items in knots.items():
        path = paths[key]
        if path.highway == 'steps':
            continue
        limit = exceptions.get(key, .08 if path.drives else .10)
        for a, b in zip(items, items[1:]):
            if a.moves or b.moves:
                system.transition([(a.key, -1.), (b.key, 1.)], limit * (b.station - a.station),
                                  bridge=path.bridge or key in strict_approaches)
        for a, b, c in zip(items, items[1:], items[2:]):
            if a.moves or b.moves or c.moves:
                _bend(system, a.key, b.key, c.key, b.station - a.station, c.station - b.station,
                      bridge=path.bridge)
        for i, b in enumerate(items):
            if b.key[0] != 'node':
                continue
            for a in items[max(0, i - 1):i] + items[i + 1:i + 2]:
                arms[b.key].append((key, path.drives, a, b))
    for ways in arms.values():
        for i, (left, drives, a, b) in enumerate(ways):
            for right, other_drives, c, _ in ways[i + 1:]:
                if (left != right and drives == other_drives and (a.moves or b.moves or c.moves)
                        and _continues(a.point, b.point, c.point)):
                    _bend(system, a.key, b.key, c.key, abs(b.station - a.station), math.dist(b.point, c.point),
                          bridge=paths[left].bridge or paths[right].bridge)


def solve_network(nodes, ways, ground, *, bus_ways=(), anchors=(), floors=(), exceptions=(),
                  bridge_ways=None, fixed_ways=(), influence=150., strict_walk_approaches=False):
    """Solve mapped bridge groups and their real approaches without altering inputs.

    `nodes` and `ways` follow `build_candelaria_tiles.load_merged_osm` and
    `ground(x, z)` returns the undressed DEM in export datum. `bridge_ways`
    may limit a diagnostic to specified bridges and their linked spans.
    Only profiles backed by clearance or a surveyed elevation anchor are
    returned. `floors` add minimum permitted heights from surveyed roadway
    envelopes. `fixed_ways` holds specified surfaces at their ground datum
    while solving nearby work, for example roads during a footbridge pilot.
    `strict_walk_approaches` also applies the 10% limit to newly built pedestrian
    approaches where a mapped path meets the end of a bridge.
    An unresolved crossing, landing or infeasible network stays
    visible in `issues` for the caller to handle before building geometry.
    """
    if not math.isfinite(influence) or influence <= SAMPLE_SPACING:
        raise ValueError('approach influence must exceed the elevation knot spacing')
    paths = _paths(nodes, ways, set(bus_ways))
    fixed_ways = set(fixed_ways)
    crossings = _crossings(paths)
    graph, users = _neighbors(paths)
    groups = _bridge_groups(paths, users, crossings, None if bridge_ways is None else set(bridge_ways))
    anchor_ways = defaultdict(list)
    floor_ways = defaultdict(list)
    for constraints, by_way in ((anchors, anchor_ways), (floors, floor_ways)):
        for anchor in constraints:
            path = paths.get(anchor.way)
            if (not path or not anchor.source or not math.isfinite(anchor.height)
                    or not 0 <= anchor.station <= path.stations[-1]):
                raise ValueError(f'invalid surveyed elevation constraint {anchor!r}')
            by_way[anchor.way].append(anchor)
    grade_limits = {}
    for exception in exceptions:
        if exception.way not in paths or not exception.source or not 0 < exception.max_grade < 1:
            raise ValueError(f'invalid sourced grade exception {exception!r}')
        grade_limits[exception.way] = exception.max_grade

    issues = []
    profiles = {}
    used_crossings = []
    evidenced = {crossing.upper for crossing in crossings} | anchor_ways.keys() | floor_ways.keys()
    known = []
    for group in groups:
        if group & evidenced:
            known.append(group)
        else:
            issues.append(ElevationIssue('unverified-span', tuple(sorted(group)),
                                        'No mapped road crossing or surveyed deck elevation'))
    for group, distance, affected in _approach_regions(known, paths, graph, users, crossings, influence):
        related = [crossing for crossing in crossings if crossing.upper in group]
        used_crossings.extend(related)
        participating = affected | {crossing.lower for crossing in related}
        extras = defaultdict(set)
        for crossing in related:
            extras[crossing.upper].add(crossing.upper_station)
            extras[crossing.lower].add(crossing.lower_station)
        surveyed = [anchor for key in sorted(participating) for anchor in anchor_ways.get(key, ())]
        clearance_floors = [floor for key in sorted(group) for floor in floor_ways.get(key, ())]
        for anchor in (*surveyed, *clearance_floors):
            extras[anchor.way].add(anchor.station)
        knots = {key: _knots(paths[key], distance, extras[key], influence) for key in sorted(participating)}
        system = _System()
        bases = {}
        fixed = {knot.key for key in participating & fixed_ways for knot in knots[key]}
        for key, items in knots.items():
            path = paths[key]
            for knot in items:
                base = bases.setdefault(knot.key, ground(*knot.point))
                system.add(knot.key, base + path.nominal, knot.moves and knot.key not in fixed)
        for crossing in related:
            high = _station_key(knots[crossing.upper], crossing.upper_station)
            low = _station_key(knots[crossing.lower], crossing.lower_station)
            system.limit([(low, 1.), (high, -1.)], -crossing.rise)
            if not paths[crossing.lower].bridge and paths[crossing.lower].layer >= 0:
                system.limit([(low, -1.)], -system.targets[low])
        for anchor in surveyed:
            key = _station_key(knots[anchor.way], anchor.station)
            system.limit([(key, 1.)], anchor.height)
            system.limit([(key, -1.)], -anchor.height)
        for floor in clearance_floors:
            key = _station_key(knots[floor.way], floor.station)
            system.limit([(key, -1.)], -floor.height)
        for key in sorted(group):
            path = paths[key]
            for knot in knots[key]:
                system.limit([(knot.key, -1.)], -bases[knot.key] - path.nominal)
            for ref in (path.refs[0], path.refs[-1]):
                if len(users[ref]) == 1:
                    issues.append(ElevationIssue('unmapped-landing', (key,), f'OSM node {ref} has no surveyed continuation'))
        # Approaches cannot be buried by the unchanged terrain heightfield.
        for key in sorted(affected - group - fixed_ways):
            if not paths[key].bridge:
                for knot in knots[key]:
                    if knot.moves:
                        system.limit([(knot.key, -1.)], -(bases[knot.key] + .08))
        strict_approaches = set()
        if strict_walk_approaches:
            for key in group:
                path = paths[key]
                if path.drives:
                    continue
                for ref in (path.refs[0], path.refs[-1]):
                    strict_approaches.update(way for way in users[ref] if not paths[way].drives)
            strict_approaches.difference_update(fixed_ways)
        _profile_constraints(system, paths, knots, grade_limits, strict_approaches)
        result = system.solve()
        if result is None:
            issues.append(ElevationIssue('infeasible-profile', tuple(sorted(group)),
                                        'Clearance, DEM, mapped approaches and grade limits cannot all be met'))
            continue
        for key in sorted(affected):
            if paths[key].bridge and key not in group:
                continue
            items = knots[key]
            role = paths[key].role
            stations = tuple(knot.station for knot in items)
            points = tuple((knot.point[0], result[knot.key], knot.point[1]) for knot in items)
            roles = tuple(
                'raised-approach' if role in ('road', 'busway', 'walk')
                and max(result[knot.key] - system.targets[knot.key] for knot in (a, b)) > .03 else role
                for a, b in zip(items, items[1:])
            )
            profiles[key] = WayProfile(stations, points, roles)
    return NetworkElevation(profiles, tuple(issues), tuple(used_crossings))
