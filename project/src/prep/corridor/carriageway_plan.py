"""Plan shared pavement joins once, before the corridor clips roads into cells."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Callable

from carriageway_surface import (ORDINARY_ROAD_DIMENSIONS, ROAD_HEIGHT, JunctionPatch, JunctionUnavailable,
                                 RoadArm, RoadSection, build_junction)


ORDINARY_ROADS = {'residential', 'unclassified', 'living_street'}
CARRIAGEWAYS = ORDINARY_ROADS | {
    'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link',
    'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'service',
    'track', 'road', 'busway', 'bus_guideway',
}


@dataclass(frozen=True)
class GroundProfile:
    refs: tuple[str, ...]
    stations: tuple[float, ...]
    points: tuple[tuple[float, float, float], ...]
    ground: Callable[[float, float], float]

    @property
    def roles(self):
        return ('road',) * (len(self.stations) - 1)

    def height_at(self, station):
        i = max(0, min(len(self.stations) - 2, bisect_right(self.stations, station) - 1))
        a, b = self.points[i:i + 2]
        start, stop = self.stations[i:i + 2]
        t = (station - start) / (stop - start)
        return self.ground(a[0] + (b[0] - a[0]) * t, a[2] + (b[2] - a[2]) * t) + ROAD_HEIGHT


@dataclass(frozen=True)
class JunctionPlan:
    patches: tuple[JunctionPatch, ...]
    strips: dict[str, tuple[GroundProfile, tuple[RoadSection, ...]]]
    retained: dict[str, str]


def _ground_profile(refs, nodes, ground):
    stations = [0.]
    xz = [nodes[ref][:2] for ref in refs]
    for a, b in zip(xz, xz[1:]):
        length = math.dist(a, b)
        if length < .15:
            raise JunctionUnavailable('way has repeated or near-coincident survey vertices')
        stations.append(stations[-1] + length)
    return GroundProfile(tuple(refs), tuple(stations), tuple((x, ground(x, z) + ROAD_HEIGHT, z) for x, z in xz), ground)


def _ordinary(tags):
    return (tags['highway'] in ORDINARY_ROADS and tags.get('layer', '0') == '0'
            and all(tags.get(key, 'no') == 'no' for key in ('bridge', 'tunnel', 'covered', 'area'))
            and tags.get('junction', '') not in ('roundabout', 'circular')
            and tags.get('access', 'yes') not in ('no', 'private')
            and tags.get('sidewalk', 'both') in ('both', 'yes')
            and tags.get('lanes', '2') in ('1', '2')
            and tags.get('width', '6.2') in ('6.2', '6.2 m'))


def _sections(profile, cuts):
    sections = []
    start = 0.
    entering = None
    for low, high, before, after in sorted(cuts, key=lambda span: span[0]):
        if low < start:
            raise ValueError('junction cuts overlap on the same road')
        if low > start:
            sections.append(RoadSection(start, low, entering, before))
        start, entering = high, after
    if start < profile.stations[-1]:
        sections.append(RoadSection(start, profile.stations[-1], entering))
    return tuple(sections)


def plan_ordinary_junctions(nodes, ways, ground, *, exclude=(), selected=()):
    """Use common OSM IDs, preserving the existing strips at unsupported joins."""
    excluded = set(exclude)
    selected = set(selected)
    incidence = defaultdict(list)
    for way, (refs, tags) in ways.items():
        if tags.get('highway') not in CARRIAGEWAYS and way not in excluded:
            continue
        for i, ref in enumerate(refs):
            if ref in nodes:
                incidence[ref].extend((way, i, direction) for direction in (-1, 1)
                                      if 0 <= i + direction < len(refs))
    candidates = {key for key, arms in incidence.items()
                  if len(arms) >= 3 and any(ways[way][1].get('highway') in ORDINARY_ROADS for way, _, _ in arms)}
    bounding_nodes = candidates | selected
    cuts = defaultdict(list)
    profiles = {}
    patches = []
    retained = {}
    for node in sorted(selected or candidates):
        try:
            arms = incidence.get(node, ())
            if len(arms) not in (3, 4):
                raise JunctionUnavailable('requires three or four mapped carriageway approaches')
            road_arms = []
            for way, i, direction in arms:
                refs, tags = ways[way]
                if way in excluded or not _ordinary(tags):
                    raise JunctionUnavailable(f'way {way} is outside the same-level ordinary street scope')
                if any(ref not in nodes for ref in refs) or len(set(refs)) != len(refs):
                    raise JunctionUnavailable(f'way {way} has incomplete or repeated survey nodes')
                if way not in profiles:
                    profiles[way] = _ground_profile(refs, nodes, ground)
                profile = profiles[way]
                next_node = refs[i + direction]
                available = abs(profile.stations[i + direction] - profile.stations[i])
                if next_node in bounding_nodes:
                    available /= 2.
                half, curb, walk = ORDINARY_ROAD_DIMENSIONS
                road_arms.append(RoadArm(way, profile.stations[i], direction, available - .02,
                                        half, 'road.asphalt', profile, curb, walk))
            patch = build_junction(node, nodes[node][:2], road_arms, crossfall=ground)
        except JunctionUnavailable as error:
            retained[node] = str(error)
            continue
        patches.append(patch)
        mouths = {(m.way, m.direction): m for m in patch.mouths}
        for way, i, direction in arms:
            if direction == 1 or (way, 1) not in mouths:
                join = profiles[way].stations[i]
                before, after = mouths.get((way, -1)), mouths.get((way, 1))
                cuts[way].append((before.station if before else join, after.station if after else join, before, after))
    return JunctionPlan(tuple(patches), {way: (profiles[way], _sections(profiles[way], parts))
                                        for way, parts in cuts.items()}, retained)
