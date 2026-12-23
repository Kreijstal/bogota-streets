"""Plan general traffic lanes from the surveyed carriageway and OSM tags.

OSM tag semantics:
https://wiki.openstreetmap.org/wiki/Key:oneway
https://wiki.openstreetmap.org/wiki/Key:lanes
https://wiki.openstreetmap.org/wiki/Key:access

Offsets are signed to the right of the OSM way's digitized direction.
Profiles and positioned paths use absolute game Y. Position the whole lane
before tile clipping so both tiles inherit the same seam position and width.
"""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
import math
import re


TRAFFIC_ROADS = frozenset({
    'motorway', 'trunk', 'primary', 'secondary', 'tertiary',
    'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link',
    'residential', 'unclassified', 'living_street', 'service',
})
GENERAL_ACCESS = ('motorcar', 'motor_vehicle', 'vehicle', 'access')
ALLOWED_ACCESS = frozenset({'yes', 'permissive', 'designated', 'official'})
UNPAVED_SURFACES = frozenset({
    'unpaved', 'gravel', 'fine_gravel', 'compacted', 'dirt', 'earth', 'ground',
    'grass', 'grass_paver', 'mud', 'sand', 'woodchips',
})
DEFAULT_LANE_WIDTH = 3.4
ONEWAY = {'yes': (1,), 'true': (1,), '1': (1,), '-1': (-1,),
          'no': (1, -1), 'false': (1, -1), '0': (1, -1)}


@dataclass(frozen=True)
class LaneSlot:
    direction: int
    ordinal: int
    offset: float
    width: float


@dataclass(frozen=True)
class CarriagewayLayout:
    width: float
    lanes: tuple[LaneSlot, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PositionedLane:
    way: str
    slot: LaneSlot
    points: tuple[tuple[float, float, float], ...]

    @property
    def feature(self):
        extra = f'-lane{self.slot.ordinal}' if self.slot.ordinal > 1 else ''
        reverse = '-rev' if self.slot.direction < 0 else ''
        return f'way-{self.way}{extra}{reverse}'

    def height_at(self, x, z):
        """Recover the lane surface at a seam from its positioned 3D segments."""
        best = (math.inf, self.points[0][1])
        for a, b in zip(self.points, self.points[1:]):
            dx, dz = b[0] - a[0], b[2] - a[2]
            length_squared = dx * dx + dz * dz
            if not length_squared:
                continue
            fraction = ((x - a[0]) * dx + (z - a[2]) * dz) / length_squared
            fraction = min(1., max(0., fraction))
            distance = (x - a[0] - fraction * dx)**2 + (z - a[2] - fraction * dz)**2
            if distance < best[0]:
                best = (distance, a[1] + fraction * (b[1] - a[1]))
        return best[1]


def oneway_directions(tags: Mapping[str, str]) -> tuple[int, ...]:
    """Resolve static motorcar direction before applying access restrictions."""
    for key in ('oneway:motorcar', 'oneway:motor_vehicle', 'oneway:vehicle', 'oneway'):
        if tags.get(f'{key}:conditional'):
            return ()
        value = tags.get(key)
        if value is not None:
            return ONEWAY.get(value, ())
    # The local OSM ways use explicit oneway on links. Missing link tags do
    # not inherit the direction of their adjacent motorway or trunk.
    if tags.get('highway') == 'motorway' or tags.get('junction') == 'roundabout':
        return (1,)
    if tags.get('junction') == 'circular':
        return ()
    return (1, -1)


def _direction_name(direction):
    return 'forward' if direction == 1 else 'backward'


def _allows_motorcars(tags, direction, ordinal, count, oneway):
    name = _direction_name(direction)
    for key in GENERAL_ACCESS:
        lane_key = f'{key}:lanes:{name}'
        if oneway and lane_key not in tags:
            lane_key = f'{key}:lanes'
        if any(tags.get(f'{item}:conditional') for item in (lane_key, f'{key}:{name}', key)):
            return False
        if lane_key in tags:
            lane_access = tags[lane_key].split('|')
            if len(lane_access) != count:
                return False
            value = lane_access[ordinal - 1].strip()
            if value:
                return value in ALLOWED_ACCESS
        value = tags.get(f'{key}:{name}', tags.get(key))
        if value is not None:
            return value in ALLOWED_ACCESS
    return True


def _count(tags, key):
    value = tags.get(key)
    if value is None:
        return None
    if not re.fullmatch(r'[0-9]+', value):
        raise ValueError(f'Unsupported OSM lane count {key}={value}')
    return int(value)


def _lane_counts(tags, directions):
    total = _count(tags, 'lanes')
    counts = {d: _count(tags, f'lanes:{_direction_name(d)}') for d in (1, -1)}
    middle = _count(tags, 'lanes:both_ways') or 0
    notes = []
    if len(directions) == 1:
        forward = directions[0]
        if middle or counts[-forward]:
            raise ValueError('Directional lane counts contradict oneway')
        designated = counts[forward]
        if total is not None and designated is not None and total != designated:
            raise ValueError('Directional lane count does not equal carriageway total')
        counts[forward] = designated if designated is not None else (total if total is not None else 1)
        counts[-forward] = 0
        return counts, middle, notes
    if (total is not None and total > 0 and not any(count is not None for count in counts.values())
            and (total == middle or (total == 1 and middle == 0))):
        return {1: 0, -1: 0}, total, ['Shared carriageway needs alternating access']

    available = total - middle if total is not None else None
    if available is None:
        counts = {d: 1 if count is None else count for d, count in counts.items()}
    elif all(count is None for count in counts.values()):
        counts = {1: available // 2, -1: available // 2}
        if available % 2:
            middle += 1
            notes.append('Odd lane count has no surveyed direction for the remaining lane')
    elif (missing := next((d for d, count in counts.items() if count is None), None)) is not None:
        counts[missing] = available - counts[-missing]
    elif sum(counts.values()) != available:
        raise ValueError('Directional lane counts do not add up to carriageway total')
    if min(counts.values()) < 0 or available is not None and available < 0:
        raise ValueError('Directional lane counts exceed carriageway total')
    if middle and not notes:
        notes.append('Mapped shared lane reserved for turns or alternating access')
    return counts, middle, notes


def _road_width(tags, paved_width, count):
    if paved_width is not None:
        if not math.isfinite(paved_width) or paved_width <= 0:
            raise ValueError('Paved carriageway width must be finite and positive')
        return paved_width
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*m?\s*', tags.get('width', ''))
    width = float(match[1]) if match else 0.
    return width if math.isfinite(width) and width > 0 else count * DEFAULT_LANE_WIDTH


def carriageway_layout(tags: Mapping[str, str], *, paved_width=None) -> CarriagewayLayout:
    """Allocate lane slots on a single paved carriageway before geometry export.

    Supply the measured travel surface width, excluding any sidewalk, shoulder
    and raised median. Keep car-restricted slots in the width calculation so
    a legal lane never moves onto a bus lane or gains its space.
    """
    if (tags.get('highway') not in TRAFFIC_ROADS or tags.get('area') == 'yes'
            or tags.get('surface') in UNPAVED_SURFACES):
        return CarriagewayLayout(0., ())
    directions = oneway_directions(tags)
    if not directions:
        return CarriagewayLayout(0., (), ('Unresolved or scheduled direction',))
    try:
        counts, middle, notes = _lane_counts(tags, directions)
    except ValueError as error:
        return CarriagewayLayout(0., (), (str(error),))
    count = sum(counts.values()) + middle
    if not count:
        return CarriagewayLayout(0., (), ('No mapped travel lanes',))
    width = _road_width(tags, paved_width, count)
    lane_width = width / count
    centre = -width / 2 + counts[-1] * lane_width
    lanes = []
    for direction in directions:
        boundary = centre + middle * lane_width if direction == 1 else centre
        for ordinal in range(1, counts[direction] + 1):
            if _allows_motorcars(tags, direction, ordinal, counts[direction], len(directions) == 1):
                offset = boundary + direction * lane_width * (ordinal - .5)
                lanes.append(LaneSlot(direction, ordinal, offset, lane_width))
    return CarriagewayLayout(width, tuple(lanes), tuple(notes))


def _at_station(profile, station):
    i = min(len(profile.stations) - 2, bisect_right(profile.stations, station) - 1)
    a, b = profile.stations[i:i + 2]
    p, q = profile.points[i:i + 2]
    fraction = (station - a) / (b - a)
    return (p[0] + fraction * (q[0] - p[0]), profile.height_at(station),
            p[2] + fraction * (q[2] - p[2]))


def _mouth_position(way, mouth, direction, offset, width):
    if mouth.way != way or mouth.direction != direction:
        raise ValueError('Lane trim mouth does not match the way and approach')
    a, b = mouth.negative_edge, mouth.positive_edge
    span = math.hypot(b[0] - a[0], b[2] - a[2])
    if abs(span - width) > .01:
        raise ValueError('Lane width does not fit the surveyed junction mouth')
    fraction = .5 + direction * offset / width
    return tuple(p + fraction * (q - p) for p, q in zip(a, b))


def position_lanes(way, layout, profile, offset_polyline, *, start_mouth=None, end_mouth=None):
    """Fit legal lane paths to a solved profile and optional junction cuts.

    Pass the pavement builder's offset routine to share its corner treatment.
    Mouth directions point away from the node, so a start mouth is forward
    along the OSM way and an end mouth is backward. Junction connectors must
    use the returned exact endpoints. The runtime must skip its automatic
    carriageway-centre offset for these already positioned paths.
    """
    if not layout.lanes:
        return ()
    start = start_mouth.station if start_mouth is not None else profile.stations[0]
    end = end_mouth.station if end_mouth is not None else profile.stations[-1]
    if not profile.stations[0] <= start < end <= profile.stations[-1]:
        raise ValueError('Lane trims are outside the profile or overlap')
    stations = [start, *(s for s in profile.stations if start < s < end), end]
    spine = [_at_station(profile, station) for station in stations]
    ground_path = [(x, z) for x, _, z in spine]
    result = []
    for slot in layout.lanes:
        path = offset_polyline(ground_path, slot.offset)
        points = [(x, centre[1], z) for (x, z), centre in zip(path, spine)]
        if start_mouth is not None:
            points[0] = _mouth_position(way, start_mouth, 1, slot.offset, layout.width)
        if end_mouth is not None:
            points[-1] = _mouth_position(way, end_mouth, -1, slot.offset, layout.width)
        if slot.direction < 0:
            points.reverse()
        result.append(PositionedLane(way, slot, tuple(points)))
    return tuple(result)
