"""Build a single pavement surface at mapped, same-level carriageway joins.

Compute each join once in world coordinates before emitting the adjoining
strips. The mouths are the strip cuts. A caller that cannot use a returned
cut must retain the previous geometry for the whole join.
"""

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Callable, Protocol


Point = tuple[float, float, float]
UV = tuple[float, float]
XZ = tuple[float, float]
TOLERANCE = 1e-8
MAX_JOIN_STEP = 0.03
ROAD_HEIGHT = 0.17
BUSWAY_HEIGHT = 0.21
CURB_HEIGHT = 0.355
SIDEWALK_HEIGHT = 0.34
ORDINARY_ROAD_DIMENSIONS = (3.1, .32, 2.2)
BUSWAY_MATERIALS = {'road.busway', 'road.busway.asphalt', 'road.busway.pavers'}
GROUND_ROLES = {'road', 'busway', 'raised-approach'}


class Profile(Protocol):
    stations: tuple[float, ...]
    points: tuple[Point, ...]
    roles: tuple[str, ...]

    def height_at(self, station: float) -> float: ...


@dataclass(frozen=True)
class RoadArm:
    """One incident direction on a drivable OSM way that shares the node."""

    way: str
    station: float
    direction: int
    max_trim: float
    half_width: float
    material: str
    profile: Profile
    curb_width: float = 0.
    sidewalk_width: float = 0.


@dataclass(frozen=True)
class RoadMouth:
    """Exact border from which the strip and its road furniture can continue."""

    way: str
    direction: int
    station: float
    negative_edge: Point
    positive_edge: Point


@dataclass(frozen=True)
class SurfaceFace:
    material: str
    points: tuple[Point, Point, Point]
    uv: tuple[UV, UV, UV]


@dataclass(frozen=True)
class JunctionPatch:
    node: str
    mouths: tuple[RoadMouth, ...]
    faces: tuple[SurfaceFace, ...]


@dataclass(frozen=True)
class RoadSection:
    start: float
    stop: float
    entering: RoadMouth | None = None
    leaving: RoadMouth | None = None


class JunctionUnavailable(ValueError):
    """The surveyed approach or its elevation cannot support this patch."""


@dataclass(frozen=True)
class _Approach:
    arm: RoadArm
    axis: XZ
    crossfall: Callable[[float, float], float] | None

    @property
    def heading(self):
        return math.atan2(self.axis[1], self.axis[0])

    @property
    def normal(self):
        return -self.axis[1], self.axis[0]

    @property
    def pavement_lift(self):
        return BUSWAY_HEIGHT if self.arm.material in BUSWAY_MATERIALS else ROAD_HEIGHT

    def center_at(self, distance):
        return _point_at(self.arm.profile, self.arm.station + self.arm.direction * distance)

    def grade_at(self, center, x, z):
        cx, y, cz = center
        return y + self.crossfall(x, z) - self.crossfall(cx, cz) if self.crossfall else y

    def position(self, distance, across=0.):
        center = self.center_at(distance)
        x, _, z = center
        dx, dz = self.normal
        x, z = x + dx * across, z + dz * across
        return x, self.grade_at(center, x, z), z


def _point_at(profile, station):
    stations = profile.stations
    i = max(0, min(len(stations) - 2, bisect_right(stations, station) - 1))
    fraction = (station - stations[i]) / (stations[i + 1] - stations[i])
    a, b = profile.points[i:i + 2]
    return (a[0] + (b[0] - a[0]) * fraction, profile.height_at(station),
            a[2] + (b[2] - a[2]) * fraction)


def _xz(point):
    return point[0], point[2]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _relative(point, center):
    return point[0] - center[0], point[1] - center[1]


def _raised(point, rise):
    return point[0], point[1] + rise, point[2]


def _approach(center, arm, crossfall):
    profile = arm.profile
    values = (arm.station, arm.half_width, arm.max_trim, arm.curb_width, arm.sidewalk_width)
    if (arm.direction not in (-1, 1) or not all(map(math.isfinite, values))
            or min(arm.half_width, arm.max_trim) <= 0 or min(arm.curb_width, arm.sidewalk_width) < 0
            or not profile.stations[0] <= arm.station <= profile.stations[-1]
            or not profile.stations[0] <= arm.station + arm.direction * arm.max_trim <= profile.stations[-1]):
        raise JunctionUnavailable(f'invalid available approach on way {arm.way}')
    i = bisect_right(profile.stations, arm.station + arm.direction * min(.1, arm.max_trim)) - 1
    if profile.roles[min(i, len(profile.roles) - 1)] not in GROUND_ROLES:
        raise JunctionUnavailable(f'way {arm.way} needs a dedicated structure join')
    origin = _point_at(profile, arm.station)
    if math.dist(_xz(origin), center) > .001:
        raise JunctionUnavailable(f'way {arm.way} does not meet the shared node')
    sample = _point_at(profile, arm.station + arm.direction * min(.1, arm.max_trim))
    u = _relative(_xz(sample), _xz(origin))
    length = math.hypot(*u)
    if length <= TOLERANCE:
        raise JunctionUnavailable(f'way {arm.way} has no direction at the node')
    return _Approach(arm, (u[0] / length, u[1] / length), crossfall)


def _corner(first, second, first_width, second_width):
    a = tuple(component * first_width for component in first.normal)
    b = tuple(-component * second_width for component in second.normal)
    turn = _cross(first.axis, second.axis)
    if abs(turn) < TOLERANCE:
        if sum(x * y for x, y in zip(first.axis, second.axis)) > 0:
            raise JunctionUnavailable('two approaches have the same bearing')
        return None
    delta = _relative(b, a)
    return _cross(delta, second.axis) / turn, _cross(delta, first.axis) / turn


def _treatments(first, second):
    """Cap a corner only where both adjoining arms have the feature."""
    curb = min(first.arm.curb_width, second.arm.curb_width) > 0
    sidewalk = curb and min(first.arm.sidewalk_width, second.arm.sidewalk_width) > 0
    return curb, sidewalk


def _border_width(approach, curb, sidewalk):
    arm = approach.arm
    return arm.half_width + (arm.curb_width if curb else 0.) + (arm.sidewalk_width if sidewalk else 0.)


def _trim_at_corners(approaches):
    requested = [.75] * len(approaches)
    for i, first in enumerate(approaches):
        j = (i + 1) % len(approaches)
        second = approaches[j]
        curb, sidewalk = _treatments(first, second)
        offsets = [(False, False)]
        if curb:
            offsets.append((True, False))
        if sidewalk:
            offsets.append((True, True))
        for offset in offsets:
            depths = _corner(first, second, _border_width(first, *offset), _border_width(second, *offset))
            if depths is None:
                continue
            if min(depths) < -3. * max(_border_width(first, *offset), _border_width(second, *offset)):
                raise JunctionUnavailable('junction corner lies beyond the supported road footprint')
            for arm, depth in zip((i, j), depths):
                requested[arm] = max(requested[arm], depth + .25)
    return requested


def _check_trim(approach, trim):
    arm = approach.arm
    if trim > arm.max_trim:
        raise JunctionUnavailable(f'way {arm.way} has only {arm.max_trim:.2f} m for a {trim:.2f} m mouth cut')
    low, high = sorted((arm.station, arm.station + arm.direction * trim))
    profile = arm.profile
    center = _xz(approach.position(0.))
    for station in (*[knot for knot in profile.stations if low < knot < high],
                    arm.station + arm.direction * trim):
        offset = _relative(_xz(_point_at(profile, station)), center)
        if abs(_cross(approach.axis, offset)) > .01:
            raise JunctionUnavailable(f'way {arm.way} bends before the mouth cut')
    for a, b, role in zip(profile.stations, profile.stations[1:], profile.roles):
        if a < high and low < b and role not in GROUND_ROLES:
            raise JunctionUnavailable(f'way {arm.way} changes into a structure before the mouth cut')


def _border(center, first, second, trims, widths):
    a = first.position(trims[0], widths[0])
    b = second.position(trims[1], -widths[1])
    depths = _corner(first, second, *widths)
    if depths is None:
        return a, b
    depth, peer_depth = depths
    x = center[0] + depth * first.axis[0] + widths[0] * first.normal[0]
    z = center[1] + depth * first.axis[1] + widths[0] * first.normal[1]
    y = (first.grade_at(first.center_at(max(0., depth)), x, z)
         + second.grade_at(second.center_at(max(0., peer_depth)), x, z)) / 2.
    return a, (x, y, z), b


def _uv(approach, point):
    arm = approach.arm
    if arm.material != 'road.busway':
        return _xz(point)
    offset = _relative(_xz(point), _xz(approach.position(0.)))
    across = sum(x * y for x, y in zip(offset, approach.normal))
    along = sum(x * y for x, y in zip(offset, approach.axis))
    return (.5 + across * arm.direction / (2 * arm.half_width),
            (arm.station + along * arm.direction) / 9.)


def _road_triangle(center, a, b, approach):
    u = _relative(_xz(a), _xz(center))
    v = _relative(_xz(b), _xz(center))
    cross = _cross(u, v)
    if cross <= TOLERANCE:
        raise JunctionUnavailable('junction border does not enclose the shared node')
    points = center, b, a
    angle = math.atan2(cross, sum(x * y for x, y in zip(u, v)))
    return SurfaceFace(approach.arm.material, points, tuple(_uv(approach, p) for p in points)), angle


def _raised_border(border, first, second, height):
    start = _raised(border[0], height - first.pavement_lift)
    end = _raised(border[-1], height - second.pavement_lift)
    # Match the adjoining strips at the mouth, blending only around the corner.
    if len(border) == 2:
        return start, end
    return start, _raised(border[1], height - (first.pavement_lift + second.pavement_lift) / 2.), end


def _band(material, inner, outer, *, wall=False):
    chainage = 0.
    for a, b, c, d in zip(inner, inner[1:], outer[1:], outer):
        distance = math.dist(_xz(a), _xz(b))
        points = a, b, c, d
        if wall:
            uv = ((chainage, a[1]), (chainage + distance, b[1]),
                  (chainage + distance, c[1]), (chainage, d[1]))
        else:
            uv = tuple(_xz(p) for p in points)
        for order in ((0, 1, 2), (0, 2, 3)):
            yield SurfaceFace(material, tuple(points[i] for i in order), tuple(uv[i] for i in order))
        chainage += distance


def build_junction(node, xz, arms, *, crossfall=None):
    """Join shared OSM approaches at their solved heights and expose common strip edges.

    `max_trim` bounds the straight surveyed approach window in each arm. For
    successive junctions callers should use at most half the distance between
    their shared nodes. The same cut station applies to road, sidewalk, kerbs
    and overlays. Pass only same-level drivable approaches at this node.
    An optional `crossfall(x, z)` datum adds only the off-axis difference
    relative to each profile. Use the same crossfall on the adjoining strip.
    """
    approaches = sorted((_approach(xz, arm, crossfall) for arm in arms), key=lambda a: a.heading)
    if len(approaches) < 2 or len({(a.arm.way, a.arm.direction) for a in approaches}) != len(approaches):
        raise JunctionUnavailable('a join needs at least two distinct mapped approaches')
    heights = [approach.position(0.)[1] for approach in approaches]
    if max(heights) - min(heights) > MAX_JOIN_STEP + TOLERANCE:
        raise JunctionUnavailable(f'solved approaches differ by {max(heights) - min(heights):.3f} m at node {node}')
    center = xz[0], sum(heights) / len(heights), xz[1]
    cuts = _trim_at_corners(approaches)
    for approach, cut in zip(approaches, cuts):
        _check_trim(approach, cut)
    mouths = tuple(RoadMouth(a.arm.way, a.arm.direction, a.arm.station + a.arm.direction * d,
                             a.position(d, -a.arm.half_width), a.position(d, a.arm.half_width))
                   for a, d in zip(approaches, cuts))

    road_faces = []
    street_furniture = []
    for i, first in enumerate(approaches):
        j = (i + 1) % len(approaches)
        second = approaches[j]
        trims = cuts[i], cuts[j]
        road = _border(xz, first, second, trims, (first.arm.half_width, second.arm.half_width))
        mouth = mouths[i]
        road_faces.append(_road_triangle(center, mouth.negative_edge, mouth.positive_edge, first))
        owners = (first, second) if len(road) == 3 else (first,)
        road_faces.extend(_road_triangle(center, a, b, owner)
                          for a, b, owner in zip(road, road[1:], owners))
        curb, sidewalk = _treatments(first, second)
        if curb:
            rim = _raised_border(road, first, second, CURB_HEIGHT)
            outer = _border(xz, first, second, trims, (_border_width(first, True, False),
                                                       _border_width(second, True, False)))
            cap = _raised_border(outer, first, second, CURB_HEIGHT)
            street_furniture.extend(_band('road.curb', road, rim, wall=True))
            street_furniture.extend(_band('road.curb', rim, cap))
            walk_inner = _raised_border(outer, first, second, SIDEWALK_HEIGHT)
            street_furniture.extend(_band('road.curb', cap, walk_inner, wall=True))
            if sidewalk:
                walk = _border(xz, first, second, trims, (_border_width(first, True, True),
                                                          _border_width(second, True, True)))
                street_furniture.extend(_band('ground.sidewalk', walk_inner,
                                              _raised_border(walk, first, second, SIDEWALK_HEIGHT)))
    road, angles = zip(*road_faces)
    if not math.isclose(sum(angles), math.tau, rel_tol=0., abs_tol=TOLERANCE):
        raise JunctionUnavailable('junction border overlaps itself')
    return JunctionPatch(node, mouths, (*road, *street_furniture))


def build_ordinary_strip(profile, section, offset, resample, ground):
    """Use the matching junction mouth for the end of each asphalt or curb strip."""
    half_width, curb_width, sidewalk_width = ORDINARY_ROAD_DIMENSIONS
    low, high = section.start, section.stop
    centerline = [_point_at(profile, low),
                  *(p for s, p in zip(profile.stations, profile.points) if low < s < high),
                  _point_at(profile, high)]
    xz = resample(list(map(_xz, centerline)), 16.)
    starts = (section.entering, section.leaving)

    def boundary(sign, distance, height):
        points = offset(xz, sign * distance)
        for i, mouth in zip((0, -1), starts):
            if mouth:
                # The stop mouth faces towards decreasing way station.
                negative, positive = mouth.negative_edge, mouth.positive_edge
                edge, far = (positive, negative) if sign == (1 if i == 0 else -1) else (negative, positive)
                amount = (distance - half_width) / (2 * half_width)
                points[i] = tuple(edge[k] + (edge[k] - far[k]) * amount for k in (0, 2))
        return [(x, ground(x, z) + height, z) for x, z in points]

    sides = {sign: boundary(sign, half_width, ROAD_HEIGHT) for sign in (-1, 1)}
    for i, mouth in zip((0, -1), starts):
        if mouth:
            sides[-1][i], sides[1][i] = ((mouth.negative_edge, mouth.positive_edge) if i == 0 else
                                         (mouth.positive_edge, mouth.negative_edge))
    for a, b, c, d in zip(sides[-1], sides[1], sides[1][1:], sides[-1][1:]):
        for tri in ((a, b, c), (a, c, d)):
            yield SurfaceFace('road.asphalt', tri, tuple(map(_xz, tri)))
    for sign, road in sides.items():
        rim = [_raised(p, CURB_HEIGHT - ROAD_HEIGHT) for p in road]
        cap = boundary(sign, half_width + curb_width, CURB_HEIGHT)
        walk_inner = [_raised(p, SIDEWALK_HEIGHT - CURB_HEIGHT) for p in cap]
        walk = boundary(sign, half_width + curb_width + sidewalk_width, SIDEWALK_HEIGHT)
        if sign == 1:
            road, rim, cap, walk_inner, walk = (row[::-1] for row in (road, rim, cap, walk_inner, walk))
        yield from _band('road.curb', road, rim, wall=True)
        yield from _band('road.curb', rim, cap)
        yield from _band('road.curb', cap, walk_inner, wall=True)
        yield from _band('ground.sidewalk', walk_inner, walk)


def _clip(vertices, axis, boundary, keep_above):
    output = []
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        in_a = a[axis] >= boundary if keep_above else a[axis] <= boundary
        in_b = b[axis] >= boundary if keep_above else b[axis] <= boundary
        if in_a:
            output.append(a)
        if in_a != in_b:
            low, high = (a, b) if a[axis] < b[axis] else (b, a)
            fraction = (boundary - low[axis]) / (high[axis] - low[axis])
            point = [round(x + (y - x) * fraction, 9) for x, y in zip(low, high)]
            point[axis] = boundary
            output.append(tuple(point))
    return output


def _nondegenerate(a, b, c):
    u = tuple(y - x for x, y in zip(a[:3], b[:3]))
    v = tuple(y - x for x, y in zip(a[:3], c[:3]))
    return any(abs(u[i - 1] * v[i - 2] - u[i - 2] * v[i - 1]) > TOLERANCE for i in range(3))


def clip_faces_to_cell(faces, bounds):
    """Clip triangles against [minX, minZ, maxX, maxZ] in world coordinates."""
    min_x, min_z, max_x, max_z = bounds
    for face in faces:
        vertices = [(*point, *uv) for point, uv in zip(face.points, face.uv)]
        # A boundary wall belongs to the cell whose minimum edge contains it.
        if all(v[0] == max_x for v in vertices) or all(v[2] == max_z for v in vertices):
            continue
        for axis, boundary, keep_above in ((0, min_x, True), (0, max_x, False),
                                            (2, min_z, True), (2, max_z, False)):
            vertices = _clip(vertices, axis, boundary, keep_above)
        for b, c in zip(vertices[1:], vertices[2:]):
            a = vertices[0]
            if _nondegenerate(a, b, c):
                yield SurfaceFace(face.material, (a[:3], b[:3], c[:3]), (a[3:], b[3:], c[3:]))
