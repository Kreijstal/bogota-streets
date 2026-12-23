"""Trim sidewalk and low curb faces where same-grade carriageways cross them."""
import math
from collections import defaultdict

import numpy as np

from clean_mesh import packed_array
from intersection_zones import LANES, ZONE_RADIUS
from busway_joins import CROSS_SECTIONS
from roadside_fixtures import read_glb
from collision_footprints import PlanarGeometry


CARRIAGEWAYS = frozenset(('road.asphalt', 'road.trunk', 'road.busway'))
OVERLAYS = frozenset(('ground.sidewalk', 'road.curb', 'ground.brickPavers'))
SEPARATOR = 'road.separator'
LANDSCAPING = frozenset(('ground.grass', 'ground.dirt'))
SIDEWALK = 'ground.sidewalk'
LANE_HALF_WIDTH = 1.38
BIN = 12.0
EPS = .00001


def bins(lo, hi):
    for x in range(math.floor(lo[0] / BIN), math.floor(hi[0] / BIN) + 1):
        for z in range(math.floor(lo[1] / BIN), math.floor(hi[1] / BIN) + 1):
            yield x, z


def area(polygon):
    if len(polygon) < 3:
        return 0.
    points = np.asarray(polygon)[:, :3]
    return np.linalg.norm(np.cross(points[1:-1] - points[0], points[2:] - points[0]), axis=1).sum()


def intersection(polygon, planes):
    """Intersect a face with a triangular prism whose Y limits follow the road."""
    distances = np.asarray(polygon)[:, :3] @ planes[:, :3].T + planes[:, 3]
    if np.any(distances.max(axis=0) <= EPS):
        return []
    inside = polygon
    for plane in planes:
        cut = []
        previous = inside[-1]
        d0 = np.dot(previous[:3], plane[:3]) + plane[3]
        for point in inside:
            d1 = np.dot(point[:3], plane[:3]) + plane[3]
            if (d0 >= 0) != (d1 >= 0):
                cut.append(previous + d0 / (d0 - d1) * (point - previous))
            if d1 >= 0:
                cut.append(point)
            previous, d0 = point, d1
        if len(cut) < 3:
            return []
        inside = cut
    return inside


def remove_covered(geos, face, cutters, *, min_cut=.02, min_remaining=.002):
    # Project onto the affected face, so the union also works for vertical
    # risers. Remove the union at once to avoid fragments along asphalt diagonals.
    p, q, r = face[:, :3]
    e1, e2 = q-p, r-p
    length = np.linalg.norm(e1)
    n = np.cross(e1, e2)
    if length <= EPS or np.linalg.norm(n) <= EPS:
        return None
    u = e1 / length
    v = np.cross(n / np.linalg.norm(n), u)
    w, h = np.dot(e2, u), np.dot(e2, v)
    if h <= EPS:
        return None
    axes = np.column_stack((u, v))
    def ring(poly):
        coords = [tuple(x) for x in (np.asarray(poly)[:, :3]-p) @ axes]
        return '(' + ','.join(f'{x:.7f} {y:.7f}' for x, y in coords + coords[:1]) + ')'
    if any(area(poly) > length * h - .00005 for poly in cutters):
        return []
    geometry = None
    inputs = []
    lib = geos.lib
    try:
        # Keep GEOS objects individually valid before they are united.
        inputs = [geos.read('POLYGON(' + ring(poly) + ')') for poly in cutters]
        for piece in inputs:
            united = lib.GEOSUnion(geometry, piece) if geometry else lib.GEOSMakeValid(piece)
            if not united:
                continue
            if geometry:
                lib.GEOSGeom_destroy(geometry)
            geometry = united
        if not geometry:
            return None
        original = geos.polygon([(0., 0.), (length, 0.), (w, h)])
        result = lib.GEOSDifference(original, geometry)
        if not result:
            lib.GEOSGeom_destroy(original)
            return None
        try:
            if length * h / 2 - geos.area(result) < min_cut:
                return None
            if geos.area(result) <= min_remaining:
                return []
            pieces = []
            for coords in geos.convex_parts(result):
                if len(coords)<3:
                    continue
                quad = []
                for x,y in coords:
                    b = y/h
                    a = (x-b*w)/length
                    quad.append(face[0] + (face[1]-face[0])*a + (face[2]-face[0])*b)
                pieces.extend([quad[0],quad[j],quad[j+1]] for j in range(1,len(quad)-1))
            return pieces
        finally:
            lib.GEOSGeom_destroy(result)
            lib.GEOSGeom_destroy(original)
    finally:
        if geometry:
            lib.GEOSGeom_destroy(geometry)
        for obj in inputs:
            lib.GEOSGeom_destroy(obj)


def road_masks(roads, min_height, max_height):
    """Use actual paved triangles and their elevations, including slopes."""
    grid = defaultdict(set)
    cells = []
    for tri in roads:
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if n[1] <= .70 * np.linalg.norm(n):
            continue
        yz = tri[:, [0, 2]]
        lo, hi = yz.min(axis=0), yz.max(axis=0)
        if (hi - lo).min() < .003:
            continue
        planes = []
        # Upward-facing triangles have clockwise winding in the XZ plane.
        for a, b in zip(yz, np.roll(yz, -1, axis=0)):
            dx, dz = b - a
            length = math.hypot(dx, dz)
            normal = np.array([dz, 0, -dx]) / length
            planes.append([*normal, -(normal[0] * a[0] + normal[2] * a[1])])
        height = n / n[1]
        datum = -np.dot(tri[0], height)
        planes.extend([[*height, datum - min_height], [*-height, -datum + max_height]])
        k = len(cells)
        cells.append((lo, hi, tri[:, 1].min(), tri[:, 1].max(), np.asarray(planes)))
        for key in bins(lo, hi):
            grid[key].add(k)
    return cells, grid


def mesh_arrays(doc, data, part, scale, origin):
    attr = part['attributes']
    # KHR_mesh_quantization stores normal triples as signed bytes in a four-byte stride.
    normal_access = doc['accessors'][attr['NORMAL']]
    view = doc['bufferViews'][normal_access['bufferView']]
    start = view.get('byteOffset', 0) + normal_access.get('byteOffset', 0)
    if normal_access['componentType'] == 5120:
        n = np.ndarray((normal_access['count'], 3), 'i1', data, start, (view.get('byteStride', 3), 1)) / 127
    else:
        n = packed_array(doc, data, attr['NORMAL'])
    if 'TEXCOORD_0' in attr:
        uv_access = doc['accessors'][attr['TEXCOORD_0']]
        view = doc['bufferViews'][uv_access['bufferView']]
        start = view.get('byteOffset', 0) + uv_access.get('byteOffset', 0)
        uv = np.ndarray((uv_access['count'], 2), '<f4', data, start, (view.get('byteStride', 8), 4))
    else:
        # Untextured legacy paint has positions and normals only.
        uv = np.zeros((len(n), 2))
    positions = packed_array(doc, data, attr['POSITION']) * scale + origin
    indices = packed_array(doc, data, part['indices']).reshape(-1, 3)
    return np.column_stack((positions, n, uv)), indices


def zone_grid(centers):
    grid = defaultdict(list)
    for x, y, z in centers:
        for key in bins((x - ZONE_RADIUS, z - ZONE_RADIUS), (x + ZONE_RADIUS, z + ZONE_RADIUS)):
            grid[key].append((x, y, z))
    return {key: np.asarray(points) for key, points in grid.items()}


def near_junction(point, low, high, zones):
    for key in bins(low, high):
        if key not in zones:
            continue
        diffs = zones[key] - point
        if np.any((np.square(diffs[:, 0]) + np.square(diffs[:, 2]) < ZONE_RADIUS ** 2)
                  & (abs(diffs[:, 1]) < 2.6)):
            return True
    return False


def lane_masks(lanes, eligible_cells, half_width=LANE_HALF_WIDTH, height=.48, depth=.12):
    """Clear the surveyed lane interior where a low divider crosses it."""
    masks = []
    grid = defaultdict(set)
    for lane in lanes:
        if lane['kind'] not in LANES:
            continue
        for a, b in zip(lane['localCenterline'], lane['localCenterline'][1:]):
            a, b = np.asarray(a), np.asarray(b)
            along = (b - a) * (1., 0., 1.)
            length = np.linalg.norm(along)
            if length < .25:
                continue
            along /= length
            across = np.asarray((-along[2], 0, along[0]))
            pad = half_width * np.abs(across[[0, 2]]) + .18
            lo, hi = np.minimum(a, b)[[0, 2]] - pad, np.maximum(a, b)[[0, 2]] + pad
            keys = [key for key in bins(lo, hi) if key in eligible_cells]
            if not keys:
                continue
            floor = np.array([0., 1., 0.]) - (b[1] - a[1]) / length * along
            bottom = -np.dot(floor, a)
            center = np.dot(across, a)
            planes = np.asarray([
                [*along, .18 - np.dot(along, a)], [*-along, .18 + np.dot(along, b)],
                [*across, half_width - center], [*-across, half_width + center],
                [*floor, bottom + depth], [*-floor, height - bottom],
            ])
            index = len(masks)
            masks.append(planes)
            for key in keys:
                grid[key].add(index)
    return masks, grid


def compact_views(doc, binary):
    """Drop displaced overlay buffers from the standalone corridor mesh."""
    parts = [part for mesh in doc['meshes'] for part in mesh['primitives']]
    ids = sorted({index for part in parts for index in (*part['attributes'].values(), part['indices'])})
    mapping = {old: new for new, old in enumerate(ids)}
    for part in parts:
        part['indices'] = mapping[part['indices']]
        part['attributes'] = {name: mapping[index] for name, index in part['attributes'].items()}
    doc['accessors'] = [doc['accessors'][i] for i in ids]
    old = doc['bufferViews']
    doc['bufferViews'] = []
    packed = bytearray()
    for acc in doc['accessors']:
        view = old[acc['bufferView']].copy()
        start = view.get('byteOffset', 0)
        packed.extend(b'\0' * (-len(packed) % 4))
        view['byteOffset'] = len(packed)
        packed.extend(memoryview(binary)[start:start + view['byteLength']])
        acc['bufferView'] = len(doc['bufferViews'])
        doc['bufferViews'].append(view)
    return packed


def trim_crossings(path, centers, lanes, size, add_accessor, write_glb):
    if not centers:
        return 0, 0, 0
    return trim_overlays(path, lanes, size, add_accessor, write_glb, centers=centers)


def trim_landscaping(path, lanes, size, add_accessor, write_glb):
    """Expose the roadway where surveyed landscaping overlaps it along the route."""
    return trim_overlays(path, lanes, size, add_accessor, write_glb)


def trim_bus_lane_intrusions(path, lanes, size, add_accessor, write_glb):
    """Clear overlaps inside surveyed bus lanes on existing paved surfaces."""
    lanes = [lane for lane in lanes if lane['kind'] == 'bus-lane']
    if not lanes:
        return 0, 0, 0
    paving = trim_overlays(path, lanes, size, add_accessor, write_glb, busway='paving')
    dividers = trim_overlays(path, lanes, size, add_accessor, write_glb, busway='dividers')
    return tuple(a + b for a, b in zip(paving, dividers))


def trim_driven_route(path, lanes, size, add_accessor, write_glb):
    if not lanes:
        return 0, 0, 0
    paving = trim_overlays(path, lanes, size, add_accessor, write_glb, busway='route paving')
    dividers = trim_overlays(path, lanes, size, add_accessor, write_glb, busway='route dividers')
    return tuple(a + b for a, b in zip(paving, dividers))


def trim_route_clearance(path, lanes, size, add_accessor, write_glb):
    if not lanes:
        return 0, 0, 0
    return trim_overlays(path, lanes, size, add_accessor, write_glb, busway='route clearance')


# These broad lane transitions have overlapping remnants of their former
# curb or sidewalk. Match the driveable surface where it already exists.
SHARED_LANE_TRANSITIONS = (
    (-3724., 4478., 28.), (124., -1620., 52.), (1320., -4087., 35.),
    (2266., -4682., 52.), (3139., -9550., 26.),
)


def trim_shared_lane_edges(path, lanes, size, add_accessor, write_glb):
    x, z = (int(value) * size for value in path.name.split('.')[0].split('_'))
    junctions = np.asarray([(cx - x, cz - z, radius) for cx, cz, radius in SHARED_LANE_TRANSITIONS
                            if x - radius < cx < x + size + radius and z - radius < cz < z + size + radius])
    if not lanes or not len(junctions):
        return 0, 0, 0
    selected = []
    for lane in lanes:
        start, end = np.asarray(lane['localCenterline'])[[0, -1]]
        midpoint = (start + end)[[0, 2]] / 2
        if np.any(np.linalg.norm(junctions[:, :2] - midpoint, axis=1) < junctions[:, 2]):
            selected.append(lane)
    if not selected:
        return 0, 0, 0
    return trim_overlays(path, selected, size, add_accessor, write_glb, busway='shared lane edges')


def trim_ramp_merge(path, size, add_accessor, write_glb):
    """Remove two internal parapets where the Santander ramps meet."""
    if path.name.split('.')[0] != '-9_7':
        return 0, 0, 0
    doc, data = read_glb(path)
    if doc.get('extras', {}).get('trimmedRampMerge'):
        return 0, 0, 0
    node = doc['nodes'][0]
    origin, scale = np.asarray(node['translation']), np.asarray(node['scale'])
    mesh = doc['meshes'][node['mesh']]
    payload = bytearray(data)
    # Survey the two rails that are enclosed by pavement on both sides.
    # The outer guardrails follow separate alignments and continue up the ramps.
    runs = ((-5442., -5398., -5423.69, 4788.14, -.112),
            (-5442., -5398., -5428.63, 4790.41, -.129))
    count = 0
    for part in mesh['primitives']:
        material = doc['materials'][part['material']]['name']
        if material not in {'road.curb', SEPARATOR}:
            continue
        vertices, ids = mesh_arrays(doc, data, part, scale, origin)
        position = vertices[ids, :3] + [-9 * size, 0., 7 * size]
        x, y, z = position.transpose(2, 0, 1)
        remove = np.zeros(len(ids), dtype=bool)
        for start, end, anchor, datum, slope in runs:
            axis = datum + slope * (x - anchor)
            remove |= ((abs(z - axis) < .24) & (x >= start) & (x <= end) & (y > 3.)).all(axis=1)
        if not remove.any():
            continue
        count += int(remove.sum())
        indices = np.ascontiguousarray(ids[~remove].ravel())
        part['indices'] = add_accessor(doc, payload, indices, 5123 if indices.itemsize == 2 else 5125,
                                       len(indices), 'SCALAR', 34963)
    if count:
        doc.setdefault('extras', {})['trimmedRampMerge'] = count
        write_glb(path, doc, compact_views(doc, payload))
    return count, -count, 0


def clear_paved_travel_lanes(path, lanes, size, add_accessor, write_glb):
    """Clear low overlays only where a paved surface supports the lane."""
    if not lanes:
        return 0, 0, 0
    return trim_overlays(path, lanes, size, add_accessor, write_glb, busway='paved travel lanes')



def trim_calle92_junctions(path, lanes, size, add_accessor, write_glb):
    """Clear the merges of the mapped Calle 92 underpass and local links."""
    ways = ('29859140', '369685474', '29859289', '909854980', '352415129',
            '89527299', '909981976', '553919115', '910446629', '89527288')
    prefixes = tuple(f'lane-3_-8-way-{way}-' for way in ways)
    selected = [lane for lane in lanes if lane['id'].startswith(prefixes)]
    if not selected:
        return 0, 0, 0
    return trim_overlays(path, selected, size, add_accessor, write_glb, busway='Calle 92 underpass')

def clear_carriageway_overlays(path, size, add_accessor, write_glb):
    """Keep curbs and pedestrian paving outside the paved carriageway footprint."""
    return trim_overlays(path, (), size, add_accessor, write_glb,
                         busway='carriageway footprint', fragment_area=.004)


def driven_lane_paths(lanes, *, measured=False):
    """Return the lane axes used by traffic on shared two-way carriageways."""
    ways = {lane['id'].rsplit('-', 1)[0] for lane in lanes if lane['kind'] == 'traffic-lane'}
    driven = []
    for lane in lanes:
        if lane['kind'] not in LANES or len(lane['localCenterline']) < 2:
            continue
        way = lane['id'].rsplit('-', 1)[0]
        reverse = way[:-4] if way.endswith('-rev') else way + '-rev'
        if measured and len(lane.get('trafficCenterline', ())) >= 2:
            # The runtime uses this trace directly, including any lane offset.
            lane = {**lane, 'localCenterline': lane['trafficCenterline']}
        elif lane['kind'] == 'traffic-lane' and reverse in ways:
            # Match the right-side offset in traffic-streaming.js.
            points = np.asarray(lane['localCenterline'], dtype=float).copy()
            tangents = points[np.minimum(np.arange(len(points)) + 1, len(points) - 1)]
            tangents -= points[np.maximum(np.arange(len(points)) - 1, 0)]
            side = (tangents[:, [2, 0]] * [-1., 1.]
                    / np.maximum(np.linalg.norm(tangents[:, [0, 2]], axis=1)[:, None], 1e-8))
            points[:, [0, 2]] += side * 1.55
            lane = {**lane, 'localCenterline': points.tolist()}
        driven.append(lane)
    return driven


def clear_travel_dividers(path, lanes, size, add_accessor, write_glb):
    """Clear generated low dividers within the actual ground-level traffic paths."""
    return trim_overlays(path, driven_lane_paths(lanes), size, add_accessor, write_glb,
                         busway='traffic dividers', half_width=1.35, fragment_area=.006)


def clear_embedded_dividers(path, size, add_accessor, write_glb):
    """Open the paved space between adjacent lanes and across junctions."""
    return trim_overlays(path, (), size, add_accessor, write_glb,
                         busway='embedded dividers', fragment_area=.0025)


def curb_relief(face):
    """Measure the vertical wall edge without counting the grade along the curb."""
    points = face[:, :3]
    edges = np.roll(points, -1, axis=0) - points
    vertical = np.linalg.norm(edges[:, [0, 2]], axis=1) < .011
    if vertical.any():
        return float(np.abs(edges[vertical, 1]).max())
    return float(np.ptp(points[:, 1]))


def collapsed_ground_face(face):
    """Detect quantized surface slivers while retaining real vertical walls."""
    points = face[:, :3]
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    longest = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).max()
    return abs(normal[1]) <= 1e-9 and np.linalg.norm(normal) <= .011 * longest


def trim_overlays(path, lanes, size, add_accessor, write_glb, *,
                  centers=None, busway=None, half_width=None, fragment_area=.016,
                  follow_curb_relief=False, drop_collapsed_ground=False, only_materials=None):
    junctions = centers is not None
    flag = 'trimmedCrossings' if junctions else 'trimmedRoadsideOverlays'
    allowed = OVERLAYS | {SEPARATOR} if junctions else LANDSCAPING | {SIDEWALK}
    # Include coplanar vegetation to eliminate flicker where both faces cover the road.
    min_height = .007 if junctions else -.015
    max_height = .33
    routed = bool(busway and busway.startswith('route '))
    paving = busway in ('paving', 'route paving')
    dividers = busway in ('dividers', 'route dividers')
    clearance = busway == 'route clearance'
    shared_edges = busway == 'shared lane edges'
    travel = busway == 'paved travel lanes'
    local_junction = busway == 'Calle 92 underpass'
    marked_road = busway == 'surveyed markings'
    lane_repair = busway == 'surveyed lane repair'
    full_width = busway == 'carriageway footprint'
    lane_dividers = busway == 'traffic dividers'
    embedded_dividers = busway == 'embedded dividers'
    if paving:
        allowed = {'road.asphalt', 'road.trunk', 'ground.brickPavers', SIDEWALK, 'road.curb'}
        min_height = -.04
        flag = 'trimmedDrivePaving' if routed else 'trimmedBusLanePavingAtRoadGrade'
        if routed:
            allowed |= LANDSCAPING
    elif dividers:
        allowed = {SEPARATOR}
        max_height = 1.12
        min_height = -.02
        flag = 'trimmedDriveDividers' if routed else 'trimmedBusLaneDividers'
    elif clearance:
        allowed = {SIDEWALK, SEPARATOR, 'road.curb','ground.brickPavers','ground.grass','ground.dirt'}
        max_height = 1.12
        min_height = -.015
        flag = 'trimmedSharedRoadClearance'
    elif shared_edges:
        allowed = OVERLAYS | {SEPARATOR}
        min_height, max_height = -.015, .70
        flag = 'trimmedSharedLaneEdges'
    elif travel:
        allowed = OVERLAYS | LANDSCAPING | {SEPARATOR}
        min_height, max_height = -.012, .63
        flag = 'clearedPavedTravelLanes'
    elif local_junction:
        allowed = OVERLAYS
        min_height, max_height = -.06, .48
        flag = 'trimmedCalle92JunctionOverlays'
    elif marked_road:
        allowed = OVERLAYS
        min_height, max_height = -.06, .38
        flag = 'clearedSurveyedMarkings'
    elif lane_repair:
        allowed = OVERLAYS | LANDSCAPING | {SEPARATOR}
        min_height, max_height = -.045, .68
        flag = 'clearedSurveyedLaneOverlays'
    elif full_width:
        allowed = OVERLAYS | {'ground.pavement'}
        min_height, max_height = -.025, .40
        flag = 'clearedCarriagewayOverlays'
    elif lane_dividers:
        allowed = {SEPARATOR}
        min_height, max_height = -.05, .94
        flag = 'clearedTravelDividers'
    elif embedded_dividers:
        allowed = {SEPARATOR, 'road.curb'}
        min_height, max_height = -.06, 1.10
        flag = 'clearedEmbeddedDividers'
    if only_materials is not None:
        allowed = allowed.intersection(only_materials)
    doc, data = read_glb(path)
    if only_materials is None and doc.get('extras', {}).get(flag):
        return 0, 0, 0
    node = doc['nodes'][0]
    scale = np.asarray(node['scale'])
    origin = np.asarray(node['translation'])
    mesh = doc['meshes'][node['mesh']]
    material = lambda part: doc['materials'][part['material']]['name']
    roads = []
    if embedded_dividers:
        road_types = CARRIAGEWAYS
    elif clearance or travel:
        road_types = CARRIAGEWAYS | {'bridge.deck'}
    else:
        road_types = CARRIAGEWAYS if shared_edges or local_junction or marked_road or lane_repair or full_width or lane_dividers or not busway else {'road.busway'}
    for part in mesh['primitives']:
        if material(part) in road_types:
            vertices, indices = mesh_arrays(doc, data, part, scale, origin)
            roads.append(vertices[indices, :3])
    if not roads:
        return 0, 0, 0
    cutters, grid = road_masks(np.concatenate(roads), min_height, max_height)
    zones = zone_grid(centers) if junctions else None
    default_width = 3.25 if shared_edges or local_junction else 1.48 if travel else 1.76 if routed else 1.60 if busway else 1.65
    clearances, lane_grid = (lane_masks(lanes, zones) if junctions
                             else lane_masks(lanes, grid, half_width=default_width if half_width is None else half_width,
                                             height=.97 if lane_dividers else .80 if shared_edges else .70 if travel or lane_repair else 1.25 if dividers or clearance else .48,
                                             depth=.46 if paving or clearance or shared_edges or travel or local_junction or lane_repair or lane_dividers else .18 if routed else .12))
    tile = path.name.split('.')[0]
    sections = CROSS_SECTIONS.get(tile)
    if sections:
        tile_z = int(tile.split('_')[1]) * size
        join_start = min(section[0] for section in sections) - tile_z
        join_end = max(section[0] for section in sections) - tile_z
    draws = len(mesh['primitives'])
    changed = delta = 0
    binary = bytearray(data)
    geos = PlanarGeometry()
    for part in mesh['primitives'][:]:
        name = material(part)
        if name not in allowed:
            continue
        constrain_to_lane = not (full_width or embedded_dividers) and (
            bool(busway) or name == (SEPARATOR if junctions else SIDEWALK))
        vertices, indices = mesh_arrays(doc, data, part, scale, origin)
        faces = vertices[indices]
        xz = faces[:, :, [0, 2]]
        low, high = xz.min(axis=1), xz.max(axis=1)
        bottom, top = faces[:, :, 1].min(axis=1), faces[:, :, 1].max(axis=1)
        centroids = faces[:, :, :3].mean(axis=1)
        use = np.ones(len(faces), dtype=bool)
        extra = []
        for i, face in enumerate(faces):
            if (lane_dividers or embedded_dividers) and top[i] - bottom[i] > 1.25:
                continue
            if (not busway or full_width) and name in ('road.curb', SEPARATOR):
                height = curb_relief(face) if full_width and follow_curb_relief and name == 'road.curb' else top[i] - bottom[i]
                if height > .43:
                    continue
            lo, hi = low[i], high[i]
            if junctions and not near_junction(centroids[i], lo, hi, zones):
                continue
            keys = list(bins(lo, hi))
            clearance_ids = ()
            if constrain_to_lane:
                if name == SEPARATOR and sections and lo[1] <= join_end and hi[1] >= join_start:
                    continue
                clearance_ids = set().union(*(lane_grid[k] for k in keys if k in lane_grid))
                if not clearance_ids:
                    continue
                if (drop_collapsed_ground and name in (LANDSCAPING | {SIDEWALK, 'ground.brickPavers'})
                        and collapsed_ground_face(face)
                        and any(len(intersection(face, clearances[j])) >= 3 for j in sorted(clearance_ids))):
                    use[i] = False
                    continue
            ids = set().union(*(grid[k] for k in keys if k in grid))
            if not ids:
                continue
            covered = []
            for j in sorted(ids):
                a, b, floor, ceiling, planes = cutters[j]
                if (b < lo - EPS).any() or (a > hi + EPS).any() or bottom[i] > ceiling + max_height or top[i] < floor + min_height:
                    continue
                hit = intersection(face, planes)
                if len(hit) < 3 or area(hit) <= fragment_area:
                    continue
                if constrain_to_lane:
                    for lane in sorted(clearance_ids):
                        opening = intersection(hit, clearances[lane])
                        if len(opening) >= 3 and area(opening) > fragment_area:
                            covered.append(opening)
                else:
                    covered.append(hit)
            if covered:
                pieces = remove_covered(geos, face, covered, min_cut=fragment_area if fragment_area < .016 else .02)
                if pieces is not None:
                    use[i] = False
                    extra.extend(pieces)
        if np.all(use):
            continue
        changed += int(np.count_nonzero(~use))
        survivors = indices[use].ravel()
        if not len(extra) and not len(survivors):
            mesh['primitives'].remove(part)
            delta -= len(indices)
            continue
        if not extra:
            index_data = np.ascontiguousarray(survivors)
        else:
            local = np.concatenate((vertices[survivors], np.asarray(extra).reshape(-1, 8)))
            positions = np.rint((local[:, :3] - origin) / scale)
            normals = local[:, 3:6]
            normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-8)
            normals = np.rint(np.clip(normals, -1, 1) * 127)
            fields = np.column_stack((positions, normals, local[:, 6:])).astype(np.float32)
            fields[fields == 0] = 0
            packed = fields.view(np.dtype((np.void, fields.strides[0]))).ravel()
            _, first, remap = np.unique(packed, return_index=True, return_inverse=True)
            unique = fields[first]
            quantized = np.zeros((len(unique), 4), dtype=np.uint16)
            quantized[:, :3] = unique[:, :3]
            normal_data = np.zeros((len(unique), 4), dtype=np.int8)
            normal_data[:, :3] = unique[:, 3:6]
            uv = np.ascontiguousarray(unique[:, 6:8])
            lo = quantized[:, :3].min(axis=0).tolist()
            hi = quantized[:, :3].max(axis=0).tolist()
            part['attributes'] = {
                'POSITION': add_accessor(doc, binary, quantized, 5123, len(quantized), 'VEC3',
                                         34962, [lo, hi], byte_stride=8),
                'NORMAL': add_accessor(doc, binary, normal_data, 5120, len(normal_data), 'VEC3',
                                       34962, byte_stride=4, normalized=True),
                'TEXCOORD_0': add_accessor(doc, binary, uv, 5126, len(uv), 'VEC2', 34962),
            }
            faces_out = remap.reshape(-1, 3)
            xyz = quantized[faces_out, :3].astype(np.int32)
            valid = np.any(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]) != 0, axis=1)
            index_data = faces_out[valid].ravel().astype(np.uint16 if len(unique) <= 65536 else np.uint32)
        if len(index_data):
            part['indices'] = add_accessor(doc, binary, index_data, 5125 if index_data.itemsize == 4 else 5123,
                                           len(index_data), 'SCALAR', 34963)
        else:
            mesh['primitives'].remove(part)
        delta += len(index_data) // 3 - len(indices)
    if changed:
        if only_materials is None:
            doc.setdefault('extras', {})[flag] = changed
        write_glb(path, doc, compact_views(doc, binary))
    return changed, delta, len(mesh['primitives']) - draws
