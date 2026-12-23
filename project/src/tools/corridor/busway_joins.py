"""Join the original NQS busway to the surveyed corridor at its two cut lines."""
from dataclasses import dataclass
import math


# X intersections of the paved busway at each Z cross-section. The first
# section is measured from the legacy m7 pavement and the rest from the
# adjoining surveyed road.busway meshes, in metres in the shared frame.
CROSS_SECTIONS = {
    '0_-2': (
        (-815, ((44.91, 52.32), (60.03, 67.48))),
        (-823, ((46.92, 51.32), (62.49, 66.88))),
        (-831, ((47.43, 51.84), (62.83, 67.23))),
        (-839, ((47.94, 52.36), (63.18, 67.58))),
        (-847, ((48.46, 52.87), (63.52, 67.93))),
        (-855, ((48.97, 53.38), (63.87, 68.28))),
        (-863, ((49.48, 53.89), (64.22, 68.63))),
    ),
    '-1_1': (
        (800, ((-92.48, -84.99), (-79.45, -71.94))),
        (808, ((-92.22, -87.77), (-79.30, -74.83))),
        (816, ((-93.54, -89.05), (-81.01, -76.51))),
        (824, ((-95.18, -90.69), (-82.72, -78.22))),
        (832, ((-96.83, -92.34), (-84.85, -80.28))),
        (840, ((-98.61, -94.07), (-87.11, -82.53))),
        (848, ((-100.61, -96.08), (-89.56, -84.93))),
    ),
}
CURB_WIDTH = .44
CURB_DEPTH = .24


@dataclass(frozen=True)
class Section:
    z: float
    left: float
    right: float
    road_y: tuple[float, float]


def profiles(tile, x, z, ground_elevation):
    sections = CROSS_SECTIONS.get(tile, ())
    if not sections:
        return []
    lanes = []
    for lane in range(2):
        legacy_width = sections[0][1][lane][1] - sections[0][1][lane][0]
        draft = []
        for i, (world_z, ends) in enumerate(sections):
            left, right = ends[lane]
            progress = i / (len(sections) - 1)
            ease = progress * progress * (3 - 2 * progress)
            width = legacy_width * (1 - ease) + (right - left) * ease
            middle = (left + right) / 2
            left, right = middle - width / 2, middle + width / 2
            heights = tuple(.18 + .03 * ease + ground_elevation(edge, world_z) for edge in (left, right))
            draft.append(Section(world_z - z, left - x, right - x, heights))
        lanes.append(draft)
    return lanes


def clipping_masks(lanes):
    for lane in lanes:
        for start, end in zip(lane, lane[1:]):
            low, high = sorted((start, end), key=lambda s: s.z)
            yield ((low.left - CURB_WIDTH, low.z), (low.right + CURB_WIDTH, low.z),
                   (high.right + CURB_WIDTH, high.z), (high.left - CURB_WIDTH, high.z))


def distance_to_edge(point, a, b):
    return (b[0] - a[0]) * (point[2] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def subtract(polygon, mask):
    edges = list(zip(mask, mask[1:] + mask[:1]))
    if any(max(distance_to_edge(p, a, b) for p in polygon) <= 1e-8 for a, b in edges):
        return [polygon]
    result = []
    for a, b in edges:
        outside, inside = [], []
        prev = polygon[-1]
        before = distance_to_edge(prev, a, b)
        for point in polygon:
            after = distance_to_edge(point, a, b)
            if (before >= 0) != (after >= 0):
                fraction = before / (before - after)
                cut = tuple(u + (v - u) * fraction for u, v in zip(prev, point))
                inside.append(cut)
                outside.append(cut)
            (inside if after >= 0 else outside).append(point)
            prev, before = point, after
        if len(outside) >= 3:
            result.append(outside)
        if len(inside) < 3:
            break
        polygon = inside
    return result


def clip_road(positions, normals, uv, indices, masks):
    """Cut generated pavement from the transition footprint, retaining its UVs."""
    vertices = [(*positions[i:i+3], *normals[i:i+3], *uv[(i//3)*2:(i//3)*2+2])
                for i in range(0, len(positions), 3)]
    for i in range(0, len(indices), 3):
        triangle = [vertices[j] for j in indices[i:i+3]]
        parts = [triangle]
        for mask in masks:
            parts = [outside for polygon in parts for outside in subtract(polygon, mask)]
        for polygon in parts:
            for i in range(1, len(polygon)-1):
                yield polygon[0], polygon[i], polygon[i+1]


def append_face(group, points, uv):
    positions, normals, texcoords, indices = group
    a, b, c = points[:3]
    u = tuple(y-x for x,y in zip(a,b))
    v = tuple(y-x for x,y in zip(a,c))
    normal = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    length = math.hypot(*normal)
    offset = len(positions) // 3
    for point, uv_pair in zip(points, uv):
        positions.extend(point)
        normals.extend(component / length for component in normal)
        texcoords.extend(uv_pair)
    indices.extend(offset + i for i in (0, 1, 2, 0, 2, 3))


def add_join_meshes(lanes, road, curb, counts):
    for lane in lanes:
        for near, far in zip(lane, lane[1:]):
            a, b = sorted((near, far), key=lambda s: s.z)
            al, ar = (a.left, a.road_y[0], a.z), (a.right, a.road_y[1], a.z)
            bl, br = (b.left, b.road_y[0], b.z), (b.right, b.road_y[1], b.z)
            append_face(road, (al, bl, br, ar), ((0, a.z/9), (0, b.z/9), (1, b.z/9), (1, a.z/9)))
            for start, end, side in ((al, bl, -1), (ar, br, 1)):
                def move(point, dx, dy):
                    return point[0] + dx, point[1] + dy, point[2]
                top = (move(start, -CURB_WIDTH if side < 0 else 0, CURB_DEPTH),
                       move(end, -CURB_WIDTH if side < 0 else 0, CURB_DEPTH),
                       move(end, 0 if side < 0 else CURB_WIDTH, CURB_DEPTH),
                       move(start, 0 if side < 0 else CURB_WIDTH, CURB_DEPTH))
                append_face(curb, top, tuple((p[0],p[2]) for p in top))
                inner = (start, end, move(end, 0, CURB_DEPTH), move(start, 0, CURB_DEPTH))
                outer_a, outer_b = move(start, side*CURB_WIDTH, 0), move(end, side*CURB_WIDTH, 0)
                outer = (outer_a, outer_b, move(outer_b, 0, CURB_DEPTH), move(outer_a, 0, CURB_DEPTH))
                for side_face in (inner if side > 0 else inner[::-1], outer[::-1] if side > 0 else outer):
                    append_face(curb, side_face, tuple((p[2],p[1]) for p in side_face))
            for cx in range(int(min(a.left, b.left)-CURB_WIDTH)//80, int(max(a.right,b.right)+CURB_WIDTH)//80 + 1):
                for cz in range(int(a.z)//80, math.ceil(b.z/80)):
                    counts[(cx, cz)] += 14


def curb_colliders(lanes, tile):
    for i, lane in enumerate(lanes):
        for j, (a, b) in enumerate(zip(lane, lane[1:])):
            for side, xa, xb, ya, yb in ((-1, a.left,b.left,a.road_y[0],b.road_y[0]),
                                         (1, a.right,b.right,a.road_y[1],b.road_y[1])):
                dx, dy, dz = xb-xa, yb-ya, b.z-a.z
                span = math.hypot(dx,dz)
                # Match the shipped kerb collision group so the bus can climb it.
                name = f'{tile}-join-{i}-{j}-{side}'
                yield {'id': name, 'feature': name, 'kind': 'separator',
                       'localCenter': [(xa+xb)/2+side*CURB_WIDTH/2, (ya+yb+CURB_DEPTH)/2, (a.z+b.z)/2],
                       'halfExtents': [CURB_WIDTH/2, CURB_DEPTH/2, math.hypot(span,dy)/2],
                       'rotationYXZ': [-math.atan2(dy,span), math.atan2(dx,dz), 0]}



def fit_nqs_guides(manifest, packets):
    """Match the two route guides to the lane bends beside the raised dividers."""
    import numpy as np

    # Fade out before either stop or tile boundary. The outer points,
    # scheduled boarding poses and route point counts stay unchanged.
    for tile, route, way, bounds in (
        ('0_-2', 'route', '1025049607', (-935., -883., -848., -815.)),
        ('-1_0', 'reverseRoute', '1025049609', (380., 435., 463., 485.)),
    ):
        if tile not in packets or route not in manifest:
            continue
        lane = next(l for l in packets[tile]['lanes'] if f'-tm-way-{way}-' in l['id'])
        x, _, z = np.asarray(lane['localCenterline']).T
        ix, iz = map(int, tile.split('_'))
        x = x + ix * manifest['tileSize']
        z = z + iz * manifest['tileSize']
        if z[0] > z[-1]:
            x, z = x[::-1], z[::-1]
        a, b, c, d = bounds
        for p in manifest[route]:
            if not a < p[1] < d:
                continue
            delta = np.interp(p[1], z, x) - p[0]
            if abs(delta) > 5.:
                continue
            t = min(1., (p[1]-a)/(b-a), (d-p[1])/(d-c))
            weight = t*t*(3.-2.*t)
            p[0] = round(float(p[0] + weight*delta), 5)
