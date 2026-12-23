"""Carry the NQS past Avenida El Dorado station to the skew end of the Calle 26 deck.

Use one set of cross sections for paving, kerbs, paint and vehicle guidance.
The scene boundary at Z=800 is neither a junction nor a change of road width.
"""

import math
from pathlib import Path

import numpy as np
import shapely as sh
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from legacy_road_surfaces import compact_legacy_buffers
from nqs_calle26 import (
    BLACK,
    CURB,
    EDGE,
    JOINT_STEEL,
    STRIPE,
    SURVEY,
    TILE,
    UP,
    Deck,
    smooth,
    xyz,
)
from nqs_tunnels import surveyed_paths
from regulatory_signage import PLAN, Paint
from roadside_fixtures import read_glb
from route_grade import ground_at
from scipy.interpolate import PchipInterpolator
from tunnel_calle26 import cut_faces

MARKER = "elDoradoApproach"
STATION = 704
BOUNDARY = 800
END = 836
RAMP = 24157168
WAYS = (89739304, RAMP, 89725071, 188699717)
ASPHALT, EXIT, BUS, BRICK = "road.asphalt", "ramp", "m7", "ground.brickPavers"
CELLS = [f"{i}_{j}" for i in (-2, -1) for j in (8, 9, 10)]


def trim_station(path, add_accessor, write_glb):
    """Retain the station, bus pavements and their four continuous separators."""
    doc, raw = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return None
    data = bytearray(raw)
    active = set(doc["scenes"][doc.get("scene", 0)]["nodes"])
    for node in doc["nodes"]:
        active.update(node.get("children", []))
    area = sh.box(-116, STATION, -30, BOUNDARY + 0.5)
    path_cut = sh.box(-117, STATION, -96, BOUNDARY + 0.5)
    delta = 0
    changed = False
    for i, node in enumerate(doc["nodes"]):
        key = node.get("name", "")
        if i not in active or "mesh" not in node or not key.startswith("chunk|roads|"):
            continue
        if key.rsplit("|", 1)[-1] not in CELLS:
            continue
        parts = doc["meshes"][node["mesh"]]["primitives"]
        for part in parts[:]:
            name = doc["materials"][part["material"]]["name"]
            if name not in ("m6", "m9", "m10", "m11", "m12", "m13"):
                continue
            v, ix = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
            faces = v[ix]
            # The bus stripes are 1 cm higher than the general lane paint.
            use = (
                faces[:, :, 1].max(axis=1) < 0.205
                if name == "m9"
                else np.ones(len(ix), bool)
            )
            rest = cut_faces(
                faces[use], path_cut if name == "m10" else area, np.zeros(2)
            )
            if rest is None:
                continue
            kept = np.concatenate([rest, faces[~use]])
            changed = True
            delta += len(kept) - len(ix)
            if len(kept):
                append_geometry(
                    doc,
                    data,
                    part,
                    kept.reshape(-1, 8),
                    np.zeros(3),
                    np.ones(3),
                    add_accessor,
                )
            else:
                parts.remove(part)
    # A cell can consist solely of the old outer lane. Drop its empty mesh,
    # keeping the scene node and renumbering surviving mesh references.
    ids = {
        i: j
        for j, i in enumerate(
            i for i, mesh in enumerate(doc["meshes"]) if mesh["primitives"]
        )
    }
    if len(ids) != len(doc["meshes"]):
        doc["meshes"] = [doc["meshes"][i] for i in ids]
        for node in doc["nodes"]:
            if "mesh" in node:
                i = node.pop("mesh")
                if i in ids:
                    node["mesh"] = ids[i]
    if changed:
        doc.setdefault("extras", {})[MARKER] = True
        write_glb(path, doc, compact_legacy_buffers(doc, data), compress=False)
    return delta


def at_z(way, z):
    p = np.asarray(way.coords)
    if p[0, 1] > p[-1, 1]:
        p = p[::-1]
    return np.interp(z, p[:, 1], p[:, 0])


class Approach:
    def __init__(self, deck):
        self.deck = deck
        self.paint = Paint()
        self.dividers = []
        # Left to right, looking south. Splay the last 36 m to meet the
        # girder's normal, not a horizontal cut through the sloping deck.
        s = deck.north_end
        _, inner, outer = deck.widths(s, 1)
        gap, other, edge = deck.widths(s, -1)
        self.end = np.array(
            [deck.at(s, v) for v in (outer, inner, -1.9, 1.9 - gap, -other, -edge)]
        )
        # Outside faces of the station separators, measured in the shared
        # game frame. Stay 2 cm under their caps, including at the bends.
        self.station = np.array(
            [
                [704, -78.30, -57.28],
                [717, -80.28, -59.27],
                [763, -87.08, -65.22],
                [800, -92.87, -71.56],
            ]
        )
        # Transfer both surveyed pairs of northbound lanes into the three
        # bridge lanes. The last lane opens on the outside as traffic leaves
        # the bridge. The other side forks into the two-lane exit 24157168.
        ways = deck.ways
        self.east = PchipInterpolator(
            [704, 724, 755, 780, 800, 818, END],
            [
                -37.61,
                -40.29,
                at_z(ways[89725071], 755) + 4.65,
                at_z(ways[89725071], 780) + 4.3,
                at_z(ways[89725071], 800) + 4.12,
                at_z(ways[89725071], 818) + 3.40,
                self.end[-1, 0],
            ],
        )
        # Keep the boarding ramp clear of both tapers. At the far end
        # each double-width slab meets one 3.98 m transit lane.
        self.bus = PchipInterpolator(
            [800, 808, 818, 826, END],
            [
                [-92.87, -84.59, -79.86, -71.56],
                [-94.02, -86.03, -81.14, -73.18],
                [-95.53, -87.91, -83.13, -75.84],
                [-96.45, -90.12, -84.67, -78.74],
                self.end[1:5, 0],
            ],
        )
        self.west = PchipInterpolator(
            [704, 720, 740, 766, 790, 808, 820, END],
            [-97.13, -98.9, -101.4, -105.12, -109.91, -114.0, -117, -120],
        )
        self.split = PchipInterpolator(
            [704, 740, 765, 790, 808, 820, END],
            [-89.08, -94.3, -98.14, -102.34, -105.73, -107.34, self.end[0, 0]],
        )

    def row(self, s):
        """One station across through lanes, two busways, median and exit."""
        if s < BOUNDARY:
            l, r = (np.interp(s, self.station[:, 0], x) for x in self.station.T[1:])
            b = [l, l + 8.29, r - 8.29, r]
        else:
            b = self.bus(s)
        blend = smooth(s, BOUNDARY, END)
        x = [self.split(s), *b, self.east(s)]
        z = s + blend * (self.end[:, 2] - END)
        pts = []
        for u, v in zip(x, z):
            if s < BOUNDARY:
                y = 0.155 + 0.025 * smooth(s, STATION, 738)
            else:
                y = self.deck.ground([u, v]) + 0.01 + 0.06 * blend
            pts.append(np.array([u, y, v]))
        if s == END:
            pts = list(self.end)
        a, b, c, d, e, f = pts
        # The exit stays at grade as the main carriageway climbs.
        t = smooth(s, 756, 813)
        ramp_z = a[2]
        outer = (1 - t) * self.west(s) + t * (at_z(self.deck.ways[RAMP], ramp_z) - 3.67)
        side_y = (
            0.155 + 0.025 * smooth(s, STATION, 738)
            if s < BOUNDARY
            else self.deck.ground([outer, ramp_z]) + 0.012
        )
        left = np.array([outer, side_y, ramp_z])
        right = (
            a.copy()
            if s <= 808 or outer + 7.34 >= a[0]
            else np.array([outer + 7.34, side_y, ramp_z])
        )
        return np.array([left, right, a, b, c, d, e, f])

    def quad(self, mat, p, q, r, t, uv=None):
        # First pair at the station end, second pair on the next section.
        for idx in ((0, 2, 3), (0, 3, 1)):
            verts = np.array([p, q, r, t])[list(idx)]
            if np.cross(verts[1] - verts[0], verts[2] - verts[0])[1] < 0:
                verts = verts[::-1]
                idx = idx[::-1]
            batch = self.paint.parts[mat]
            n = len(batch)
            self.paint.triangle(mat, *verts)
            if len(batch) > n:
                if uv is not None:
                    batch[-1][:, 6:] = np.array(uv)[list(idx)]
                elif mat in (ASPHALT, EXIT):
                    batch[-1][:, 6:] *= [1 / 7, -1 / 7]
                elif abs(batch[-1][0, 4]) < 0.5:
                    batch[-1][:, 6:] = np.column_stack((verts[:, 2], verts[:, 1]))
                elif mat == BRICK:
                    batch[-1][:, 6:] *= [1 / 2.5, -1 / 2.5]

    def stripe(self, p, q, mat=STRIPE, width=0.15):
        u = np.array([width / 2, 0, 0])
        h = UP * 0.023
        self.quad(mat, p + h - u, p + h + u, q + h - u, q + h + u)

    def kerb(self, p, q, width, height):
        delta = np.array([width, 0.0, 0.0])
        h = UP * height
        self.quad(CURB, p + h, p + delta + h, q + h, q + delta + h)
        for u in (np.zeros(3), delta):
            self.quad(CURB, p + u, p + u + h, q + u, q + u + h)

    @staticmethod
    def north_lane(row, s, lane):
        return row[6] + (row[7] - row[6]) * (1 - 0.25 * smooth(s, 818, 738)) * lane / 3

    def pave(self):
        for s in range(STATION, END, 2):
            a, b = self.row(s), self.row(s + 2)
            for i in (0, 2, 6):
                self.quad(EXIT if i == 0 else ASPHALT, a[i], a[i + 1], b[i], b[i + 1])
            # Three lane centres continue all the way to the bridge. The
            # second pair of northbound OSM lanes fans out on the approach.
            if s == STATION:
                # The cut crosses three existing dashes partway through.
                for x in (-89.07, -85.74, -82.41):
                    self.stripe(
                        np.array([x, 0.177, s]), np.array([x - 0.40, 0.177, s + 3])
                    )
            if (END - s) % 10 in (0, 8) and s >= 716:
                for k in (1, 2):
                    self.stripe(
                        a[2] + (a[3] - a[2]) * k / 3, b[2] + (b[3] - b[2]) * k / 3
                    )
                if s < 792:
                    self.stripe(a[2], b[2])
            if (END - s) % 10 in (0, 8):
                if s >= 716:
                    self.stripe((a[0] + a[1]) / 2, (b[0] + b[1]) / 2)
                for k in range(1, 4 if s < 788 else 3):
                    self.stripe(self.north_lane(a, s, k), self.north_lane(b, s + 2, k))
            if s >= 792:

                def exit_edge(row):
                    return row[2] + [np.interp(row[2, 2], [792, 826], [0, 0.63]), 0, 0]

                self.stripe(exit_edge(a), exit_edge(b))
                if s >= 802:
                    self.stripe(a[1] - [0.27, 0, 0], b[1] - [0.27, 0, 0])
            if b[2, 0] - b[1, 0] > 0.001:
                self.quad(
                    "ground.sidewalk",
                    a[1] + 0.16 * UP,
                    a[2] + 0.16 * UP,
                    b[1] + 0.16 * UP,
                    b[2] + 0.16 * UP,
                )
                for i in (1, 2):
                    self.quad(CURB, a[i], a[i] + 0.16 * UP, b[i], b[i] + 0.16 * UP)
            for i, sign in ((0, -1), (7, 1)):
                self.stripe(a[i] - [sign * 0.55, 0, 0], b[i] - [sign * 0.55, 0, 0])
                self.kerb(a[i], b[i], sign * 0.32, 0.18)
                if s == STATION or s + 2 == END:
                    p = a[i] if s == STATION else b[i]
                    q = p + [sign * 0.32, 0, 0]
                    self.quad(CURB, p, q, p + 0.18 * UP, q + 0.18 * UP)
                for lo, hi, mat in (
                    (0.32, 1.50, BRICK),
                    (1.50, 3.20, "ground.sidewalk"),
                ):
                    v, w = [sign * lo, 0.165, 0], [sign * hi, 0.165, 0]
                    self.quad(mat, a[i] + v, a[i] + w, b[i] + v, b[i] + w)
                v = [sign * 3.2, 0, 0]
                self.quad(
                    CURB,
                    a[i] + v - 0.1 * UP,
                    a[i] + v + 0.165 * UP,
                    b[i] + v - 0.1 * UP,
                    b[i] + v + 0.165 * UP,
                )
            for i, sign in ((3, -1), (6, 1)):

                def edge_line(row, t, i=i, sign=sign):
                    return row[i] + [
                        sign * (0.58 - 0.36 * smooth(t, STATION, 775)),
                        0,
                        0,
                    ]

                self.stripe(
                    edge_line(a, s),
                    edge_line(b, s + 2),
                    STRIPE if s < 766 else EDGE,
                    0.14,
                )
            if s < BOUNDARY:
                continue
            for i, sign, phase in ((3, 1, 27.1846), (5, -1, 16.9520)):
                # Preserve the UV orientation and slab joints of m7 at the station.
                def tex(t, sign=sign, phase=phase):
                    v = phase + sign * (t - 800) / 8.89
                    u = 0.055 * (1 - smooth(t, 800, 824))
                    return [
                        ((1 + sign) / 2 + sign * u, v),
                        (
                            (1 - sign) / 2 - sign * u,
                            v - (0.12874 if sign == 1 else -0.14083),
                        ),
                    ]

                self.quad(BUS, a[i], a[i + 1], b[i], b[i + 1], tex(s) + tex(s + 2))
                if s < 818 and s % 10 in (0, 8):
                    self.stripe((a[i] + a[i + 1]) / 2, (b[i] + b[i + 1]) / 2)
            for i, sign in ((3, 1), (4, -1), (5, 1), (6, -1)):
                # Move the kerb out of the swept bus path as the pair
                # narrows. Meet the 18 cm median lip or the centre of
                # the deck's low lane blocks at the end of the taper.
                def profile(row, t, i=i, sign=sign):
                    weight = smooth(t, 805, END)
                    median = i in (4, 5)
                    w = 0.50 * (1 - weight) + (0.18 if median else 0.28) * weight
                    h = 0.24 * (1 - weight) + (0.16 if median else 0.13) * weight
                    axis = row[i] + [
                        sign * (0.25 * (1 - weight) - (0.09 if median else 0) * weight),
                        0,
                        0,
                    ]
                    l, r = axis - [w / 2, 0, 0], axis + [w / 2, 0, 0]
                    return axis, w, h, [l, l + h * UP, r + h * UP, r]

                p, w1, h1, start = profile(a, s)
                q, w2, h2, end = profile(b, s + 2)
                for j in range(3):
                    self.quad(CURB, start[j], start[j + 1], end[j], end[j + 1])
                if s + 2 == END and i in (3, 6):
                    self.quad(CURB, *[end[j] for j in (0, 1, 3, 2)])
                self.dividers.append((p, q, (w1 + w2) / 4, (h1 + h2) / 2))
            self.quad(
                "ground.grass" if s >= 824 else "ground.sidewalk",
                a[4] + UP * 0.14,
                a[5] + UP * 0.14,
                b[4] + UP * 0.14,
                b[5] + UP * 0.14,
            )

        # A narrow sealed joint where the concrete bus slabs meet the
        # asphalt deck. End it against the kerbs, clear of the median.
        a, b = self.row(END - 2), self.row(END)
        for i in (3, 5):
            for mat, start, stop, height in (
                (JOINT_STEEL, 0.15, 0.10, 0.016),
                (BLACK, 0.10, 0.045, 0.012),
                (JOINT_STEEL, 0.045, 0, 0.016),
            ):

                def edge(j, d, height=height):
                    q = b[j] + d * (a[j] - b[j]) / np.linalg.norm(b[j] - a[j])
                    return q + UP * height

                self.quad(
                    mat,
                    edge(i, start),
                    edge(i + 1, start),
                    edge(i, stop),
                    edge(i + 1, stop),
                )

    def paving(self, points, exit_lane):
        """Second UV set and blend for the last metres of the through and slip lanes."""
        coords = np.zeros((len(points), 3), dtype=np.float32)
        for i, p in enumerate(points):
            if p[1] < 792:
                continue
            if exit_lane:
                coords[i] = [*(p - [-640, 640]), smooth(p[1], 811, self.end[0, 2])]
                continue
            s = self.deck.along(p)
            side = 1 if p[0] < -91 else -1
            q, n = self.deck.frame(s)
            _, inner, outer = self.deck.widths(s, side)
            # Same longitudinal phase and wheel tracks as Deck.strip.
            coords[i] = [
                (abs((p - q) @ n) - inner) * 10.35 / (outer - inner),
                s if side > 0 else s * 0.94 + 11.6,
                smooth(s, self.deck.north_end - 34, self.deck.north_end),
            ]
        return coords

    def guide(self, manifest):
        # The route follows the platform-side lane at the station. Blend
        # onto the surveyed centreline before the passing lane disappears.
        for key, way in (("route", 1006826684), ("reverseRoute", 1510576144)):
            for point in manifest[key]:
                x, z = point
                if -115 < x < -55 and 784 < z < 858:
                    blend = smooth(z, 784, 832) * smooth(z, 858, 832)
                    point[0] = x + (at_z(self.deck.ways[way], z) - x) * blend

    def adjust_packet(self, packet, offset):
        shapes = packet["physics"]
        shapes[:] = [c for c in shapes if not c["id"].startswith(f"{TILE}-join-")]
        for i, (p, q, radius, height) in enumerate(self.dividers):
            key = f"{TILE}-dorado-{i}"
            d = q - p
            length = math.hypot(*d[PLAN])
            c = (p + q + UP * height) / 2 - xyz(offset, 0)
            shapes.append(
                {
                    "id": key,
                    "feature": key,
                    "kind": "separator",
                    "localCenter": c.round(5).tolist(),
                    "halfExtents": [radius, height / 2, length / 2],
                    "rotationYXZ": [-math.atan2(d[1], length), math.atan2(*d[PLAN]), 0],
                }
            )
        for pole in packet["placements"]:
            if pole["asset"] != "utility.pole":
                continue
            x, _, z = np.asarray(pole["localPosition"]) + xyz(offset, 0)
            if not (800 < z < 834 and -120 < x < -50):
                continue
            i, sign = (0, -1) if x < -95 else (7, 1)
            stations = [self.row(t)[i] for t in range(BOUNDARY, END + 1, 2)]
            px, py, pz = np.array(stations).T
            pole["localPosition"] = (
                (
                    np.array(
                        [
                            np.interp(z, pz, px) + sign * 1.94,
                            np.interp(z, pz, py) + 0.165,
                            z,
                        ]
                    )
                    - xyz(offset, 0)
                )
                .round(4)
                .tolist()
            )

    def lane_point(self, t, lane):
        row = self.row(t)
        i = (6, 0, 2, 6)[lane]
        u = (0.625, 0.75, 0.5, 0.125)[lane]
        if i == 6:
            return self.north_lane(row, t, u * 4) + UP * 0.045
        if lane == 1:
            u -= 0.25 * smooth(t, 756, 806)
        p = row[i] + u * (row[i + 1] - row[i])
        p[1] += 0.045
        return p

    def station_lanes(self, meta):
        # The four station paths used to stop 21-36 m short of their
        # downstream paths. Bind each to the corresponding paved lane,
        # without modifying the scheduled service, ports or boarding poses.
        for lane in meta["lanes"]:
            points = np.array(lane["pts"])
            north = points[0, 1] > points[-1, 1]
            if north:
                points = points[::-1]
            x, z = points[-1]
            if north and 778 < z < 780 and -65 < x < -54:
                k = 0 if x > -60 else 3
            elif not north and 764 < z < 765 and -100 < x < -90:
                k = 1 if lane["lane"] == 0 else 2
            else:
                continue
            pts = points[points[:, 1] < STATION].tolist()
            for t in range(STATION, BOUNDARY + 1, 2):
                p = self.lane_point(t, k)[PLAN]
                if t < 738:
                    old = np.interp(t, points[:, 1], points[:, 0])
                    p[0] = old + (p[0] - old) * smooth(t, STATION, 738)
                pts.append(p.round(5).tolist())
            lane["pts"] = pts[::-1] if north else pts

    def traffic(self, packet, offset):
        def local(points):
            return (np.asarray(points) - xyz(offset, 0)).round(5).tolist()

        for lane in packet["lanes"]:
            key = lane["id"]
            if key == "nqs26-approach-89725040":
                k = 2
            elif key.endswith("-way-24157168-0"):
                k = 1
            elif key.endswith("-way-89725071-0"):
                k = 0
            elif key.endswith("-way-188699717-0"):
                k = 3
            else:
                continue
            pts = np.array(lane["localCenterline"]) + xyz(offset, 0)
            seq = [self.lane_point(t, k) for t in range(BOUNDARY, END + 1, 2)]
            if k == 1:
                seq += [p for p in pts if p[2] > seq[-1][2] + 1]
            elif k == 2:
                seq = [p for p in seq if p[2] < pts[-1, 2] - 2] + [pts[-1]]
            else:
                # The two surveyed ways share one node on the deck. Approach
                # that common node smoothly instead of cutting through a wall.
                for s in range(self.deck.north_end + 2, -82, 2):
                    _, inside, outside = self.deck.widths(s, -1)
                    u = inside + (outside - inside) * (0.83 if k == 0 else 0.17)
                    q = self.deck.at(s, -u, 0.045)
                    if q[2] >= pts[0, 2] - 1:
                        break
                    q[0] += smooth(q[2], 842, pts[0, 2]) * (
                        np.interp(q[2], [seq[0][2], pts[0, 2]], [seq[0][0], pts[0, 0]])
                        - q[0]
                    )
                    seq.append(q)
                seq = [pts[0]] + seq[::-1]
            lane["trafficCenterline"] = local(seq)
            lane["trafficJoinDistance"] = 0.25


def write_tile(path, doc, raw, spec, approach, offset, add_accessor, write_glb):
    node = doc["nodes"][0]
    scale, origin = np.asarray(node["scale"]), np.asarray(node["translation"])
    parts = doc["meshes"][node["mesh"]]["primitives"]
    data = bytearray(raw)
    # Clip only the old approaches. The deck's own curbs and median start
    # at a skew cross-section. Leave the nearby ramp and retaining wall intact.
    end = approach.end[:, PLAN]
    left = approach.row(END)[0, PLAN]
    bounds = sh.Polygon(
        [(-115, 799), (-123, left[1]), *end, (-44, end[-1, 1]), (-39, 799)]
    )
    underlying = bounds.union(
        sh.Polygon([end[0], (-118, 868), (-67, 868), (-62, 832), end[-1]])
    )
    # The former northbound curb and divider continue past the skew
    # abutment into the first 2 m of deck. Cut to the deck edges, leaving
    # the low lane blocks that straddle the inner edge intact.
    deck = approach.deck

    def mouth(inset):
        a, b = [], []
        for s in range(deck.north_end, deck.north_end + 5, 2):
            _, inner, outer = deck.widths(s, -1)
            a.append(deck.xy(s, -(inner + inset)))
            b.append(deck.xy(s, -outer))
        return bounds.union(sh.Polygon(a + b[::-1]).buffer(0.003))

    shoulder = mouth(0.16)
    divider = mouth(-0.04)
    delta = 0
    for part in parts[:]:
        name = doc["materials"][part["material"]]["name"]
        if name in ("road.trunk", "road.marking", "road.busway", "road.busway.asphalt"):
            cut = underlying
        elif name in (
            "road.asphalt",
            "road.paint.white",
            "road.paint.yellow",
            "road.separator",
            CURB,
            "ground.sidewalk",
            BRICK,
            "ground.grass",
        ):
            if name in (CURB, "ground.sidewalk"):
                cut = shoulder
            elif name == "road.separator":
                cut = divider
            else:
                cut = bounds
        else:
            continue
        v, ix = mesh_arrays(doc, raw, part, scale, origin)
        rest = cut_faces(v[ix], cut, offset)
        if rest is not None:
            delta += len(rest) - len(ix)
            if len(rest):
                append_geometry(
                    doc, data, part, rest.reshape(-1, 8), origin, scale, add_accessor
                )
            else:
                parts.remove(part)
    for name, tris in approach.paint.parts.items():
        vertices = np.concatenate(tris)
        vertices[:, PLAN] -= offset
        if (
            not np.isfinite(vertices).all()
            or vertices[:, PLAN].min() < 0
            or vertices[:, PLAN].max() > 640
        ):
            raise ValueError(f"Bad El Dorado strip {name}")
        # One material instance spans the boundary; a clip on either end
        # would reintroduce a pavement gap when a streaming tier changes.
        part = {"mode": 4, "material": len(doc["materials"])}
        extras = {
            "corridorSurface": {ASPHALT: "m6", EXIT: "m6", BRICK: "m11"}.get(
                name, name
            ),
            "roadInfill": True,
        }
        pbr = {"metallicFactor": 0, "roughnessFactor": 0.92}
        if name in (BLACK, JOINT_STEEL):
            pbr = next(
                m["pbrMetallicRoughness"] for m in doc["materials"] if m["name"] == name
            )
        doc["materials"].append(
            {
                "name": "dorado." + name,
                "doubleSided": True,
                "extras": extras,
                "pbrMetallicRoughness": pbr,
            }
        )
        append_geometry(doc, data, part, vertices, origin, scale, add_accessor)
        if name in (ASPHALT, EXIT):
            points, _ = mesh_arrays(doc, data, part, scale, origin)
            uv = approach.paving(points[:, PLAN] + offset, name == EXIT)
            part["attributes"]["_PAVING"] = add_accessor(
                doc, data, uv, 5126, len(uv), "VEC3", 34962
            )
            extras["pavingTo"] = "road.asphalt" if name == EXIT else "nqs.asphalt"
        parts.append(part)
        delta += len(tris)
    doc.setdefault("extras", {})[MARKER] = {
        "start": STATION,
        "end": END,
        "ways": list(WAYS),
    }
    spec["triangles"] += delta
    spec["draws"] = len(parts)
    write_glb(path, doc, compact_views(doc, data))


def model(root, manifest, packets, project):
    size, step = manifest["tileSize"], manifest["groundStep"]
    survey = set(map(str, SURVEY + WAYS))
    ways = surveyed_paths(root / f"osm/candelaria_{TILE}.osm", survey, project)
    if set(ways) != survey:
        raise ValueError("Check NQS station and ramp survey")
    deck = Deck(
        {int(k): v for k, v in ways.items()},
        lambda p: ground_at(packets, size, step, *p),
        None,
    )
    return Approach(deck)


def station(assets, approach, add_accessor, write_glb):
    """Update the three draw distances when the station world is assembled."""
    from pack_tiles import read_json, write_json

    meta = read_json(assets / "world_meta.json")
    approach.station_lanes(meta)
    cells = {c["cell"]: c for c in meta["tiers"]["cells"]}
    for tier in range(3):
        targets = (
            [assets / "world.glb"]
            if tier == 2
            else [assets / f"chunks/t{tier}/{k}.glb" for k in CELLS]
        )
        for target in targets:
            delta = trim_station(target, add_accessor, write_glb)
            if delta is None:
                continue
            if tier == 2:
                meta["tiers"]["worldBytes"] = target.stat().st_size
            else:
                cells[target.stem]["tris"][tier] += delta
                cells[target.stem]["bytes"][tier] = target.stat().st_size
            meta["tiers"]["stats"][f"T{tier}"]["roads"] += delta
    write_json(assets / "world_meta.json", meta)


def apply(
    root, output, manifest, packets, project, add_accessor, write_glb, assets=None
):
    if TILE not in packets:
        return
    spec = manifest["tiles"][TILE]
    path = output / spec["mesh"]
    doc, raw = read_glb(path)
    approach = model(root, manifest, packets, project)
    if assets is not None:
        station(assets, approach, add_accessor, write_glb)
    if MARKER in doc.get("extras", {}):
        return
    size = manifest["tileSize"]
    offset = np.array([-size, size])
    packet = packets[TILE]
    approach.pave()
    approach.adjust_packet(packet, offset)
    approach.traffic(packet, offset)
    approach.guide(manifest)
    write_tile(path, doc, raw, spec, approach, offset, add_accessor, write_glb)
    return spec


if __name__ == "__main__":
    from argparse import ArgumentParser
    from functools import partial

    from pack_tiles import add_accessor, read_json, world_xz, write_glb, write_json

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    root = Path(__file__).resolve().parents[3]
    output = parser.parse_args().assets / "corridor"
    frame = read_json(root / "src/prep/corridor/contract.json")["frame"]
    manifest = read_json(output / "index.json")
    packets = {TILE: read_json(output / f"{TILE}.json")}
    result = apply(
        root,
        output,
        manifest,
        packets,
        partial(world_xz, frame=frame),
        add_accessor,
        write_glb,
        output.parent,
    )
    if result:
        write_json(output / "index.json", manifest)
        write_json(output / f"{TILE}.json", packets[TILE])
    print(result or "El Dorado approach already fitted")
