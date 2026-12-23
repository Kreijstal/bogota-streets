#!/usr/bin/env python3
"""Unified multi-tile builder for the La Candelaria district (Tiles 0_6, 1_6, 1_5).

Merges archived OpenStreetMap surveys (osm/candelaria_{0_6,1_6,1_5}.osm), parses both
ways and multipolygon relations (with true open courtyard holes), models Wikimedia Commons
referenced landmarks, and guarantees 100% exact paired boundary ports across shared seams
(0_6 <-> 1_6 and 1_5 <-> 1_6).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORRIDOR_DIR = Path(__file__).resolve().parent
CONTRACT_PATH = CORRIDOR_DIR / "contract.json"
OSM_DIR = ROOT / "osm"
DEM_PATH = OSM_DIR / "dem_bogota.json"
TILES_DIR = CORRIDOR_DIR / "tiles"


class DEMSampler:
    """Continuous bilinear elevation sampler over Copernicus GLO-30 DEM (0.0m at UNAL datum)."""

    def __init__(self, path: Path):
        if not path.exists():
            self.enabled = False
            return
        d = json.loads(path.read_text(encoding="utf-8"))
        self.enabled = True
        self.step = float(d["corridorStepM"])
        self.grid: dict[tuple[int, int], float] = {}
        for k, v in d["corridorGrid"].items():
            ix, iz = (int(s) for s in k.split("_"))
            self.grid[(ix, iz)] = float(v)
        b = d["basin"]
        self.bx0, self.bz0, self.bstep = float(b["x0"]), float(b["z0"]), float(b["stepM"])
        self.bnx, self.bnz = int(b["nx"]), int(b["nz"])
        self.belev = [float(v) for v in b["elevRel"]]

    def _basin(self, wx: float, wz: float) -> float:
        fx = (wx - self.bx0) / self.bstep
        fz = (wz - self.bz0) / self.bstep
        x0 = max(0, min(self.bnx - 2, int(math.floor(fx))))
        z0 = max(0, min(self.bnz - 2, int(math.floor(fz))))
        tx = max(0.0, min(1.0, fx - x0))
        tz = max(0.0, min(1.0, fz - z0))
        s = self.bnx
        v00 = self.belev[z0 * s + x0]
        v10 = self.belev[z0 * s + x0 + 1]
        v01 = self.belev[(z0 + 1) * s + x0]
        v11 = self.belev[(z0 + 1) * s + x0 + 1]
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - tz) + (v01 * (1.0 - tx) + v11 * tx) * tz

    def elev(self, wx: float, wz: float) -> float:
        if not self.enabled:
            return 0.0
        fx = wx / self.step
        fz = wz / self.step
        x0, z0 = int(math.floor(fx)), int(math.floor(fz))
        tx, tz = fx - x0, fz - z0
        g = self.grid
        v00 = g.get((x0, z0))
        if v00 is None:
            return self._basin(wx, wz)
        v10 = g.get((x0 + 1, z0))
        v01 = g.get((x0, z0 + 1))
        v11 = g.get((x0 + 1, z0 + 1))
        if v10 is None or v01 is None or v11 is None:
            return self._basin(wx, wz)
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - tz) + (v01 * (1.0 - tx) + v11 * tx) * tz


DEM: DEMSampler | None = None


def elev_at(wx: float, wz: float) -> float:
    return DEM.elev(wx, wz) if DEM is not None else 0.0


def resample_polyline(pts: list[tuple[float, float]], max_step: float = 16.0) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return pts
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d <= max_step:
            out.append(b)
        else:
            n = int(math.ceil(d / max_step))
            for k in range(1, n + 1):
                t = k / n
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


CALLE_92_UPPER = ("661062293", "862765603")
CALLE_92_TILE = "3_-8"


def calle_92_upper_profile(points):
    """Fit the OSM layer-2 flyover over the existing layer-1 carriageways."""
    segments = []
    total = 0.0
    for a, b in zip(points, points[1:]):
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dz)
        if length > .01:
            segments.append((a, dx, dz, length, total))
            total += length

    def height(x, z):
        nearest, station = math.inf, 0.0
        for (ax, az), dx, dz, length, start in segments:
            t = max(0.0, min(1.0, ((x - ax) * dx + (z - az) * dz) / (length * length)))
            distance = (x - ax - t * dx)**2 + (z - az - t * dz)**2
            if distance < nearest:
                nearest, station = distance, start + t * length
        # The OSM layer gives the ordering. Fit the rise to the lower decks
        # and feather the approaches into the mapped continuation at each end.
        approach = min(station / 145.0, (total - station) / 160.0, 1.0)
        blend = approach * approach * (3 - 2 * approach)
        return ROAD_Y + (11.65 - ROAD_Y) * blend

    return height

TILE_SIZE = 640.0
CELL_SIZE = 80.0
CLIP_EPS = 0.002

ROAD_Y = 0.17
BUSWAY_Y = 0.21
MARKING_Y = 0.224
PED_Y = 0.34
CURB_Y = 0.355
SEP_Y = 0.44
GROUND_Y = 0.08
PARK_Y = 0.32
PLAZA_Y = 0.345
STATION_FLOOR_Y = 0.90

TARGET_TILES = {
    "0_1": {
        "ox": 0.0,
        "oz": 640.0,
        "osm": "osm/candelaria_0_1.osm",
        "source": "osm/candelaria_0_1.osm (OpenStreetMap survey bbox -74.0794,4.6251,-74.0734,4.6311); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "0_2": {
        "ox": 0.0,
        "oz": 1280.0,
        "osm": "osm/candelaria_0_2.osm",
        "source": "osm/candelaria_0_2.osm (OpenStreetMap survey bbox -74.0794,4.6193,-74.0734,4.6253); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "0_3": {
        "ox": 0.0,
        "oz": 1920.0,
        "osm": "osm/candelaria_0_3.osm",
        "source": "osm/candelaria_0_3.osm (OpenStreetMap survey bbox -74.0794,4.6136,-74.0734,4.6195); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "1_3": {
        "ox": 640.0,
        "oz": 1920.0,
        "osm": "osm/candelaria_1_3.osm",
        "source": "osm/candelaria_1_3.osm (OpenStreetMap survey bbox -74.0736,4.6136,-74.0677,4.6195); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "1_4": {
        "ox": 640.0,
        "oz": 2560.0,
        "osm": "osm/candelaria_1_4.osm",
        "source": "osm/candelaria_1_4.osm (OpenStreetMap survey bbox -74.0736,4.6078,-74.0677,4.6137); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "0_5": {
        "ox": 0.0,
        "oz": 3200.0,
        "osm": "osm/candelaria_0_5.osm",
        "source": "osm/candelaria_0_5.osm (OpenStreetMap survey bbox -74.0794,4.6020,-74.0734,4.6080); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "0_6": {
        "ox": 0.0,
        "oz": 3840.0,
        "osm": "osm/candelaria_0_6.osm",
        "source": "osm/candelaria_0_6.osm (OpenStreetMap survey bbox -74.0794,4.5962,-74.0734,4.6022); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
    "1_6": {
        "ox": 640.0,
        "oz": 3840.0,
        "osm": "osm/candelaria_1_6.osm",
        "source": "osm/candelaria_1_6.osm (OpenStreetMap survey bbox -74.0736,4.5962,-74.0677,4.6022); refs/sources.json (Wikimedia Commons CC0/CC-BY-SA)",
    },
    "1_5": {
        "ox": 640.0,
        "oz": 3200.0,
        "osm": "osm/candelaria_1_5.osm",
        "source": "osm/candelaria_1_5.osm (OpenStreetMap survey bbox -74.0736,4.6020,-74.0677,4.6080); refs/sources.json (Wikimedia Commons CC-BY-SA)",
    },
}

# Station building footprints replaced by reusable station.standard placements
SKIP_STATION_WAYS = {
    "509352040",   # Estación Museo del Oro (1_6)
    "509712911",   # Estación San Victorino wagon 1 (0_6)
    "1353049129",  # Estación San Victorino wagon 2 (0_6)
    "1353049130",  # Estación San Victorino wagon 3 (0_6)
    "1462722863",  # Estación Las Aguas platform A (1_5)
    "1462722864",  # Estación Las Aguas platform B (1_5)
    "509715359",   # Estación Las Nieves wagon 1 (0_5)
    "1353049144",  # Estación Las Nieves wagon 2 (0_5)
    "1464950574",  # Estación Calle 19 wagon 1 (0_5)
    "1464950575",  # Estación Calle 19 wagon 2 (0_5)
    "558388356",   # Estación Calle 19 wagon 3 (0_4/0_5 seam)
    "1020154765",  # Estación Av. Jiménez Calle 13 west (0_5/-1_5 seam)
    "1020154766",  # Estación Av. Jiménez Calle 13 east (0_5)
    "1474313913",  # Estación Av. Jiménez Caracas (-1_5/0_5 seam)
    "509715364",   # Estación San Diego wagon 1 (1_4)
    "1353050342",  # Estación San Diego wagon 2 (1_4)
    "1447025456",  # Estación Calle 26 wagon 1 (1_3)
    "558386291",   # Estación Calle 26 wagon 2 (1_3)
    "1387104972",  # Estación Centro Memoria wagon 1 (0_2)
    "1387104973",  # Estación Centro Memoria wagon 2 (0_2)
}
SKIP_STATION_RELS = {
    "19455447",    # Estación San Victorino (0_6)
    "20054597",    # Estación Las Aguas (1_5)
    "18583150",    # Estación Las Nieves (0_5)
    "20054932",    # Estación Calle 19 (0_5)
    "21411580",    # Estación Av. Jiménez Calle 13 (0_5)
    "20054568",    # Estación Av. Jiménez Caracas (-1_5/0_5)
    "18583152",    # Estación San Diego (1_4)
    "20048152",    # Estación Calle 26 (1_3)
    "20250999",    # Estación Calle 26 duplicate (1_3)
    "19135796",    # Estación Centro Memoria (0_2)
}

# Surveyed TransMilenio busway way IDs across all 9 tiles
TM_BUS_WAY_IDS = {
    # Eje Ambiental / Calle 13 (0_5 <-> 0_6 <-> 1_6 <-> 1_5)
    "242708697", "242708698", "242708699", "889995785", "979490575",
    "1550957954", "1222853446", "89118761", "509352039",
    "1090617086", "509352038", "404646506", "523847970",
    "532780094", "1550699761", "1550957299",
    "1550719024", "1550889023", "1551172896", "1551172897",
    "1511779708", "1511779709", "1511779710", "1511779711",
    "1511779713", "1511779714", "1511779715", "1511779716", "1511779717",
    "24524617",
    # Carrera 10 TransMilenio trunk (0_6 <-> 0_5 <-> 1_5 <-> 1_4 <-> 1_3)
    "395223896", "1511779712", "509352045", "509352046",
    "1551576557", "1511147897", "1511147898", "508879568", "508879569",
    "294376930", "294376932", "508879571", "508879573",
    # Avenida El Dorado / Calle 26 trunk (0_2 <-> 0_3 <-> 1_3 <-> 1_4)
    "143792767", "143792769", "532780096", "321399769", "1511147895",
    "532780098", "1511147888",
    # Avenida Caracas TransMilenio trunk (0_5, 1_3)
    "109198794", "1288172688", "1414802021", "1414802022",
    "1288172686", "1288172687", "231047964", "1299112290", "1299112291",
}


# ---------------------------------------------------------------------------
# Deterministic hash helpers
# ---------------------------------------------------------------------------
def stable_hash(key: str) -> float:
    h = hashlib.md5(key.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") / 0xFFFFFFFF


def pick_stable(key: str, options: list):
    return options[int(stable_hash(key) * len(options)) % len(options)]


# ---------------------------------------------------------------------------
# 2D Geometry & Polygon-with-Holes Triangulation
# ---------------------------------------------------------------------------
def poly_signed_area(pts: list[tuple[float, float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, z1 = pts[i]
        x2, z2 = pts[(i + 1) % n]
        a += x1 * z2 - x2 * z1
    return 0.5 * a


def clean_ring(pts: list[tuple[float, float]], eps: float = 0.05) -> list[tuple[float, float]]:
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < eps:
        pts = pts[:-1]
    out: list[tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= eps:
            out.append(p)
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < eps:
        out.pop()
    return out


def clip_polygon_rect(
    poly: list[tuple[float, float]], x0: float, z0: float, x1: float, z1: float
) -> list[tuple[float, float]]:
    if len(poly) < 3:
        return []

    def clip_edge(pts, inside_fn, intersect_fn):
        if not pts:
            return []
        res = []
        prev = pts[-1]
        prev_in = inside_fn(prev)
        for curr in pts:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    res.append(intersect_fn(prev, curr))
                res.append(curr)
            elif prev_in:
                res.append(intersect_fn(prev, curr))
            prev = curr
            prev_in = curr_in
        return res

    def ix_x(a, b, xv):
        dx = b[0] - a[0]
        t = 0.0 if abs(dx) < 1e-12 else (xv - a[0]) / dx
        return (xv, a[1] + t * (b[1] - a[1]))

    def ix_z(a, b, zv):
        dz = b[1] - a[1]
        t = 0.0 if abs(dz) < 1e-12 else (zv - a[1]) / dz
        return (a[0] + t * (b[0] - a[0]), zv)

    pts = poly
    pts = clip_edge(pts, lambda p: p[0] >= x0, lambda a, b: ix_x(a, b, x0))
    pts = clip_edge(pts, lambda p: p[0] <= x1, lambda a, b: ix_x(a, b, x1))
    pts = clip_edge(pts, lambda p: p[1] >= z0, lambda a, b: ix_z(a, b, z0))
    pts = clip_edge(pts, lambda p: p[1] <= z1, lambda a, b: ix_z(a, b, z1))
    return clean_ring(pts, 1e-4)


def clip_segment_rect(
    a: tuple[float, float], b: tuple[float, float], x0: float, z0: float, x1: float, z1: float
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    dx = b[0] - a[0]
    dz = b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dz, a[1] - z0), (dz, z1 - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    if t1 <= t0 + 1e-7:
        return None
    return (a[0] + t0 * dx, a[1] + t0 * dz), (a[0] + t1 * dx, a[1] + t1 * dz)


def point_in_poly_2d(p: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, z = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        if ((z1 > z) != (z2 > z)) and (x < (x2 - x1) * (z - z1) / (z2 - z1 + 1e-15) + x1):
            inside = not inside
    return inside


def point_in_tri_2d(p, a, b, c) -> bool:
    def sign(u, v, w):
        return (u[0] - w[0]) * (v[1] - w[1]) - (v[0] - w[0]) * (u[1] - w[1])

    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def triangulate_polygon(pts: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Ear-clipping triangulation returning triangles oriented for +Y upward normal."""
    ring = clean_ring(pts, 1e-3)
    if len(ring) < 3:
        return []
    area = poly_signed_area(ring)
    if abs(area) < 1e-4:
        return []
    if area > 0:
        ring = list(reversed(ring))
    verts = list(ring)
    tris = []
    guard = 0
    max_iters = len(verts) * len(verts) + 20
    while len(verts) > 3 and guard < max_iters:
        guard += 1
        n = len(verts)
        ear_found = False
        for i in range(n):
            a = verts[(i - 1) % n]
            b = verts[i]
            c = verts[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross >= -1e-9:
                continue
            inside = False
            for j in range(n):
                if j in ((i - 1) % n, i, (i + 1) % n):
                    continue
                if point_in_tri_2d(verts[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((a, b, c))
                verts.pop(i)
                ear_found = True
                break
        if not ear_found:
            for i in range(1, len(verts) - 1):
                tris.append((verts[0], verts[i], verts[i + 1]))
            return tris
    if len(verts) == 3:
        tris.append((verts[0], verts[1], verts[2]))
    return tris


def triangulate_polygon_with_holes(
    outer: list[tuple[float, float]], holes: list[list[tuple[float, float]]]
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Bridge-cut inner courtyard holes into outer ring, then ear-clip."""
    ring = clean_ring(outer, 1e-3)
    if len(ring) < 3:
        return []
    if poly_signed_area(ring) > 0:
        ring = list(reversed(ring))

    valid_holes = []
    for h in holes:
        hr = clean_ring(h, 1e-3)
        if len(hr) >= 3 and abs(poly_signed_area(hr)) >= 2.0:
            # Ensure hole has opposite winding (positive 2D area)
            if poly_signed_area(hr) < 0:
                hr = list(reversed(hr))
            # Check centroid lies inside outer ring
            hcx = sum(p[0] for p in hr) / len(hr)
            hcz = sum(p[1] for p in hr) / len(hr)
            if point_in_poly_2d((hcx, hcz), ring):
                valid_holes.append(hr)

    if not valid_holes:
        return triangulate_polygon(ring)

    # Sort holes by rightmost X descending so each bridge connects cleanly outward
    valid_holes.sort(key=lambda hr: max(p[0] for p in hr), reverse=True)
    merged = list(ring)
    for hr in valid_holes:
        # Pick rightmost vertex of hole
        hi = max(range(len(hr)), key=lambda i: hr[i][0])
        hp = hr[hi]
        # Connect to closest vertex on merged ring
        oi = min(range(len(merged)), key=lambda i: math.hypot(merged[i][0] - hp[0], merged[i][1] - hp[1]))
        # Splice hole via zero-width bridge
        rotated_hole = hr[hi:] + hr[:hi]
        merged = merged[: oi + 1] + rotated_hole + [hp, merged[oi]] + merged[oi + 1 :]

    # Ear-clipping without deduplicating the bridge vertices
    verts = list(merged)
    tris = []
    guard = 0
    max_iters = len(verts) * len(verts) + 40
    while len(verts) > 3 and guard < max_iters:
        guard += 1
        n = len(verts)
        ear_found = False
        for i in range(n):
            a = verts[(i - 1) % n]
            b = verts[i]
            c = verts[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross >= -1e-7:
                continue
            inside = False
            for j in range(n):
                if j in ((i - 1) % n, i, (i + 1) % n):
                    continue
                vj = verts[j]
                if vj == a or vj == b or vj == c:
                    continue
                if point_in_tri_2d(vj, a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((a, b, c))
                verts.pop(i)
                ear_found = True
                break
        if not ear_found:
            return triangulate_polygon(ring)  # safe fallback
    if len(verts) == 3:
        a, b, c = verts
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < -1e-7:
            tris.append((a, b, c))
    return tris


def offset_polyline(pts: list[tuple[float, float]], offset: float) -> list[tuple[float, float]]:
    n = len(pts)
    out = []
    for i in range(n):
        a = pts[max(0, i - 1)]
        b = pts[i]
        c = pts[min(n - 1, i + 1)]
        d1 = (b[0] - a[0], b[1] - a[1])
        d2 = (c[0] - b[0], c[1] - b[1])
        if i == 0:
            d1 = d2
        if i == n - 1:
            d2 = d1
        l1 = math.hypot(*d1) or 1.0
        l2 = math.hypot(*d2) or 1.0
        n1 = (-d1[1] / l1, d1[0] / l1)
        n2 = (-d2[1] / l2, d2[0] / l2)
        mx, mz = n1[0] + n2[0], n1[1] + n2[1]
        lm = math.hypot(mx, mz)
        if lm < 1e-6:
            mx, mz = n1
        else:
            mx, mz = mx / lm, mz / lm
        dot = max(0.55, mx * n1[0] + mz * n1[1])
        sc = min(1.8, 1.0 / dot)
        out.append((b[0] + mx * offset * sc, b[1] + mz * offset * sc))
    return out


# ---------------------------------------------------------------------------
# Spec-compliant GLB 2.0 writer (catalog materials only, no embedded textures)
# ---------------------------------------------------------------------------
class MeshBuilder:
    def __init__(self):
        self.buckets: dict[str, tuple[list[float], list[float], list[float], list[int]]] = {}

    def _bucket(self, mat: str):
        if mat not in self.buckets:
            self.buckets[mat] = ([], [], [], [])
        return self.buckets[mat]

    def add_tri(self, mat: str, p0, p1, p2, uv0=None, uv1=None, uv2=None, normal=None):
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-9:
            return
        if normal is None:
            nx, ny, nz = nx / nl, ny / nl, nz / nl
        else:
            nx, ny, nz = normal

        pos, nrm, uvs, idx = self._bucket(mat)
        base = len(pos) // 3
        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
            pos.extend((float(p[0]), float(p[1]), float(p[2])))
            nrm.extend((float(nx), float(ny), float(nz)))
            if uv is None:
                uvs.extend((float(p[0]), float(p[2])))
            else:
                uvs.extend((float(uv[0]), float(uv[1])))
        idx.extend((base, base + 1, base + 2))

    def add_quad(self, mat: str, p0, p1, p2, p3, uv0=None, uv1=None, uv2=None, uv3=None):
        self.add_tri(mat, p0, p1, p2, uv0, uv1, uv2)
        self.add_tri(mat, p0, p2, p3, uv0, uv2, uv3)

    def add_flat_poly(self, mat: str, ring_2d: list[tuple[float, float]], y: float, uv_scale: float = 1.0, holes=None):
        tris = triangulate_polygon_with_holes(ring_2d, holes) if holes else triangulate_polygon(ring_2d)
        for a, b, c in tris:
            self.add_tri(
                mat,
                (a[0], y, a[1]),
                (b[0], y, b[1]),
                (c[0], y, c[1]),
                (a[0] * uv_scale, a[1] * uv_scale),
                (b[0] * uv_scale, b[1] * uv_scale),
                (c[0] * uv_scale, c[1] * uv_scale),
                normal=(0.0, 1.0, 0.0),
            )

    def add_wall_seg(self, mat: str, a, b, y0: float, y1: float, flip: bool = False, u0: float = 0.0, v_base: float = 0.0):
        seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg_len < 1e-4 or y1 <= y0 + 1e-4:
            return
        v0, v1 = y0 - v_base, y1 - v_base
        u1 = u0 + seg_len
        p0, p1, p2, p3 = (a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])
        if flip:
            self.add_quad(mat, p1, p0, p3, p2, (u1, v0), (u0, v0), (u0, v1), (u1, v1))
        else:
            self.add_quad(mat, p0, p1, p2, p3, (u0, v0), (u1, v0), (u1, v1), (u0, v1))

    def triangle_count(self) -> int:
        return sum(len(b[3]) // 3 for b in self.buckets.values())

    def materials(self) -> list[str]:
        return sorted(k for k, v in self.buckets.items() if len(v[3]) > 0)

    def drape_dem(self, ox: float, oz: float):
        """Drape every vertex vertically onto the continuous Copernicus DEM & recompute triangle normals."""
        if DEM is None or not DEM.enabled:
            return
        for pos, nrm, uvs, idx in self.buckets.values():
            n_v = len(pos) // 3
            for i in range(n_v):
                pos[3 * i + 1] += elev_at(ox + pos[3 * i], oz + pos[3 * i + 2])
            # Recompute accurate sloped triangle normals
            for t in range(0, len(idx), 3):
                i0, i1, i2 = idx[t], idx[t + 1], idx[t + 2]
                x0, y0, z0 = pos[3 * i0], pos[3 * i0 + 1], pos[3 * i0 + 2]
                x1, y1, z1 = pos[3 * i1], pos[3 * i1 + 1], pos[3 * i1 + 2]
                x2, y2, z2 = pos[3 * i2], pos[3 * i2 + 1], pos[3 * i2 + 2]
                ux, uy, uz = x1 - x0, y1 - y0, z1 - z0
                vx, vy, vz = x2 - x0, y2 - y0, z2 - z0
                nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nl > 1e-9:
                    nx, ny, nz = nx / nl, ny / nl, nz / nl
                    for ii in (i0, i1, i2):
                        nrm[3 * ii] = nx
                        nrm[3 * ii + 1] = ny
                        nrm[3 * ii + 2] = nz

    def write_glb(self, path: Path, mat_colors: dict[str, list[float]]) -> tuple[list[str], int]:
        mats = self.materials()
        if not mats:
            return [], 0

        bin_chunks = bytearray()
        buffer_views = []
        accessors = []
        primitives = []
        gltf_materials = []

        def pad4():
            rem = len(bin_chunks) % 4
            if rem:
                bin_chunks.extend(b"\x00" * (4 - rem))

        def add_view(raw: bytes, target: int) -> int:
            pad4()
            offset = len(bin_chunks)
            bin_chunks.extend(raw)
            vid = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
            return vid

        for mi, mat_name in enumerate(mats):
            pos, nrm, uvs, idx = self.buckets[mat_name]
            n_verts = len(pos) // 3
            n_idx = len(idx)
            col = mat_colors.get(mat_name, [0.75, 0.75, 0.75, 1.0])
            mat_def = {
                "name": mat_name,
                "pbrMetallicRoughness": {"baseColorFactor": col, "metallicFactor": 0.0, "roughnessFactor": 0.88},
            }
            if col[3] < 0.99:
                mat_def["alphaMode"] = "BLEND"
            gltf_materials.append(mat_def)

            xs, ys, zs = pos[0::3], pos[1::3], pos[2::3]
            v_pos = add_view(struct.pack(f"<{len(pos)}f", *pos), 34962)
            a_pos = len(accessors)
            accessors.append(
                {
                    "bufferView": v_pos,
                    "componentType": 5126,
                    "count": n_verts,
                    "type": "VEC3",
                    "min": [min(xs), min(ys), min(zs)],
                    "max": [max(xs), max(ys), max(zs)],
                }
            )
            v_nrm = add_view(struct.pack(f"<{len(nrm)}f", *nrm), 34962)
            a_nrm = len(accessors)
            accessors.append({"bufferView": v_nrm, "componentType": 5126, "count": n_verts, "type": "VEC3"})

            v_uv = add_view(struct.pack(f"<{len(uvs)}f", *uvs), 34962)
            a_uv = len(accessors)
            accessors.append({"bufferView": v_uv, "componentType": 5126, "count": n_verts, "type": "VEC2"})

            if n_verts <= 65535:
                v_idx = add_view(struct.pack(f"<{n_idx}H", *idx), 34963)
                comp_type = 5123
            else:
                v_idx = add_view(struct.pack(f"<{n_idx}I", *idx), 34963)
                comp_type = 5125
            a_idx = len(accessors)
            accessors.append({"bufferView": v_idx, "componentType": comp_type, "count": n_idx, "type": "SCALAR"})

            primitives.append(
                {
                    "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv},
                    "indices": a_idx,
                    "material": mi,
                    "mode": 4,
                }
            )

        pad4()
        gltf = {
            "asset": {"version": "2.0", "generator": "bogota-candelaria-multitile-builder"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": path.stem, "mesh": 0}],
            "meshes": [{"name": path.stem, "primitives": primitives}],
            "materials": gltf_materials,
            "bufferViews": buffer_views,
            "accessors": accessors,
            "buffers": [{"byteLength": len(bin_chunks)}],
        }
        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        json_bytes += b" " * ((4 - (len(json_bytes) % 4)) % 4)
        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
        with path.open("wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total_len))
            f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)
            f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
            f.write(bin_chunks)
        return mats, self.triangle_count()


def srgb_hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> list[float]:
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    to_lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return [round(to_lin(r), 4), round(to_lin(g), 4), round(to_lin(b), 4), round(alpha, 3)]


def build_material_preview_colors() -> dict[str, list[float]]:
    return {
        "road.asphalt": srgb_hex_to_linear_rgba("#46484C"),
        "road.trunk": srgb_hex_to_linear_rgba("#5A5D62"),
        "road.busway": srgb_hex_to_linear_rgba("#9E988C"),
        "road.curb": srgb_hex_to_linear_rgba("#B4B1A9"),
        "road.separator": srgb_hex_to_linear_rgba("#B9B6AE"),
        "road.marking": srgb_hex_to_linear_rgba("#D6D4CC", 0.78),
        "road.tactile": srgb_hex_to_linear_rgba("#B9A56A"),
        "bridge.deck": srgb_hex_to_linear_rgba("#B5B2AA"),
        "bridge.footdeck": srgb_hex_to_linear_rgba("#DCDCD8"),
        "ground.pavement": srgb_hex_to_linear_rgba("#9C9A94"),
        "ground.sidewalk": srgb_hex_to_linear_rgba("#C2BFB8"),
        "ground.brickPavers": srgb_hex_to_linear_rgba("#A9603F"),
        "ground.grass": srgb_hex_to_linear_rgba("#5D8247"),
        "ground.dirt": srgb_hex_to_linear_rgba("#7C6D55"),
        "barrier.iron": srgb_hex_to_linear_rgba("#343A3E"),
        "building.brick": srgb_hex_to_linear_rgba("#B56C4D"),
        "building.concrete": srgb_hex_to_linear_rgba("#DDD7C9"),
        "building.house": srgb_hex_to_linear_rgba("#E4D8C3"),
        "building.university": srgb_hex_to_linear_rgba("#C89D72"),
        "building.sandstone": srgb_hex_to_linear_rgba("#E5D4B8"),
        "building.roof": srgb_hex_to_linear_rgba("#7E7D78"),
        "station.floor": srgb_hex_to_linear_rgba("#5D6064"),
        "station.louvre": srgb_hex_to_linear_rgba("#92969A"),
        "station.steel": srgb_hex_to_linear_rgba("#9A9FA4"),
        "station.yellow": srgb_hex_to_linear_rgba("#D9A400"),
        "station.red": srgb_hex_to_linear_rgba("#C4161C"),
        "station.glass": srgb_hex_to_linear_rgba("#BFD6DC", 0.25),
    }


# ---------------------------------------------------------------------------
# Architectural primitives clipped cleanly into 80x80m render cells
# ---------------------------------------------------------------------------
def add_box_clipped(cell_builders, mat: str, cx_p: float, cz_p: float, hx: float, hz: float, y0: float, y1: float, yaw: float = 0.0):
    corners = [(-hx, -hz), (-hx, hz), (hx, hz), (hx, -hz)]
    cy, sy = math.cos(yaw), math.sin(yaw)
    ring = [(cx_p + x * cy + z * sy, cz_p - x * sy + z * cy) for x, z in corners]
    xs, zs = [p[0] for p in ring], [p[1] for p in ring]
    cx0, cx1 = max(0, int(math.floor(min(xs) / CELL_SIZE))), min(7, int(math.floor(max(xs) / CELL_SIZE)))
    cz0, cz1 = max(0, int(math.floor(min(zs) / CELL_SIZE))), min(7, int(math.floor(max(zs) / CELL_SIZE)))
    if poly_signed_area(ring) > 0:
        ring = list(reversed(ring))
    for cx in range(cx0, cx1 + 1):
        for cz in range(cz0, cz1 + 1):
            rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
            rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
            clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
            if len(clipped) < 3:
                continue
            mb = cell_builders[(cx, cz)]
            for i in range(len(ring)):
                seg = clip_segment_rect(ring[i], ring[(i + 1) % len(ring)], rx0, rz0, rx1, rz1)
                if seg is not None:
                    mb.add_wall_seg(mat, seg[0], seg[1], y0, y1)
            mb.add_flat_poly(mat, clipped, y1)


def add_cylinder_clipped(cell_builders, mat: str, cx_p: float, cz_p: float, radius: float, y0: float, y1: float, segments: int = 12):
    cell_x = int(math.floor(cx_p / CELL_SIZE))
    cell_z = int(math.floor(cz_p / CELL_SIZE))
    if not (0 <= cell_x < 8 and 0 <= cell_z < 8):
        return
    rx0, rz0 = cell_x * CELL_SIZE + CLIP_EPS, cell_z * CELL_SIZE + CLIP_EPS
    rx1, rz1 = (cell_x + 1) * CELL_SIZE - CLIP_EPS, (cell_z + 1) * CELL_SIZE - CLIP_EPS
    if not (rx0 <= cx_p - radius and cx_p + radius <= rx1 and rz0 <= cz_p - radius and cz_p + radius <= rz1):
        return
    ring = [(cx_p + radius * math.cos(-2.0 * math.pi * s / segments), cz_p + radius * math.sin(-2.0 * math.pi * s / segments)) for s in range(segments)]
    mb = cell_builders[(cell_x, cell_z)]
    for i in range(segments):
        mb.add_wall_seg(mat, ring[i], ring[(i + 1) % segments], y0, y1)
    mb.add_flat_poly(mat, ring, y1)


def add_dome_clipped(cell_builders, mat: str, cx_p: float, cz_p: float, radius: float, y0: float, y1: float, segments: int = 12):
    cell_x = int(math.floor(cx_p / CELL_SIZE))
    cell_z = int(math.floor(cz_p / CELL_SIZE))
    if not (0 <= cell_x < 8 and 0 <= cell_z < 8):
        return
    rx0, rz0 = cell_x * CELL_SIZE + CLIP_EPS, cell_z * CELL_SIZE + CLIP_EPS
    rx1, rz1 = (cell_x + 1) * CELL_SIZE - CLIP_EPS, (cell_z + 1) * CELL_SIZE - CLIP_EPS
    if not (rx0 <= cx_p - radius and cx_p + radius <= rx1 and rz0 <= cz_p - radius and cz_p + radius <= rz1):
        return
    mb = cell_builders[(cell_x, cell_z)]
    rings = [0.0, 0.45, 0.82]
    h = y1 - y0
    for r_idx in range(len(rings) - 1):
        f0, f1 = rings[r_idx], rings[r_idx + 1]
        rad0, rad1 = radius * math.cos(f0 * math.pi * 0.5), radius * math.cos(f1 * math.pi * 0.5)
        yy0, yy1 = y0 + h * math.sin(f0 * math.pi * 0.5), y0 + h * math.sin(f1 * math.pi * 0.5)
        for s in range(segments):
            th0 = -2.0 * math.pi * s / segments
            th1 = -2.0 * math.pi * ((s + 1) % segments) / segments
            mb.add_quad(
                mat,
                (cx_p + rad0 * math.cos(th0), yy0, cz_p + rad0 * math.sin(th0)),
                (cx_p + rad0 * math.cos(th1), yy0, cz_p + rad0 * math.sin(th1)),
                (cx_p + rad1 * math.cos(th1), yy1, cz_p + rad1 * math.sin(th1)),
                (cx_p + rad1 * math.cos(th0), yy1, cz_p + rad1 * math.sin(th0)),
            )
    rad_last = radius * math.cos(rings[-1] * math.pi * 0.5)
    yy_last = y0 + h * math.sin(rings[-1] * math.pi * 0.5)
    apex = (cx_p, y1, cz_p)
    for s in range(segments):
        th0 = -2.0 * math.pi * s / segments
        th1 = -2.0 * math.pi * ((s + 1) % segments) / segments
        mb.add_tri(
            mat,
            (cx_p + rad_last * math.cos(th0), yy_last, cz_p + rad_last * math.sin(th0)),
            (cx_p + rad_last * math.cos(th1), yy_last, cz_p + rad_last * math.sin(th1)),
            apex,
        )


def add_templete(cell_builders, cx, cz, ground, foundation):
    """The IDPC survey records a 7.88 m stone rotunda, eight columns and a 13.26 m crest."""
    stone = 'building.sandstone'
    bronze = 'barrier.iron'
    mesh = cell_builders[int(cx // CELL_SIZE), int(cz // CELL_SIZE)]

    def cylinder(x, z, radius, bottom, top, material, segments):
        add_cylinder_clipped(cell_builders, material, x, z, radius, ground + bottom, ground + top, segments)

    def turned_stone(x, z, profile, segments, *, underside=False):
        def ring(y, radius):
            return [(x + radius * math.cos(angle), ground + y, z + radius * math.sin(angle))
                    for angle in (-math.tau * i / segments for i in range(segments))]

        circles = [ring(y, radius) for y, radius in profile]
        mean_radius = max(radius for _, radius in profile)
        spacing = math.tau * mean_radius / segments
        for (lower_y, _), (upper_y, _), lower, upper in zip(profile, profile[1:], circles, circles[1:]):
            for i in range(segments):
                j = (i + 1) % segments
                left, right = i * spacing, (i + 1) * spacing
                mesh.add_quad(stone, lower[i], lower[j], upper[j], upper[i],
                              (left, lower_y), (right, lower_y), (right, upper_y), (left, upper_y))
        base, top = circles[0], circles[-1]
        if underside:
            centre = (x, base[0][1], z)
            for i, point in enumerate(base):
                mesh.add_tri(stone, centre, base[(i + 1) % segments], point)
        if profile[-1][1] > 0.:
            mesh.add_flat_poly(stone, [(px, pz) for px, _, pz in top], top[0][1])

    base = [(foundation - ground, 3.85), (.08, 3.94), (.18, 3.94), (.24, 3.82), (.35, 3.66)]
    for level in range(5):
        low = .35 + .53 * level
        base.extend(((low + .024, 3.71), (low + .506, 3.71), (low + .53, 3.66)))
    base.extend(((3.06, 3.77), (3.14, 3.77), (3.18, 3.94), (3.30, 3.94), (3.38, 3.81), (3.48, 3.81)))
    turned_stone(cx, cz, base, 64)

    # The west-facing metal opening and jambs follow the photographed entrance.
    add_box_clipped(cell_builders, bronze, cx - 3.70, cz, .035, .56, ground + .30, ground + 2.48)
    for jamb in (cz - .64, cz + .64):
        add_box_clipped(cell_builders, stone, cx - 3.67, jamb, .10, .09, ground + .27, ground + 2.55)
    add_box_clipped(cell_builders, stone, cx - 3.67, cz, .11, .77, ground + 2.48, ground + 2.66)
    for bar in range(-4, 5):
        add_box_clipped(cell_builders, 'station.steel', cx - 3.74, cz + bar * .112, .014, .012,
                        ground + .345, ground + 2.44)

    for i in range(8):
        angle = math.tau * (i + .5) / 8.
        x, z = cx + 3.16 * math.cos(angle), cz + 3.16 * math.sin(angle)
        add_box_clipped(cell_builders, stone, x, z, .425, .425, ground + 3.48, ground + 3.64, -angle)
        turned_stone(x, z, [(3.64, .365), (3.76, .365), (3.82, .315), (5.02, .309), (6.35, .29),
                            (7.62, .275), (7.67, .32), (7.74, .32), (7.81, .38), (7.87, .38)], 20)
        add_box_clipped(cell_builders, stone, x, z, .405, .405, ground + 7.87, ground + 8.00, -angle)

    cap = [(8., 3.61), (8.26, 3.61), (8.3, 3.76), (8.39, 3.76), (8.45, 3.67),
           (8.90, 3.67), (8.94, 3.84), (9.02, 3.84), (9.06, 3.94), (9.18, 3.94), (9.27, 3.70)]
    cap.extend((9.29 + 3.34 * math.sin(phi), 3.65 * math.cos(phi))
               for phi in (math.pi * i / 24 for i in range(12)))
    cap.append((12.63, 0.))
    turned_stone(cx, cz, cap, 64, underside=True)

    # The bronze figure and its pedestal use the recorded 2.10 m and 0.76 m heights.
    add_box_clipped(cell_builders, stone, cx, cz, .535, .54, ground + 3.48, ground + 4.24)
    add_box_clipped(cell_builders, bronze, cx, cz, .325, .35, ground + 4.24, ground + 4.33)
    for shift in (-.13, .13):
        cylinder(cx + shift * .20, cz + shift, .103, 4.33, 5.37, bronze, 12)
    cylinder(cx, cz, .219, 5.34, 6.12, bronze, 18)
    cylinder(cx - .036, cz, .19, 6.10, 6.43, bronze, 16)
    cylinder(cx, cz + .278, .08, 5.11, 6.03, bronze, 12)
    add_box_clipped(cell_builders, bronze, cx - .17, cz - .19, .21, .075, ground + 5.87, ground + 6.02, -.3)

    cylinder(cx, cz, .11, 12.61, 12.97, bronze, 12)
    for side in (-1., 1.):
        root = (cx, ground + 12.94, cz)
        apex = (cx - .16, ground + 13.26, cz + side * .62)
        middle = (cx + .12, ground + 13.08, cz + side * .37)
        tail = (cx + .18, ground + 12.90, cz + side * .13)
        for a, b in ((apex, middle), (middle, tail)):
            mesh.add_tri(bronze, root, a, b)


def templete_colliders(tile, cx, cz, ground):
    def cylinder(suffix, x, z, radius, bottom, top):
        outline = [[round(x + radius * math.cos(angle), 3), round(z + radius * math.sin(angle), 3)]
                   for angle in (math.tau * i / 24 for i in range(24))]
        return {'id': f'col-{tile}-bldg-w58868750{suffix}', 'feature': 'osm-w58868750', 'kind': 'building',
                'localCenter': [round(x, 2), round(ground + (bottom + top) / 2., 2), round(z, 2)],
                'halfExtents': [radius, round((top - bottom) / 2., 3), radius],
                'rotationYXZ': [0., 0., 0.], 'footprintParts': [outline]}

    pieces = [cylinder('', cx, cz, 3.70, -.18, 3.48)]
    for i in range(8):
        angle = math.tau * (i + .5) / 8.
        x, z = cx + 3.16 * math.cos(angle), cz + 3.16 * math.sin(angle)
        pieces.append(cylinder(f'-column{i + 1}', x, z, .275, 3.48, 8.00))
    return pieces


def add_tree_clipped(cell_builders, tx: float, tz: float, height: float, seed_key: str, base_y: float = GROUND_Y):
    """Add a lean, organic multi-lobe Bogotá urban tree strictly inside its 80x80m cell."""
    cell_x = int(math.floor(tx / CELL_SIZE))
    cell_z = int(math.floor(tz / CELL_SIZE))
    if not (0 <= cell_x < 8 and 0 <= cell_z < 8):
        return
    rx0, rz0 = cell_x * CELL_SIZE + CLIP_EPS, cell_z * CELL_SIZE + CLIP_EPS
    rx1, rz1 = (cell_x + 1) * CELL_SIZE - CLIP_EPS, (cell_z + 1) * CELL_SIZE - CLIP_EPS
    crown_r = max(1.6, min(4.2, height * 0.28))
    margin = crown_r * 1.45
    if not (rx0 + margin <= tx <= rx1 - margin and rz0 + margin <= tz <= rz1 - margin):
        return
    mb = cell_builders[(cell_x, cell_z)]
    # 5-sided tapered trunk anchored slightly below grade so it never floats on slopes
    r_bot = max(0.14, height * 0.022)
    r_top = r_bot * 0.62
    trunk_h = height * 0.56
    segs = 5
    b_ring = [(tx + r_bot * math.cos(-2.0 * math.pi * s / segs), tz + r_bot * math.sin(-2.0 * math.pi * s / segs)) for s in range(segs)]
    t_ring = [(tx + r_top * math.cos(-2.0 * math.pi * s / segs), tz + r_top * math.sin(-2.0 * math.pi * s / segs)) for s in range(segs)]
    for s in range(segs):
        ns = (s + 1) % segs
        mb.add_quad(
            "ground.dirt",
            (b_ring[s][0], base_y - 0.3, b_ring[s][1]),
            (b_ring[ns][0], base_y - 0.3, b_ring[ns][1]),
            (t_ring[ns][0], base_y + trunk_h, t_ring[ns][1]),
            (t_ring[s][0], base_y + trunk_h, t_ring[s][1]),
        )

    # 3 organic rounded 10-sided 4-ring foliage clouds (buttery smooth silhouette even right underneath!)
    def add_puff(px: float, py: float, pz: float, rad_xz: float, rad_y: float, rot: float):
        cs = 10
        lat_rings = [(-0.72, 0.54), (-0.26, 0.95), (0.26, 0.94), (0.70, 0.55)]
        rings_pts = []
        for fy, fr in lat_rings:
            yy = py + rad_y * fy
            rr_l = rad_xz * fr
            rings_pts.append([(px + rr_l * math.cos(rot - 2.0 * math.pi * s / cs), yy, pz + rr_l * math.sin(rot - 2.0 * math.pi * s / cs)) for s in range(cs)])
        for ri in range(len(rings_pts) - 1):
            r0, r1 = rings_pts[ri], rings_pts[ri + 1]
            for s in range(cs):
                ns = (s + 1) % cs
                mb.add_quad("ground.grass", r0[s], r0[ns], r1[ns], r1[s])
        top = (px, py + rad_y, pz)
        bot = (px, py - rad_y * 0.92, pz)
        for s in range(cs):
            ns = (s + 1) % cs
            mb.add_tri("ground.grass", rings_pts[-1][s], rings_pts[-1][ns], top)
            mb.add_tri("ground.grass", rings_pts[0][ns], rings_pts[0][s], bot)

    h0 = stable_hash(seed_key + "_a") * 6.283
    add_puff(tx, base_y + height * 0.75, tz, crown_r, crown_r * 0.80, h0)
    for k in range(2):
        ang = h0 + k * 2.4 + stable_hash(f"{seed_key}_{k}") * 1.1
        off = crown_r * 0.45
        rr = crown_r * (0.72 + 0.14 * stable_hash(f"{seed_key}_r{k}"))
        py = base_y + height * (0.58 + 0.15 * k)
        add_puff(tx + math.cos(ang) * off, py, tz + math.sin(ang) * off, rr, rr * 0.76, ang)


def add_clipped_bridge_face(bridge_cells, material, corners, *, two_sided=False):
    """Clip the face in plan, interpolating elevation along each cut edge."""
    x0 = max(0, math.floor(min(p[0] for p in corners) / CELL_SIZE))
    x1 = min(7, math.floor(max(p[0] for p in corners) / CELL_SIZE))
    z0 = max(0, math.floor(min(p[2] for p in corners) / CELL_SIZE))
    z1 = min(7, math.floor(max(p[2] for p in corners) / CELL_SIZE))
    for cx in range(x0, x1 + 1):
        for cz in range(z0, z1 + 1):
            polygon = corners
            for axis, boundary, direction in (
                (0, cx * CELL_SIZE, 1), (0, (cx + 1) * CELL_SIZE, -1),
                (2, cz * CELL_SIZE, 1), (2, (cz + 1) * CELL_SIZE, -1),
            ):
                if not polygon:
                    break
                clipped = []
                for a, b in zip(polygon[-1:] + polygon[:-1], polygon):
                    a_in = (a[axis] - boundary) * direction >= 0
                    b_in = (b[axis] - boundary) * direction >= 0
                    if a_in != b_in:
                        t = (boundary - a[axis]) / (b[axis] - a[axis])
                        point = [v + (w - v) * t for v, w in zip(a, b)]
                        point[axis] = boundary
                        clipped.append(tuple(point))
                    if b_in:
                        clipped.append(b)
                polygon = clipped
            mesh = bridge_cells[(cx, cz)]
            for a, b in zip(polygon[1:], polygon[2:]):
                mesh.add_tri(material, polygon[0], a, b)
                if two_sided:
                    mesh.add_tri(material, polygon[0], b, a)


def add_sloped_bridge_ramp(bridge_cells, p_top, p_bot, half_w, y_top, y_bot, *, footbridge):
    run_x, run_z = p_bot[0] - p_top[0], p_bot[1] - p_top[1]
    length = math.hypot(run_x, run_z)
    if length < (1.0 if footbridge else 2.0):
        return
    offset_x, offset_z = -run_z * half_w / length, run_x * half_w / length
    steps = math.ceil(length / (2.5 if footbridge else 4.5))

    def edges(t):
        x, z = p_top[0] + run_x * t, p_top[1] + run_z * t
        y = y_top + (y_bot - y_top) * t
        return (x + offset_x, y, z + offset_z), (x - offset_x, y, z - offset_z)

    thickness = .18 if footbridge else .34
    deck_material = "bridge.footdeck" if footbridge else "bridge.deck"
    side_material = "station.steel" if footbridge else "road.separator"
    for k in range(steps):
        al, ar = edges(k / steps)
        bl, br = edges((k + 1) / steps)
        deck = [al, bl, br, ar]
        add_clipped_bridge_face(bridge_cells, deck_material, deck)
        soffit = [(x, y - thickness, z) for x, y, z in reversed(deck)]
        add_clipped_bridge_face(bridge_cells, side_material, soffit)
        for a, b in ((al, bl), (ar, br)):
            wall_bands = (
                (side_material, a[1] - thickness, b[1] - thickness, a[1] + .14, b[1] + .14),
                ("station.yellow", a[1] + .86, b[1] + .86, a[1] + 1.02, b[1] + 1.02),
                (side_material, a[1] + 1.06, b[1] + 1.06, a[1] + 1.18, b[1] + 1.18),
            ) if footbridge else (
                (side_material, GROUND_Y, GROUND_Y, a[1], b[1]),
                ("road.curb", a[1], b[1], a[1] + .92, b[1] + .92),
            )
            for material, floor_a, floor_b, top_a, top_b in wall_bands:
                face = [(a[0], floor_a, a[2]), (b[0], floor_b, b[2]),
                        (b[0], top_b, b[2]), (a[0], top_a, a[2])]
                add_clipped_bridge_face(bridge_cells, material, face, two_sided=True)


def dist_point_to_polyline(px: float, pz: float, pts: list[tuple[float, float]]) -> float:
    best = 1e9
    for a, b in zip(pts, pts[1:]):
        dx, dz = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dz * dz
        t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - a[0]) * dx + (pz - a[1]) * dz) / l2))
        d = math.hypot(px - (a[0] + dx * t), pz - (a[1] + dz * t))
        if d < best:
            best = d
    return best


def add_bridge_structure(bridge_cells, pts, is_footbridge: bool, half_w: float, deck_y: float, seed_key: str, free_start: bool = False, free_end: bool = False, in_building_fn=None, profile=None, pier_keepout=None):
    """Build real elevated Bogotá footbridges (yellow handrails, X-lattice, ramps & piers) and highway viaducts (hammerhead T-piers, Jersey parapets & retaining-wall ramps)."""
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.25:
            clean.append(p)
    if len(clean) < 2:
        return
    clean = resample_polyline(clean, 8.0 if profile else 16.0)
    if profile:
        destination = bridge_cells
        bridge_cells = defaultdict(MeshBuilder)
    # Small deterministic per-way vertical offset prevents coplanar z-fighting at T-junction bridge crossings!
    deck_y = deck_y + stable_hash("bj_" + seed_key) * 0.03
    deck_mat = "bridge.footdeck" if is_footbridge else "bridge.deck"
    add_clipped_ribbon(bridge_cells, deck_mat, clean, half_w, deck_y)
    if not is_footbridge:
        # Box-girder soffit & dashed lane markings on highway overpass deck
        soffit_width = half_w if profile else max(1.0, half_w - 0.35)
        add_clipped_ribbon(bridge_cells, "road.separator", clean, soffit_width, deck_y - 0.72)
        for offset in (-1.75, 1.75) if profile else (0.,):
            marking_path = offset_polyline(clean, offset) if offset else clean
            add_dashed_markings(bridge_cells, marking_path, y=deck_y + 0.02, dash_len=3.5, gap_len=7.0)

    # Side vertical deck fascia, Jersey parapets, yellow handrails, and footbridge X-lattice!
    for sg in (1.0, -1.0):
        edge = offset_polyline(clean, sg * half_w)
        rail_pts = offset_polyline(clean, sg * (half_w - 0.11))
        for i in range(len(edge) - 1):
            a, b = edge[i], edge[i + 1]
            ra, rb = rail_pts[i], rail_pts[i + 1]
            sx0, sx1 = max(0, int(math.floor(min(a[0], b[0]) / CELL_SIZE))), min(7, int(math.floor(max(a[0], b[0]) / CELL_SIZE)))
            sz0, sz1 = max(0, int(math.floor(min(a[1], b[1]) / CELL_SIZE))), min(7, int(math.floor(max(a[1], b[1]) / CELL_SIZE)))
            for cx in range(sx0, sx1 + 1):
                for cz in range(sz0, sz1 + 1):
                    rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                    rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                    seg = clip_segment_rect(a, b, rx0, rz0, rx1, rz1)
                    if seg is not None:
                        mb = bridge_cells[(cx, cz)]
                        if is_footbridge:
                            mb.add_wall_seg("station.steel", seg[0], seg[1], deck_y - 0.38, deck_y + 0.14)
                            mb.add_wall_seg("station.steel", seg[0], seg[1], deck_y - 0.38, deck_y + 0.14, flip=True)
                            mb.add_wall_seg("road.curb", seg[0], seg[1], deck_y + 1.08, deck_y + 1.19)
                            mb.add_wall_seg("road.curb", seg[0], seg[1], deck_y + 1.08, deck_y + 1.19, flip=True)
                            mb.add_wall_seg("station.steel", seg[0], seg[1], deck_y + 0.36, deck_y + 0.44)
                            mb.add_wall_seg("station.steel", seg[0], seg[1], deck_y + 0.36, deck_y + 0.44, flip=True)
                            # Diagonal X-lattice railing bars strictly BELOW the yellow handrail (0.16..0.80m)!
                            sl = math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
                            nb_x = max(1, int(round(sl / 2.2)))
                            for xi in range(nb_x):
                                t0, t1 = xi / nb_x, (xi + 1) / nb_x
                                p0 = (seg[0][0] + (seg[1][0] - seg[0][0]) * t0, seg[0][1] + (seg[1][1] - seg[0][1]) * t0)
                                p1 = (seg[0][0] + (seg[1][0] - seg[0][0]) * t1, seg[0][1] + (seg[1][1] - seg[0][1]) * t1)
                                lo_y, hi_y = deck_y + 0.16, deck_y + 0.78
                                mb.add_quad("station.steel", (p0[0], lo_y, p0[1]), (p1[0], hi_y, p1[1]), (p1[0], hi_y + 0.04, p1[1]), (p0[0], lo_y + 0.04, p0[1]))
                                mb.add_quad("station.steel", (p1[0], hi_y, p1[1]), (p0[0], lo_y, p0[1]), (p0[0], lo_y + 0.04, p0[1]), (p1[0], hi_y + 0.04, p1[1]))
                                mb.add_quad("station.steel", (p0[0], hi_y, p0[1]), (p1[0], lo_y, p1[1]), (p1[0], lo_y + 0.04, p1[1]), (p0[0], hi_y + 0.04, p0[1]))
                                mb.add_quad("station.steel", (p1[0], lo_y, p1[1]), (p0[0], hi_y, p0[1]), (p0[0], hi_y + 0.04, p0[1]), (p1[0], lo_y + 0.04, p1[1]))
                        else:
                            # Heavy highway concrete box-girder fascia + tapered New Jersey barrier parapet (+0.95m)
                            mb.add_wall_seg("road.separator", seg[0], seg[1], deck_y - 0.78, deck_y + 0.02)
                            mb.add_wall_seg("road.separator", seg[0], seg[1], deck_y - 0.78, deck_y + 0.02, flip=True)
                            mb.add_wall_seg("road.curb", seg[0], seg[1], deck_y + 0.02, deck_y + 0.95)
                            mb.add_wall_seg("road.curb", seg[0], seg[1], deck_y + 0.02, deck_y + 0.95, flip=True)
                    if is_footbridge:
                        rseg = clip_segment_rect(ra, rb, rx0, rz0, rx1, rz1)
                        if rseg is not None:
                            mb = bridge_cells[(cx, cz)]
                            mb.add_wall_seg("station.yellow", rseg[0], rseg[1], deck_y + 0.86, deck_y + 1.00)
                            mb.add_wall_seg("station.yellow", rseg[0], rseg[1], deck_y + 0.86, deck_y + 1.00, flip=True)
        if not is_footbridge:
            # Top flat concrete cap of highway Jersey parapet (0.28m wide)
            add_clipped_ribbon(bridge_cells, "road.curb", clean, 0.16, deck_y + 0.95, center_offset=sg * (half_w - 0.08))

    # Support piers along span (with concrete hammerhead T-pier caps on highway viaducts!)
    total_len = sum(math.hypot(clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1]) for i in range(len(clean) - 1))
    pier_step = 18.0 if is_footbridge else 22.0
    pier_r = 0.36 if is_footbridge else 0.72
    if total_len >= 10.0:
        acc = 0.0
        next_p = min(total_len * 0.5, 9.0 if is_footbridge else 11.0)
        for i in range(len(clean) - 1):
            a, b = clean[i], clean[i + 1]
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            if d < 0.1:
                continue
            ux, uz = (b[0] - a[0]) / d, (b[1] - a[1]) / d
            nx, nz = -uz, ux
            byaw = math.atan2(ux, uz)
            while next_p <= acc + d and next_p <= total_len - 3.5:
                t = (next_p - acc) / d
                px, pz = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                if (profile and profile(px, pz) < 2.8) or (pier_keepout and pier_keepout(px, pz)):
                    next_p += pier_step
                    continue
                if is_footbridge:
                    add_cylinder_clipped(bridge_cells, "road.separator", px, pz, pier_r, GROUND_Y, deck_y - 0.35, segments=8)
                    add_box_clipped(bridge_cells, "road.curb", px, pz, half_w * 0.9, 0.45, deck_y - 0.65, deck_y - 0.32, yaw=byaw)
                else:
                    # Concrete hammerhead pier cap beam + twin columns (or wide central column)
                    cap_hw = max(2.2, half_w * 0.88)
                    add_box_clipped(bridge_cells, "road.curb", px, pz, cap_hw, 0.90, deck_y - 1.55, deck_y - 0.68, yaw=byaw)
                    if half_w >= 4.5:
                        for s_col in (-0.52, 0.52):
                            add_cylinder_clipped(bridge_cells, "road.separator", px + nx * half_w * s_col, pz + nz * half_w * s_col, pier_r, GROUND_Y, deck_y - 1.50, segments=10)
                    else:
                        add_cylinder_clipped(bridge_cells, "road.separator", px, pz, pier_r, GROUND_Y, deck_y - 1.50, segments=10)
                next_p += pier_step
            acc += d

    # Footbridge railing posts + sloped ground ramps at free ends
    if is_footbridge:
        for sg in (1.0, -1.0):
            edge = offset_polyline(clean, sg * (half_w - 0.04))
            acc = 0.0
            next_post = 1.5
            for i in range(len(edge) - 1):
                a, b = edge[i], edge[i + 1]
                d = math.hypot(b[0] - a[0], b[1] - a[1])
                if d < 0.1:
                    continue
                while next_post <= acc + d:
                    t = (next_post - acc) / d
                    px, pz = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                    add_box_clipped(bridge_cells, "station.steel", px, pz, 0.06, 0.06, deck_y, deck_y + 1.16)
                    next_post += 3.5
                acc += d
        def fit_ramp_len(p0, ux_r, uz_r, max_len: float) -> float:
            if in_building_fn is None:
                return max_len
            for step_l in (max_len, max_len * 0.72, max_len * 0.50):
                blocked = False
                for frac in (0.35, 0.65, 0.90, 1.05):
                    if in_building_fn(p0[0] + ux_r * step_l * frac, p0[1] + uz_r * step_l * frac):
                        blocked = True
                        break
                if not blocked:
                    return step_l
            return 0.0

        ramp_len = 14.0
        if free_start:
            dx, dz = clean[0][0] - clean[1][0], clean[0][1] - clean[1][1]
            L = math.hypot(dx, dz) or 1.0
            rl = fit_ramp_len(clean[0], dx / L, dz / L, ramp_len)
            if rl >= 5.0:
                p_bot = (clean[0][0] + dx / L * rl, clean[0][1] + dz / L * rl)
                add_sloped_bridge_ramp(bridge_cells, clean[0], p_bot, half_w, deck_y, PED_Y, footbridge=True)
            add_cylinder_clipped(bridge_cells, "road.separator", clean[0][0], clean[0][1], pier_r, GROUND_Y, deck_y - 0.35, segments=8)
        if free_end:
            dx, dz = clean[-1][0] - clean[-2][0], clean[-1][1] - clean[-2][1]
            L = math.hypot(dx, dz) or 1.0
            rl = fit_ramp_len(clean[-1], dx / L, dz / L, ramp_len)
            if rl >= 5.0:
                p_bot = (clean[-1][0] + dx / L * rl, clean[-1][1] + dz / L * rl)
                add_sloped_bridge_ramp(bridge_cells, clean[-1], p_bot, half_w, deck_y, PED_Y, footbridge=True)
            add_cylinder_clipped(bridge_cells, "road.separator", clean[-1][0], clean[-1][1], pier_r, GROUND_Y, deck_y - 0.35, segments=8)
    else:
        # Solid sloped retaining-wall approach ramps on free vehicular overpass ends!
        ramp_len = 28.0
        if free_start:
            dx, dz = clean[0][0] - clean[1][0], clean[0][1] - clean[1][1]
            L = math.hypot(dx, dz) or 1.0
            p_bot = (clean[0][0] + dx / L * ramp_len, clean[0][1] + dz / L * ramp_len)
            add_sloped_bridge_ramp(bridge_cells, clean[0], p_bot, half_w, deck_y, ROAD_Y, footbridge=False)
        if free_end:
            dx, dz = clean[-1][0] - clean[-2][0], clean[-1][1] - clean[-2][1]
            L = math.hypot(dx, dz) or 1.0
            p_bot = (clean[-1][0] + dx / L * ramp_len, clean[-1][1] + dz / L * ramp_len)
            add_sloped_bridge_ramp(bridge_cells, clean[-1], p_bot, half_w, deck_y, ROAD_Y, footbridge=False)

    if profile:
        for cell, mesh in bridge_cells.items():
            for material, (positions, _, uvs, indices) in mesh.buckets.items():
                points = []
                texcoords = []
                for i in range(len(positions) // 3):
                    x, y, z = positions[3 * i:3 * i + 3]
                    # The piers start in the DEM. Fit the supported ends,
                    # fascias, parapets, markings and deck to the same grade.
                    if abs(y - GROUND_Y) > 1e-6:
                        y += profile(x, z) - deck_y
                    points.append((x, y, z))
                    texcoords.append(tuple(uvs[2 * i:2 * i + 2]))
                for i in range(0, len(indices), 3):
                    a, b, c = indices[i:i + 3]
                    if material == "road.separator" and all(
                            abs(positions[3 * k + 1] - (deck_y - .72)) < 1e-6 for k in (a, b, c)):
                        # The underside needs the opposite winding of a paved ribbon.
                        b, c = c, b
                    destination[cell].add_tri(material, points[a], points[b], points[c],
                                              texcoords[a], texcoords[b], texcoords[c])


def elevate_way_mesh(destination, scratch, profile, nominal):
    """Apply the solved profile before the single common DEM drape."""
    for cell, mesh in scratch.items():
        for material, (positions, _, uvs, indices) in mesh.buckets.items():
            points = []
            texcoords = []
            for i in range(len(positions) // 3):
                x, y, z = positions[3 * i:3 * i + 3]
                points.append((x, y + profile(x, z) - nominal, z))
                texcoords.append(tuple(uvs[2 * i:2 * i + 2]))
            for i in range(0, len(indices), 3):
                a, b, c = indices[i:i + 3]
                destination[cell].add_tri(material, points[a], points[b], points[c],
                                          texcoords[a], texcoords[b], texcoords[c])


WALK_DECK_DEPTH = .38
WALK_DECK_HALF_WIDTH = 1.65


def walk_bridge_half_width(nodes, refs, tags):
    """Use a mapped width, capped by the separation of surveyed return runs."""
    try:
        width = float(tags.get("width", "").removesuffix(" m"))
    except ValueError:
        width = 0.
    half_width = width / 2 if math.isfinite(width) and width > 0 else WALK_DECK_HALF_WIDTH
    points = [nodes[ref][:2] for ref in refs]
    segments = []
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        if length > .1:
            segments.append((a, b, (b[0] - a[0]) / length, (b[1] - a[1]) / length, length))
    for i, (a, _, ux, uz, length) in enumerate(segments):
        for c, d, vx, vz, other_length in segments[i + 2:]:
            if ux * vx + uz * vz > -.985:
                continue
            dc, dd = (c[0] - a[0], c[1] - a[1]), (d[0] - a[0], d[1] - a[1])
            kc, kd = dc[0] * ux + dc[1] * uz, dd[0] * ux + dd[1] * uz
            lo, hi = max(0., kd), min(length, kc)
            if hi - lo < min(3., min(length, other_length) * .45):
                continue
            lateral_c, lateral_d = -dc[0] * uz + dc[1] * ux, -dd[0] * uz + dd[1] * ux
            edge_distances = [lateral_d + (lateral_c - lateral_d) * (s - kd) / (kc - kd) for s in (lo, hi)]
            if edge_distances[0] * edge_distances[1] > 0:
                center_spacing = min(map(abs, edge_distances))
                # Leave room between the two edge rail assemblies. The OSM way spacing
                # confirms an available footprint, even when neither width is tagged.
                half_width = min(half_width, max(0., (center_spacing - .18) / 2))
    if half_width < .35:
        raise ValueError(f"mapped switchback does not provide a usable separated footprint: {refs}")
    return half_width


def walk_mouth(center, direction, half_width):
    x, y, z = center
    dx, dz = direction
    length = math.hypot(dx, dz)
    nx, nz = -dz / length * half_width, dx / length * half_width
    return (x + nx, y, z + nz), (x - nx, y, z - nz)


def walk_landing_plan(nodes, ways, profiles, widths):
    """Share the physical slab and exact mouth coordinates at mapped turns."""
    from scipy.spatial import ConvexHull

    arms = defaultdict(list)
    for way, profile in profiles.items():
        if way not in widths:
            continue
        refs = ways[way][0]
        for i, ref in enumerate(refs):
            x, z = nodes[ref][:2]
            station = profile.station_at_xz(x, z)
            for j in (i - 1, i + 1):
                if 0 <= j < len(refs):
                    ax, az = nodes[refs[j]][:2]
                    length = math.hypot(ax - x, az - z)
                    if length > .01:
                        arms[ref].append((way, station, -1 if j < i else 1, length,
                                          refs[j], (ax - x, az - z)))

    def turns(entries):
        if len(entries) < 2:
            return False
        if len(entries) > 2:
            return True
        if entries[0][0] != entries[1][0]:
            return True
        a, b = entries
        return sum(x * y for x, y in zip(a[-1], b[-1])) > -.80 * a[3] * b[3]

    junctions = {ref for ref, entries in arms.items() if turns(entries)}
    cuts = defaultdict(list)
    mouths = defaultdict(dict)
    landings = []
    for ref in sorted(junctions):
        x, z = nodes[ref][:2]
        entries = arms[ref]
        corners = []
        intervals = []
        gates = []
        for gate, (way, station, direction, length, neighbor, tangent) in enumerate(entries):
            profile = profiles[way]
            radius = min(max(2.15, widths[way] + .1), (.5 if neighbor in junctions else .81) * length)
            s = station + direction * radius
            p = profile.point_at(s)
            left, right = walk_mouth(p, (direction * tangent[0], direction * tangent[1]), widths[way])
            corners.extend(((*left, gate), (*right, gate)))
            gates.append((way, (round(p[0], 7), round(p[2], 7)), (left, right)))
            intervals.append((way, min(station, s), max(station, s)))
        y = profiles[entries[0][0]].height_at(entries[0][1])
        corners.append((x, y, z, -1))
        hull = ConvexHull([(px, pz) for px, _, pz, _ in corners])
        outline = [corners[i] for i in hull.vertices]
        exposed = {a[3] for a, b in zip(outline, outline[1:] + outline[:1])
                   if a[3] == b[3] and a[3] >= 0}
        if len(exposed) != len(entries):
            continue
        landings.append(((x, y, z), outline))
        for way, a, b in intervals:
            cuts[way].append((a, b))
        for way, point, mouth in gates:
            mouths[way][point] = mouth
    return cuts, landings, mouths


def simplify_walk_strip(samples):
    """Keep the solved chord within 1 mm, even where clearance sampling is dense."""
    yield samples[0][1]
    start = end = 0
    while start < len(samples) - 1:
        a, pa = samples[start]
        while end + 1 < len(samples) and samples[end + 1][0] <= a + 4.:
            end += 1
        for candidate in range(max(end, start + 1), start, -1):
            b, pb = samples[candidate]
            if all(math.dist(p, tuple(v + (w - v) * (s - a) / (b - a) for v, w in zip(pa, pb))) <= .001
                   for s, p in samples[start + 1:candidate]):
                yield pb
                start = candidate
                break


def bridge_profile_pieces(profile, cuts):
    edge = 0.
    sections = []
    for start, end in sorted(cuts):
        if start > edge + .02:
            sections.append((edge, start))
        edge = max(edge, end)
    if profile.stations[-1] > edge + .02:
        sections.append((edge, profile.stations[-1]))
    for a, b in sections:
        samples = [(a, profile.point_at(a)), *((s, p) for s, p in zip(profile.stations, profile.points)
                                              if a + 1e-5 < s < b - 1e-5), (b, profile.point_at(b))]
        yield list(simplify_walk_strip(samples))


def walk_local(point, ox, oz):
    x, y, z = point[:3]
    return x - ox, y - elev_at(x, z), z - oz


def raise_walk(point, offset):
    return point[0], point[1] + offset, point[2]


def add_walk_edge(cells, a, b, deck_depth=WALK_DECK_DEPTH):
    for material, a0, b0, a1, b1 in (
        ("station.steel", -deck_depth, -deck_depth, .14, .14),
        ("station.steel", .20, .79, .245, .835),
        ("station.steel", .79, .20, .835, .245),
        ("station.yellow", .90, .90, 1.04, 1.04),
    ):
        face = (raise_walk(a, a0), raise_walk(b, b0), raise_walk(b, b1), raise_walk(a, a1))
        add_clipped_bridge_face(cells, material, face, two_sided=True)


def add_walk_slab(cells, face, deck_depth=WALK_DECK_DEPTH):
    add_clipped_bridge_face(cells, "bridge.footdeck", face)
    soffit = tuple(raise_walk(point, -deck_depth) for point in reversed(face))
    add_clipped_bridge_face(cells, "station.steel", soffit)


def add_walk_landing(cells, center, corners, ox, oz):
    pivot = walk_local(center, ox, oz)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        pa, pb = walk_local(a, ox, oz), walk_local(b, ox, oz)
        if a[3] == b[3]:
            # Split the mouth at the same center vertex used by the span so both
            # edges have identical height as they are clipped and draped.
            midpoint = walk_local(tuple((x + y) / 2 for x, y in zip(a[:3], b[:3])), ox, oz)
            add_walk_slab(cells, (pivot, pb, midpoint))
            add_walk_slab(cells, (pivot, midpoint, pa))
        else:
            add_walk_slab(cells, (pivot, pb, pa))
            add_walk_edge(cells, pa, pb)


def add_profiled_walk_span(cells, piece, half_width, mouths, ox, oz, pier_keepout, *, deck_depth=WALK_DECK_DEPTH):
    """Use chainage heights on both sides and on the centerline of each cross-section."""
    plan = [(x, z) for x, _, z in piece]
    left = offset_polyline(plan, half_width)
    right = offset_polyline(plan, -half_width)
    sections = []
    for p, l, r in zip(piece, left, right):
        x, y, z = p
        a, b = mouths.get((round(x, 7), round(z, 7)), ((l[0], y, l[1]), (r[0], y, r[1])))
        sections.append(tuple(walk_local(point, ox, oz) for point in (a, p, b)))
    station, next_pier, next_post = 0., 9., 1.5
    for i, (a, b) in enumerate(zip(sections, sections[1:])):
        add_walk_slab(cells, (a[0], b[0], b[1], a[1]), deck_depth)
        add_walk_slab(cells, (a[1], b[1], b[2], a[2]), deck_depth)
        for side in (0, 2):
            add_walk_edge(cells, a[side], b[side], deck_depth)
        x, _, z = a[1]
        dx, dz = b[1][0] - x, b[1][2] - z
        length = math.hypot(dx, dz)
        if length < 1e-6:
            continue
        while next_pier < station + length:
            t = (next_pier - station) / length
            px, pz = x + t * dx, z + t * dz
            y = piece[i][1]
            absolute = y + t * (piece[i + 1][1] - y)
            top = absolute - elev_at(px + ox, pz + oz) - deck_depth
            if top > 2.4 and not pier_keepout(px, pz):
                add_cylinder_clipped(cells, "road.separator", px, pz, .36, GROUND_Y, top - .18, segments=8)
                add_box_clipped(cells, "road.curb", px, pz, half_width * .85, .42, top - .26, top,
                                yaw=math.atan2(dx, dz))
            next_pier += 18.
        while next_post < station + length:
            t = (next_post - station) / length
            for side in (0, 2):
                px, py, pz = (u + t * (v - u) for u, v in zip(a[side], b[side]))
                px += (x + t * dx - px) * .035
                pz += (z + t * dz - pz) * .035
                add_box_clipped(cells, "station.steel", px, pz, .055, .055, py, py + 1.07)
            next_post += 3.5
        station += length


def add_network_walk(road_cells, bridge_cells, way, profile, tags, ox, oz, pier_keepout,
                     crosses_drivable_road, cuts=(), mouths=None, deck_half_width=WALK_DECK_HALF_WIDTH):
    """Build the surveyed elevated footpath and its grade-matched landing path."""
    pts = [(x - ox, z - oz) for x, _, z in profile.points]

    def level(x, z):
        return profile.height_at_xz(x + ox, z + oz) - elev_at(x + ox, z + oz)

    if tags.get("bridge") not in (None, "no", "false", "0"):
        for piece in bridge_profile_pieces(profile, cuts):
            add_profiled_walk_span(bridge_cells, piece, deck_half_width, mouths or {}, ox, oz, pier_keepout)
        return

    half_width = 1.35 if tags.get("highway") == "cycleway" else 1.25
    material = "ground.brickPavers" if tags.get("highway") == "cycleway" else "ground.sidewalk"
    crossing = tags.get("footway") == "crossing" or tags.get("cycleway") == "crossing" or "crossing" in tags
    paths = [pts]
    if crossing:
        y = ROAD_Y + .018 + stable_hash("road_" + way) * .004
        add_dashed_markings(road_cells, pts, y=y, dash_len=.75, gap_len=.75, half_width=1.25)
        # A long crossing way may also contain its sidewalk approach. The painted
        # portion retains road grade and never gains a raised deck across traffic.
        paths = [[a, b] for a, b in zip(pts, pts[1:])
                 if not crosses_drivable_road([a, b], margin=half_width)
                 and max(level(*a), level(*b)) > ROAD_Y + .03]
    for points in paths:
        scratch = defaultdict(MeshBuilder)
        add_clipped_ribbon(scratch, material, points, half_width, PED_Y)
        elevate_way_mesh(road_cells, scratch, level, PED_Y)
        for side in (-1., 1.):
            edges = offset_polyline(points, side * half_width)
            for a, b in zip(edges, edges[1:]):
                ya, yb = level(*a), level(*b)
                if max(ya, yb) <= PED_Y + .03:
                    continue
                add_clipped_bridge_face(road_cells, "road.curb", (
                    (a[0], min(GROUND_Y, ya), a[1]), (b[0], min(GROUND_Y, yb), b[1]),
                    (b[0], yb, b[1]), (a[0], ya, a[1]),
                ), two_sided=True)


def surveyed_walk_profiles(nodes, ways, selected, clearance=None):
    """Stage surveyed footbridges without moving unrelated traffic roads."""
    from network_elevation import DRIVABLE, WALKABLE, ElevationFloor, solve_network

    non_walk = {way for way, (_, tags) in ways.items()
                if tags.get("highway") in DRIVABLE or way in TM_BUS_WAY_IDS}
    floors = [ElevationFloor(**item) for item in json.loads(clearance.read_bytes())["floors"]] if clearance else ()
    network = solve_network(nodes, ways, elev_at, bus_ways=TM_BUS_WAY_IDS, floors=floors,
                            bridge_ways=selected, fixed_ways=non_walk, strict_walk_approaches=True)
    issues = [f"{issue.kind}: {', '.join(issue.ways)} ({issue.detail})" for issue in network.issues]
    for crossing in network.crossings:
        lower_tags = ways[crossing.lower][1]
        if crossing.lower in non_walk and lower_tags.get("bridge") not in (None, "no", "false", "0"):
            issues.append(f"footbridge {crossing.upper} requires a surveyed height for road deck {crossing.lower}")
    missing = set(selected) - network.profiles.keys()
    if issues or missing:
        raise ValueError("unresolved network pilot: " + "; ".join([*sorted(missing), *issues]))
    bridge_nodes = {ref for way, profile in network.profiles.items()
                    if "footbridge" in profile.roles for ref in ways[way][0]}
    bridge_ends = {ref for way, profile in network.profiles.items()
                   if "footbridge" in profile.roles for ref in (ways[way][0][0], ways[way][0][-1])}
    profiles = {}
    for way, profile in network.profiles.items():
        tags = ways[way][1]
        if way in non_walk or tags.get("highway") not in WALKABLE:
            continue
        if tags.get("highway") == "steps" and any(abs(y - elev_at(x, z) - PED_Y) > .04 for x, y, z in profile.points):
            raise ValueError(f"mapped stairs {way} need an explicit step profile before rebuilding")
        at_landing = bridge_nodes.intersection(ways[way][0])
        connects = any(
            abs(profile.height_at_xz(*nodes[ref][:2]) - elev_at(*nodes[ref][:2]) - PED_Y) > .023
            for ref in at_landing
        )
        if ("footbridge" in profile.roles or "raised-approach" in profile.roles or connects
                or bridge_ends.intersection(ways[way][0])):
            profiles[way] = profile
    return profiles


def add_osm_barrier(road_cells, pts, btype: str, seed_key: str):
    """Build real surveyed OSM walls, retaining walls, security fences, hedges, and kerbs."""
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.25:
            clean.append(p)
    if len(clean) < 2:
        return
    clean = resample_polyline(clean, 14.0)
    if btype in ("wall", "retaining_wall"):
        h_wall = 2.4 if btype == "retaining_wall" else (1.9 + stable_hash("wh_" + seed_key) * 0.9)
        w_mat = "road.curb" if btype == "retaining_wall" or stable_hash("wm_" + seed_key) < 0.65 else "building.brick"
        add_raised_curb_ribbon(road_cells, w_mat, clean, 0.18, GROUND_Y, GROUND_Y + h_wall, both_sides=True)
        add_clipped_ribbon(road_cells, "road.separator", clean, 0.22, GROUND_Y + h_wall + 0.04)
    elif btype == "fence":
        # Low concrete dwarf wall (0.45m) + metallic security fence rails & posts (2.1m)
        add_raised_curb_ribbon(road_cells, "road.curb", clean, 0.12, GROUND_Y, GROUND_Y + 0.48, both_sides=True)
        add_raised_curb_ribbon(road_cells, "station.steel", clean, 0.03, GROUND_Y + 1.98, GROUND_Y + 2.08, both_sides=True)
        add_raised_curb_ribbon(road_cells, "station.steel", clean, 0.03, GROUND_Y + 1.18, GROUND_Y + 1.26, both_sides=True)
        acc = 0.0
        next_p = 1.0
        for i in range(len(clean) - 1):
            a, b = clean[i], clean[i + 1]
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            if d < 0.1:
                continue
            while next_p <= acc + d:
                t = (next_p - acc) / d
                add_box_clipped(road_cells, "station.steel", a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0.045, 0.045, GROUND_Y + 0.45, GROUND_Y + 2.12)
                next_p += 3.2
            acc += d
    elif btype == "hedge":
        add_raised_curb_ribbon(road_cells, "ground.grass", clean, 0.38, GROUND_Y, GROUND_Y + 1.25, both_sides=True)
    elif btype == "kerb":
        add_raised_curb_ribbon(road_cells, "road.curb", clean, 0.12, ROAD_Y, CURB_Y, both_sides=True)


def add_raised_curb_ribbon(cell_builders, mat: str, pts, half_width: float, y_bot: float, y_top: float, center_offset: float = 0.0, both_sides: bool = False):
    """Build a true 3D raised curb or busway separator with vertical shadow-casting sides + top cap."""
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.20:
            clean.append(p)
    if len(clean) < 2:
        return
    clean = resample_polyline(clean, 16.0)
    add_clipped_ribbon(cell_builders, mat, clean, half_width, y_top, center_offset=center_offset)
    # Build vertical curb face(s) clipped cleanly to each 80x80m cell
    edges = [offset_polyline(clean, center_offset - half_width), offset_polyline(clean, center_offset + half_width)]
    face_list = edges if both_sides else ([edges[0]] if center_offset >= 0 else [edges[1]])
    for edge in face_list:
        for i in range(len(edge) - 1):
            a, b = edge[i], edge[i + 1]
            sx0, sx1 = max(0, int(math.floor(min(a[0], b[0]) / CELL_SIZE))), min(7, int(math.floor(max(a[0], b[0]) / CELL_SIZE)))
            sz0, sz1 = max(0, int(math.floor(min(a[1], b[1]) / CELL_SIZE))), min(7, int(math.floor(max(a[1], b[1]) / CELL_SIZE)))
            for cx in range(sx0, sx1 + 1):
                for cz in range(sz0, sz1 + 1):
                    rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                    rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                    seg = clip_segment_rect(a, b, rx0, rz0, rx1, rz1)
                    if seg is not None:
                        mb = cell_builders[(cx, cz)]
                        mb.add_wall_seg(mat, seg[0], seg[1], y_bot, y_top)
                        mb.add_wall_seg(mat, seg[0], seg[1], y_bot, y_top, flip=True)


def add_clipped_ribbon(cell_builders, mat: str, pts, half_width: float, y: float, center_offset: float = 0.0, busway_uv: bool = False, busway_tile_m: float = 9.0):
    if len(pts) < 2:
        return
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.15:
            clean.append(p)
    if len(clean) < 2:
        return
    clean = resample_polyline(clean, 16.0)
    left = offset_polyline(clean, center_offset + half_width)
    right = offset_polyline(clean, center_offset - half_width)
    chainage = 0.0
    for i in range(len(clean) - 1):
        seg_len = math.hypot(clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1])
        quad = [left[i], right[i], right[i + 1], left[i + 1]]
        xs, zs = [p[0] for p in quad], [p[1] for p in quad]
        cx0, cx1 = max(0, int(math.floor(min(xs) / CELL_SIZE))), min(7, int(math.floor(max(xs) / CELL_SIZE)))
        cz0, cz1 = max(0, int(math.floor(min(zs) / CELL_SIZE))), min(7, int(math.floor(max(zs) / CELL_SIZE)))
        dx, dz = clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1]
        ux, uz = (dx / seg_len, dz / seg_len) if seg_len > 1e-6 else (1.0, 0.0)
        nx, nz = -uz, ux
        for cx in range(cx0, cx1 + 1):
            for cz in range(cz0, cz1 + 1):
                rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                clipped = clip_polygon_rect(quad, rx0, rz0, rx1, rz1)
                if len(clipped) < 3:
                    continue
                mb = cell_builders[(cx, cz)]
                if busway_uv:
                    for ta, tb, tc in triangulate_polygon(clipped):
                        uvs = []
                        for p in (ta, tb, tc):
                            px, pz = p[0] - clean[i][0], p[1] - clean[i][1]
                            along = chainage + (px * ux + pz * uz)
                            across = (px * nx + pz * nz - center_offset) / (2.0 * half_width) + 0.5
                            uvs.append((across, along / busway_tile_m))
                        mb.add_tri(mat, (ta[0], y, ta[1]), (tb[0], y, tb[1]), (tc[0], y, tc[1]), uvs[0], uvs[1], uvs[2], normal=(0.0, 1.0, 0.0))
                else:
                    mb.add_flat_poly(mat, clipped, y)
        chainage += seg_len


def add_dashed_markings(cell_builders, pts, y: float = MARKING_Y, dash_len: float = 3.5, gap_len: float = 7.5, half_width: float = 0.08):
    acc = 0.0
    next_dash = 2.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        dx, dz = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dz)
        if d < 0.2:
            continue
        while next_dash < acc + d:
            t0 = (next_dash - acc) / d
            t1 = min(1.0, (next_dash + dash_len - acc) / d)
            if (t1 - t0) * d >= 0.8:
                add_clipped_ribbon(cell_builders, "road.marking", [(a[0] + dx * t0, a[1] + dz * t0), (a[0] + dx * t1, a[1] + dz * t1)], half_width, y)
            next_dash += dash_len + gap_len
        acc += d


# ---------------------------------------------------------------------------
# Building style & Wikimedia-verified Hero Landmarks across 0_6, 1_6, 1_5
# ---------------------------------------------------------------------------
def estimate_building_style(fid: str, tags: dict[str, str], world_x: float, world_z: float, area: float):
    btype = tags.get("building", "yes")
    amenity = tags.get("amenity", "")

    # Exact OSM height/levels first
    height = None
    if "height" in tags:
        try:
            height = float(tags["height"].replace("m", "").strip())
        except ValueError:
            pass
    if height is None and "building:levels" in tags:
        try:
            lv = float(tags["building:levels"].split(";")[0].strip())
            height = max(3.5, lv * 3.4 + 0.8)
        except ValueError:
            pass

    # Hero landmarks (verified against Wikimedia Commons reference photos!)
    if fid == "w570392438":  # Procuraduría General de la Nación (1_6, 80m)
        return 80.0, "building.concrete", "flat", "building.roof", "procuraduria"
    if fid == "w406356815":  # Banco de la República (1_6, 14F)
        return 49.0, "building.concrete", "flat", "building.roof", "banco"
    if fid == "w24457190":   # Iglesia de la Candelaria (1_6)
        return 14.0, "building.house", "pitched", "ground.brickPavers", "church_candelaria"
    if fid == "w58868750":   # Templete del Libertador (1_6)
        return 7.5, "building.concrete", "dome", "building.roof", "templete"
    if fid == "w24251972":   # Biblioteca Luis Ángel Arango (1_6)
        return 14.5, "building.brick", "flat", "building.roof", "standard"
    if fid == "w58868715":   # Casa de la Moneda (1_6)
        return 9.5, "building.house", "pitched", "ground.brickPavers", "standard"
    if fid == "w425343994":  # Academia Colombiana de la Lengua (1_6)
        return 11.5, "building.concrete", "flat", "building.roof", "standard"
    if fid == "w537244959":  # Torre Bicentenario (1_6)
        return 36.0, "building.concrete", "flat", "building.roof", "standard"
    if fid == "w625451563":  # Plaza de mercado de la Concordia (1_6)
        return 10.5, "building.brick", "pitched", "ground.brickPavers", "standard"
    # Tile 0_6 — Plaza de Bolívar & Civic Core (authentic neoclassical warm sandstone, NOT modern blue-glass university!)
    if fid == "w24251969":   # Catedral Primada de Bogotá (ref File:Plaza de Bolivar, Bogota, Colombia)
        return 18.5, "road.tactile", "flat", "building.roof", "catedral_primada"
    if fid == "r7445709":    # Capitolio Nacional (ref File:Capitalio National de Colombia, Bogotá.jpg)
        return 15.5, "road.curb", "flat", "building.roof", "capitolio"
    if fid == "r9452213":    # Palacio de Justicia (ref File:Plaza de Bolívar. Al fondo el palacio de justicia)
        return 21.5, "building.concrete", "flat", "building.roof", "palacio_justicia"
    if fid == "r7445708":    # Palacio Liévano — Alcaldía Mayor (ref File:Palacio Liévano, Bogotá.jpg)
        return 16.5, "building.house", "flat", "building.roof", "palacio_lievano"
    if fid == "w663659704":  # Capilla del Sagrario
        return 13.5, "road.tactile", "pitched", "ground.brickPavers", "sagrario"
    if fid == "w24457189":   # Teatro Colón
        return 16.0, "road.tactile", "pitched", "ground.brickPavers", "standard"
    if fid == "w24457192":   # Iglesia de San Ignacio
        return 15.0, "building.house", "pitched", "ground.brickPavers", "standard"
    # Tile 1_5 — Downtown Skyline & Las Aguas
    if fid == "w1175167439": # BD Bacatá Torre Sur (216m / 67F — Colombia's tallest!)
        return 216.0, "building.concrete", "flat", "building.roof", "bacata"
    if fid == "w706225263":  # BD Bacatá Torre Norte (187m / 56F)
        return 187.0, "building.concrete", "flat", "building.roof", "bacata"
    if fid == "w537979334":  # Edificio Avianca (41F / 152m overlooking Parque Santander)
        return 152.0, "building.concrete", "flat", "building.roof", "avianca"
    if fid == "w406356689":  # Iglesia de San Francisco
        return 14.5, "building.house", "pitched", "ground.brickPavers", "san_francisco"
    # Tile 0_5 — Av. Jiménez, Las Nieves & San Victorino
    if fid == "w537178381":  # Centro Colseguros (ref Wikimedia File:2019 Bogotá - Centro Colseguros.jpg)
        return 56.0, "building.concrete", "flat", "building.roof", "banco"
    if fid == "w24421916":   # Seguros Bolívar
        return 42.0, "building.concrete", "flat", "building.roof", "standard"
    # Tile 1_4 — Centro Internacional, Torre Colpatria, La Santamaría, Planetario
    if fid == "w955123534":  # Torre Colpatria (196m / 50F, ref Wikimedia File:2021 Bogotá - Torre Colpatria.jpg)
        return 196.0, "building.concrete", "flat", "building.roof", "colpatria"
    if fid == "r19012716":   # Plaza de Toros La Santamaría (ref File:Bogotá plaza de toros de Santamaría.JPG)
        return 15.5, "building.brick", "flat", "building.roof", "standard"
    if fid == "w24251993":   # Planetario de Bogotá (hemispherical dome)
        return 10.5, "building.concrete", "flat", "building.roof", "planetario"
    if fid == "r9443057":    # Biblioteca Nacional de Colombia
        return 16.0, "building.house", "flat", "building.roof", "standard"
    if fid == "w24518460":   # Iglesia de San Diego
        return 12.0, "building.house", "pitched", "ground.brickPavers", "san_francisco"
    # Tile 1_3 — Torres Atrio, CCI, Museo Parque Central, Museo Nacional
    if fid == "w1202611166": # Torre Atrio / Bancolombia (202m / 56F)
        return 202.0, "building.concrete", "flat", "building.roof", "avianca"
    if fid == "w538836762":  # Centro de Comercio Internacional (192m / 49F)
        return 192.0, "building.concrete", "flat", "building.roof", "avianca"
    if fid == "w698763080":  # Museo Parque Central (180m / 44F)
        return 180.0, "building.concrete", "flat", "building.roof", "avianca"
    if fid == "w528467446":  # San Martín Centro Comercial (171m / 48F)
        return 171.0, "building.brick", "flat", "building.roof", "avianca"
    if fid == "w24518462":   # Museo Nacional de Colombia (historic stone Panóptico)
        return 14.0, "building.university", "pitched", "ground.brickPavers", "standard"
    # Tile 0_3 — Centro de Memoria Paz y Reconciliación
    if fid == "w204558810":  # Centro de Memoria Paz y Reconciliación (ref File:2018 Bogotá Centro de Memoria Histórica.jpg)
        return 18.0, "building.university", "flat", "building.roof", "standard"
    # Tile 0_2 / 0_1 — Concejo de Bogotá & Parroquia San Alfonso
    if fid == "r21008224":   # Concejo de Bogotá (ref File:Bog - Concejo de Bogotá.JPG)
        return 11.0, "building.concrete", "flat", "building.roof", "standard"
    if fid == "w408369032":  # Parroquia San Alfonso María de Ligorio
        return 14.0, "building.house", "pitched", "ground.brickPavers", "san_francisco"
    # Northern NQS Corridor Hero Landmarks (-1_2 CAD, -1_1 Contraloría, 0_-2 Estadio El Campín, 0_-3 Movistar Arena)
    if fid == "w1467711516":  # Centro Administrativo Distrital — CAD (16F / 62.9m)
        return 62.9, "building.concrete", "flat", "building.roof", "banco"
    if fid == "w175165426":   # Contraloría de Bogotá (17F / 59m)
        return 59.0, "building.concrete", "flat", "building.roof", "banco"
    if fid == "r9105790":     # Estadio Nemesio Camacho El Campín (open architectural concrete bowl + buttresses + floodlights!)
        return 24.0, "road.curb", "flat", "station.steel", "el_campin"
    if fid == "w24020172":    # Movistar Arena / El Corazón de Bogotá Arena (circular concrete drum + dome)
        return 24.0, "road.curb", "flat", "building.roof", "movistar_arena"

    hval = stable_hash(fid)
    # Zoning by real Bogotá geography in world coordinates:
    # Centro / Las Nieves / Centro Internacional (0<=x<=1400, 1800<=z<3955): downtown high-rise/mid-rise
    # La Castellana / Calle 85 / Virrey / Calle 100 (1700<=x<=3200, -6800<=z<=-4300): northern business & residential mid/high-rise
    # Northern Bogotá residential/university corridor (z < 1800): brick & concrete mid-rise / low-rise
    # South of Av. Jiménez & east of Carrera 10 (x > 250, z >= 3955): historic colonial La Candelaria
    is_downtown_north = (0.0 <= world_x <= 1400.0) and (1800.0 <= world_z < 3955.0)
    is_calle100_zone = (1700.0 <= world_x <= 3200.0) and (-6800.0 <= world_z <= -4300.0)
    is_north_urban = world_z < 1800.0
    is_san_victorino = (world_x < 250.0) and (3200.0 <= world_z < 4150.0)
    is_university = btype == "university" or amenity == "university"
    is_public = btype in ("public", "civic", "commercial", "hotel", "office", "hospital", "government")
    is_apartments = btype in ("apartments", "residential")

    if height is None:
        if is_downtown_north and area > 350:
            height = 18.0 + hval * 34.0
        elif is_downtown_north:
            height = 11.0 + hval * 16.0
        elif is_calle100_zone and (is_apartments or is_public or area > 400):
            height = 15.0 + hval * 20.0
        elif is_north_urban and (is_apartments or is_public):
            height = 11.0 + hval * 12.0
        elif is_north_urban and area > 500:
            height = 10.0 + hval * 8.0
        elif is_north_urban:
            height = 6.8 + hval * 5.2
        elif is_san_victorino:
            height = 10.0 + hval * 14.0
        elif is_university or is_public:
            height = 9.5 + hval * 6.0
        elif area > 500:
            height = 8.5 + hval * 4.5
        else:
            height = 5.8 + hval * 4.2

    if is_university:
        wall_mat = "building.university"
    elif (is_downtown_north or is_calle100_zone or is_san_victorino) and height >= 14.0:
        wall_mat = pick_stable(fid + "_m", ["building.concrete", "building.brick"])
    elif is_north_urban:
        wall_mat = pick_stable(fid + "_n", ["building.brick", "building.brick", "building.concrete", "building.house"])
    elif btype == "house" or not is_downtown_north:
        wall_mat = pick_stable(fid + "_c", ["building.house", "building.house", "building.brick", "building.concrete"])
    else:
        wall_mat = pick_stable(fid + "_g", ["building.brick", "building.concrete", "building.house"])

    if height <= 11.5 and not ((is_downtown_north or is_calle100_zone) and height > 10.0):
        roof_style, roof_mat = "pitched", "ground.brickPavers"
    else:
        roof_style, roof_mat = "flat", "building.roof"

    return height, wall_mat, roof_style, roof_mat, "standard"


def add_building_to_tile(
    cell_builders,
    fid: str,
    outer_world: list[tuple[float, float]],
    inners_world: list[list[tuple[float, float]]],
    tags: dict[str, str],
    ox: float,
    oz: float,
):
    ring = clean_ring([(x - ox, z - oz) for x, z in outer_world], 0.15)
    if len(ring) < 3:
        return
    xs, zs = [p[0] for p in ring], [p[1] for p in ring]
    if max(xs) < 0.0 or min(xs) > TILE_SIZE or max(zs) < 0.0 or min(zs) > TILE_SIZE:
        return
    area = abs(poly_signed_area(ring))
    if area < 6.0:
        return
    if poly_signed_area(ring) > 0:
        ring = list(reversed(ring))

    inner_rings = []
    for ir in inners_world:
        cr = clean_ring([(x - ox, z - oz) for x, z in ir], 0.15)
        if len(cr) >= 3 and abs(poly_signed_area(cr)) >= 4.0:
            # Inner courtyard ring has POSITIVE 2D area so walls face INWARD into courtyard!
            if poly_signed_area(cr) < 0:
                cr = list(reversed(cr))
            inner_rings.append(cr)

    bcx = sum(xs) / len(xs)
    bcz = sum(zs) / len(zs)
    height, wall_mat, roof_style, roof_mat, special = estimate_building_style(fid, tags, bcx + ox, bcz + oz, area)

    cx0, cx1 = max(0, int(math.floor(min(xs) / CELL_SIZE))), min(7, int(math.floor(max(xs) / CELL_SIZE)))
    cz0, cz1 = max(0, int(math.floor(min(zs) / CELL_SIZE))), min(7, int(math.floor(max(zs) / CELL_SIZE)))
    # Anchor building on real Copernicus DEM elevation with hillside foundation skirt so ZERO corners float!
    corner_elevs = [elev_at(ox + p[0], oz + p[1]) for p in ring]
    center_elev = elev_at(ox + bcx, oz + bcz)
    base_y = min(corner_elevs) + GROUND_Y - 2.2
    v_street = center_elev + GROUND_Y
    height = max(max(corner_elevs) + 3.2, center_elev + height)

    # Special complete-replacement monument: Templete del Libertador (8-column rotunda)
    if special == "templete":
        add_templete(cell_builders, bcx, bcz, v_street, base_y)
        return

    # 1. Extrude exterior perimeter walls AND inner courtyard walls (clipped per cell, zero seam walls!)
    # Continuous world-metre UVs with per-building phase offset so game FAC.* window/shopfront textures align!
    u_phase = stable_hash("uoff_" + fid) * 12.8
    for wall_ring in [ring] + inner_rings:
        n = len(wall_ring)
        u_acc = u_phase
        for i in range(n):
            a, b = wall_ring[i], wall_ring[(i + 1) % n]
            edge_len = math.hypot(b[0] - a[0], b[1] - a[1])
            sx0, sx1 = max(0, int(math.floor(min(a[0], b[0]) / CELL_SIZE))), min(7, int(math.floor(max(a[0], b[0]) / CELL_SIZE)))
            sz0, sz1 = max(0, int(math.floor(min(a[1], b[1]) / CELL_SIZE))), min(7, int(math.floor(max(a[1], b[1]) / CELL_SIZE)))
            for cx in range(sx0, sx1 + 1):
                for cz in range(sz0, sz1 + 1):
                    rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                    rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                    seg = clip_segment_rect(a, b, rx0, rz0, rx1, rz1)
                    if seg is None:
                        continue
                    seg_u0 = u_acc + math.hypot(seg[0][0] - a[0], seg[0][1] - a[1])
                    mb = cell_builders[(cx, cz)]
                    mb.add_wall_seg(wall_mat, seg[0], seg[1], base_y, height, u0=seg_u0, v_base=v_street)
                    if roof_style == "flat" and (height - v_street) >= 10.0:
                        mb.add_wall_seg("road.curb", seg[0], seg[1], height, height + 0.55, u0=seg_u0, v_base=height)
            u_acc += edge_len

    # 2. Clipped roofs (preserving courtyard & stadium bowl holes cleanly even across 80m cell seams!)
    bldg_rel_h = height - v_street
    if inner_rings and (cx0 != cx1 or cz0 != cz1):
        ry = height + (0.55 if roof_style == "flat" and bldg_rel_h >= 10.0 else 0.0)
        uv_s = 1.0 if roof_style == "flat" else 0.4
        for ta, tb, tc in triangulate_polygon_with_holes(ring, inner_rings):
            tri = [ta, tb, tc]
            txs = (ta[0], tb[0], tc[0])
            tzs = (ta[1], tb[1], tc[1])
            tcx0, tcx1 = max(0, int(math.floor(min(txs) / CELL_SIZE))), min(7, int(math.floor(max(txs) / CELL_SIZE)))
            tcz0, tcz1 = max(0, int(math.floor(min(tzs) / CELL_SIZE))), min(7, int(math.floor(max(tzs) / CELL_SIZE)))
            for cx in range(tcx0, tcx1 + 1):
                for cz in range(tcz0, tcz1 + 1):
                    rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                    rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                    clipped = clip_polygon_rect(tri, rx0, rz0, rx1, rz1)
                    if len(clipped) >= 3:
                        cell_builders[(cx, cz)].add_flat_poly(roof_mat, clipped, ry, uv_scale=uv_s)
    else:
        for cx in range(cx0, cx1 + 1):
            for cz in range(cz0, cz1 + 1):
                rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
                if len(clipped) < 3:
                    continue
                clipped_holes = []
                for ir in inner_rings:
                    ch = clip_polygon_rect(ir, rx0, rz0, rx1, rz1)
                    if len(ch) >= 3:
                        clipped_holes.append(ch)
                mb = cell_builders[(cx, cz)]
                if roof_style == "pitched" and not clipped_holes and cx0 == cx1 and cz0 == cz1 and len(clipped) <= 10:
                    ccx = max(rx0, min(rx1, sum(p[0] for p in clipped) / len(clipped)))
                    ccz = max(rz0, min(rz1, sum(p[1] for p in clipped) / len(clipped)))
                    ridge_h = min(2.8, max(1.1, math.sqrt(area) * 0.14))
                    apex = (ccx, height + ridge_h, ccz)
                    if poly_signed_area(clipped) > 0:
                        clipped = list(reversed(clipped))
                    ok_hip = all((clipped[(k + 1) % len(clipped)][0] - clipped[k][0]) * (ccz - clipped[k][1]) - (clipped[(k + 1) % len(clipped)][1] - clipped[k][1]) * (ccx - clipped[k][0]) < -0.05 for k in range(len(clipped)))
                    if ok_hip:
                        for k in range(len(clipped)):
                            p1, p2 = clipped[k], clipped[(k + 1) % len(clipped)]
                            mb.add_tri(roof_mat, (p1[0], height, p1[1]), (p2[0], height, p2[1]), apex, (p1[0] * 0.4, p1[1] * 0.4), (p2[0] * 0.4, p2[1] * 0.4), (ccx * 0.4, ccz * 0.4))
                    else:
                        mb.add_flat_poly(roof_mat, clipped, height, uv_scale=0.4)
                else:
                    ry = height + (0.55 if roof_style == "flat" and bldg_rel_h >= 10.0 else 0.0)
                    mb.add_flat_poly(roof_mat, clipped, ry, uv_scale=1.0 if roof_style == "flat" else 0.4, holes=clipped_holes)

    # 2b. Authentic Bogotá rooftop clutter (stairwell boxes + black cylindrical water tanks!)
    def box_inside_ring(cx_b: float, cz_b: float, h_margin: float) -> bool:
        return all(
            point_in_poly_2d((cx_b + sx_m, cz_b + sz_m), ring)
            for sx_m in (-h_margin, h_margin)
            for sz_m in (-h_margin, h_margin)
        )

    if special == "standard" and roof_style == "flat" and area >= 55.0 and bldg_rel_h >= 6.5 and not inner_rings and tags.get("building") not in ("stadium", "roof"):
        ext = min(max(xs) - min(xs), max(zs) - min(zs))
        if ext >= 7.0 and point_in_poly_2d((bcx, bcz), ring):
            ry_top = height + (0.55 if bldg_rel_h >= 10.0 else 0.0)
            rh1 = stable_hash("rf1_" + fid)
            rh2 = stable_hash("rf2_" + fid)
            off_lim = min(1.8, ext * 0.18)
            if rh1 < 0.72:
                sx_r = bcx + (rh2 * 2.0 - 1.0) * off_lim
                sz_r = bcz + (stable_hash("rf3_" + fid) * 2.0 - 1.0) * off_lim
                if box_inside_ring(sx_r, sz_r, 1.55):
                    # Use solid architectural concrete/masonry for rooftop stairwell sheds (never windowed fac_brick!)
                    sh_mat = "road.tactile" if wall_mat == "building.brick" else "road.curb"
                    add_box_clipped(cell_builders, sh_mat, sx_r, sz_r, 1.25, 1.35, ry_top, ry_top + 2.35)
            if rh2 < 0.68:
                tx_r = bcx - (rh1 * 2.0 - 1.0) * off_lim * 0.8
                tz_r = bcz - (rh2 * 2.0 - 1.0) * off_lim * 0.8
                if box_inside_ring(tx_r, tz_r, 1.05):
                    add_box_clipped(cell_builders, "road.separator", tx_r, tz_r, 0.72, 0.72, ry_top, ry_top + 1.05)
                    add_cylinder_clipped(cell_builders, "station.floor", tx_r, tz_r, 0.58, ry_top + 1.05, ry_top + 2.2, segments=8)

    # 3. Wikimedia-referenced architectural hero landmark details
    if special == "el_campin":
        # Estadio Nemesio Camacho El Campín: exterior concrete buttress ribs + 4 iconic 44m corner floodlight towers!
        n_ring = len(ring)
        step_rib = max(1, n_ring // 28)
        for ri in range(0, n_ring, step_rib):
            rx_p, rz_p = ring[ri]
            add_box_clipped(cell_builders, "road.separator", rx_p, rz_p, 1.3, 1.3, base_y, height + 1.8)
        for sx_f, sz_f in ((-54.0, -76.0), (54.0, -76.0), (-54.0, 76.0), (54.0, 76.0)):
            fx_t, fz_t = bcx + sx_f, bcz + sz_f
            add_box_clipped(cell_builders, "station.steel", fx_t, fz_t, 1.1, 1.1, height, height + 20.0)
            add_box_clipped(cell_builders, "road.marking", fx_t, fz_t, 3.8, 1.4, height + 18.8, height + 21.8)
    elif special == "movistar_arena":
        # Movistar Arena Bogotá: signature shallow domed metallic roof crown above circular drum
        add_dome_clipped(cell_builders, "station.steel", bcx, bcz, 43.0, height + 0.5, height + 9.0, segments=20)
    elif special == "church_candelaria":
        for tx, tz in ((bcx - 7.0, bcz + 4.0), (bcx + 3.0, bcz + 9.0)):
            add_box_clipped(cell_builders, "road.curb", tx, tz, 2.35, 2.35, height, height + 5.2)
            add_box_clipped(cell_builders, "road.tactile", tx, tz, 2.55, 2.55, height + 5.1, height + 5.5)
            add_box_clipped(cell_builders, "road.curb", tx, tz, 1.85, 1.85, height + 5.5, height + 8.6)
            add_box_clipped(cell_builders, "road.tactile", tx, tz, 2.0, 2.0, height + 8.5, height + 8.85)
            add_dome_clipped(cell_builders, "station.floor", tx, tz, 1.75, height + 8.85, height + 10.9, segments=8)
            add_cylinder_clipped(cell_builders, "station.floor", tx, tz, 0.52, height + 10.7, height + 12.2, segments=8)
    elif special == "catedral_primada":
        # Ref Wikimedia File:Plaza de Bolivar, Bogota, Colombia (5770632336).jpg:
        # Exact surveyed west facade of w24251969: N=(440.8, 427.3) -> S=(406.1, 482.7), mid=(423.45, 455.0)
        # Along-facade unit (N->S): ux_f=-0.531, uz_f=+0.847 => yaw = atan2(ux_f, uz_f) = -0.559 rad!
        # Outward normal toward Plaza de Bolívar (WNW): nx_f=-0.847, nz_f=-0.531
        ux_f, uz_f = -0.531, 0.847
        nx_f, nz_f = -0.847, -0.531
        ang = math.atan2(ux_f, uz_f)
        fx_c, fz_c = 423.45, 455.0
        # Classical cornice & plinth bands flush along the 60m west facade facing Plaza de Bolívar
        for cy_b, ch_b in ((base_y + 8.8, 0.95), (height - 0.8, 1.15)):
            add_box_clipped(cell_builders, "road.curb", fx_c + nx_f * 0.45, fz_c + nz_f * 0.45, 0.65, 29.5, cy_b, cy_b + ch_b, yaw=ang)
        # 8 rhythmic neoclassical sandstone pilasters flush along the west facade + 3 recessed dark arched portals!
        for k_p in (-24.0, -17.0, -10.5, -4.5, 4.5, 10.5, 17.0, 24.0):
            px_p = fx_c + ux_f * k_p + nx_f * 0.55
            pz_p = fz_c + uz_f * k_p + nz_f * 0.55
            add_box_clipped(cell_builders, "road.curb", px_p, pz_p, 0.70, 0.95, base_y, height + 0.5, yaw=ang)
        for k_d, dw, dh in ((0.0, 3.0, 6.4), (-13.8, 2.0, 5.0), (13.8, 2.0, 5.0)):
            dx_p = fx_c + ux_f * k_d + nx_f * 0.40
            dz_p = fz_c + uz_f * k_d + nz_f * 0.40
            add_box_clipped(cell_builders, "station.floor", dx_p, dz_p, 0.45, dw, base_y, base_y + dh, yaw=ang)
            add_box_clipped(cell_builders, "station.floor", dx_p, dz_p, 0.45, dw * 0.75, base_y + 10.8, base_y + 14.8, yaw=ang)
        # Twin tall neoclassical bell towers + recessed belfry arches sitting strictly on top of the west facade
        for sign in (-1.0, 1.0):
            tx = fx_c + sign * ux_f * 15.5 - nx_f * 4.5
            tz = fz_c + sign * uz_f * 15.5 - nz_f * 4.5
            add_box_clipped(cell_builders, "road.tactile", tx, tz, 4.0, 4.0, height, height + 9.5, yaw=ang)
            add_box_clipped(cell_builders, "station.floor", tx + nx_f * 3.9, tz + nz_f * 3.9, 0.35, 1.5, height + 2.2, height + 7.0, yaw=ang)
            add_box_clipped(cell_builders, "road.curb", tx, tz, 4.3, 4.3, height + 9.3, height + 10.1, yaw=ang)
            add_box_clipped(cell_builders, "road.tactile", tx, tz, 3.1, 3.1, height + 10.1, height + 16.5, yaw=ang)
            add_box_clipped(cell_builders, "station.floor", tx + nx_f * 3.0, tz + nz_f * 3.0, 0.30, 1.1, height + 11.4, height + 14.8, yaw=ang)
            add_dome_clipped(cell_builders, "station.floor", tx, tz, 2.8, height + 16.5, height + 20.5, segments=10)
            add_cylinder_clipped(cell_builders, "road.curb", tx, tz, 0.9, height + 20.0, height + 23.0, segments=8)
        # Central neoclassical pediment attic + main nave dome behind
        add_box_clipped(cell_builders, "road.curb", fx_c - nx_f * 3.5, fz_c - nz_f * 3.5, 3.5, 8.8, height, height + 6.2, yaw=ang)
        add_box_clipped(cell_builders, "road.tactile", fx_c - nx_f * 3.2, fz_c - nz_f * 3.2, 3.2, 7.6, height + 0.6, height + 5.6, yaw=ang)
        add_cylinder_clipped(cell_builders, "road.tactile", bcx + 4.0, bcz + 2.0, 8.5, height, height + 6.0, segments=16)
        add_dome_clipped(cell_builders, "ground.brickPavers", bcx + 4.0, bcz + 2.0, 8.2, height + 6.0, height + 14.0, segments=16)
    elif special == "capitolio":
        # Ref Wikimedia File:Capitalio National de Colombia, Bogotá.jpg:
        # North colonnade portico along Plaza de Bolívar (7 monumental sandstone Ionic columns)
        ang = 0.54
        px_c, pz_c = bcx + 17.5, bcz - 30.0
        for k in range(-3, 4):
            cx_col = px_c + k * 0.858 * 4.4
            cz_col = pz_c + k * 0.514 * 4.4
            add_cylinder_clipped(cell_builders, "road.curb", cx_col, cz_col, 0.65, base_y, height - 0.5, segments=10)
    elif special == "palacio_justicia":
        add_box_clipped(cell_builders, "road.curb", bcx, bcz, 18.0, 12.0, height + 0.55, height + 3.2, yaw=0.54)
        add_box_clipped(cell_builders, "building.roof", bcx, bcz, 18.0, 12.0, height + 3.2, height + 3.5, yaw=0.54)
    elif special == "palacio_lievano":
        add_box_clipped(cell_builders, "station.floor", bcx, bcz, 12.0, 32.0, height + 0.55, height + 2.8, yaw=0.54)
    elif special == "sagrario":
        add_dome_clipped(cell_builders, "ground.brickPavers", bcx, bcz, 4.5, height, height + 4.8, segments=12)
    elif special == "san_francisco":
        add_box_clipped(cell_builders, "road.curb", bcx - 8.0, bcz + 6.0, 2.6, 2.6, height, height + 9.0)
        add_dome_clipped(cell_builders, "ground.brickPavers", bcx - 8.0, bcz + 6.0, 2.4, height + 9.0, height + 11.5, segments=8)
    elif special == "procuraduria":
        add_box_clipped(cell_builders, "road.curb", bcx, bcz, 7.5, 6.0, height + 0.55, height + 6.5)
        add_box_clipped(cell_builders, "building.roof", bcx, bcz, 7.5, 6.0, height + 6.5, height + 6.8)
    elif special == "banco":
        add_box_clipped(cell_builders, "road.curb", bcx + 6.0, bcz - 4.0, 5.5, 4.5, height + 0.55, height + 6.2)
        add_box_clipped(cell_builders, "building.roof", bcx + 6.0, bcz - 4.0, 5.5, 4.5, height + 6.2, height + 6.5)
    elif special in ("bacata", "avianca", "colpatria"):
        if box_inside_ring(bcx, bcz, 4.5):
            add_box_clipped(cell_builders, "road.curb", bcx, bcz, 5.5, 5.5, height + 0.55, height + 5.8)
            add_box_clipped(cell_builders, "station.floor", bcx, bcz, 5.5, 5.5, height + 5.8, height + 6.4)
    elif special == "planetario":
        add_dome_clipped(cell_builders, "road.curb", bcx, bcz, 11.5, height, height + 10.5, segments=16)


def add_open_roof(cell_builders, fid, outline, tags, survey, ox, oz, tile):
    """Build a supported canopy over a mapped open roof footprint."""
    if tags.get("building") != "roof":
        raise ValueError(f"{fid}: expected an OSM roof")
    ring = clean_ring([(x - ox, z - oz) for x, z in outline], .15)
    if len(ring) < 3 or not all(0 <= x <= TILE_SIZE and 0 <= z <= TILE_SIZE for x, z in ring):
        raise ValueError(f"{fid}: the surveyed roof must fit inside its owner tile")
    if poly_signed_area(ring) > 0:
        ring.reverse()
    # Sample the boundary and its interior against the same datum as the busway.
    xs, zs = zip(*ring)
    # A bilinear DEM reaches its extrema at the corners of each cell.
    def dem_breakpoints(values, origin):
        lo, hi = min(values) + origin, max(values) + origin
        step = DEM.step if DEM is not None and DEM.enabled else TILE_SIZE
        return [lo, hi, *(i * step for i in range(math.ceil(lo / step), math.ceil(hi / step)))]

    max_elev = max(elev_at(x, z) for x in dem_breakpoints(xs, ox) for z in dem_breakpoints(zs, oz))
    bottom = max_elev + BUSWAY_Y + survey["clearanceMetres"]
    top = bottom + survey["thicknessMetres"]
    for (cx, cz), builder in cell_builders.items():
        rect = (cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS,
                (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS)
        clipped = clip_polygon_rect(ring, *rect)
        if len(clipped) < 3:
            continue
        builder.add_flat_poly("building.roof", clipped, top)
        for a, b, c in triangulate_polygon(clipped):
            builder.add_tri("station.floor", (a[0], bottom, a[1]),
                            (c[0], bottom, c[1]), (b[0], bottom, b[1]))
        for a, b in zip(ring, ring[1:] + ring[:1]):
            if segment := clip_segment_rect(a, b, *rect):
                builder.add_wall_seg("station.steel", *segment, bottom, top)

    colliders = []
    half_width = survey["postWidthMetres"] / 2
    yaw = survey["postYawRadians"]
    for index, (wx, wz) in enumerate(survey["posts"]):
        x, z = wx - ox, wz - oz
        if not point_in_poly_2d((x, z), ring):
            raise ValueError(f"{fid}: roof post {index} is outside the surveyed outline")
        footing = elev_at(wx, wz) + GROUND_Y - .14
        add_box_clipped(cell_builders, "station.steel", x, z, half_width, half_width, footing, bottom, yaw)
        colliders.append({
            "id": f"roof-post-{tile}-{fid}-{index}", "feature": f"osm-{fid}", "kind": "pier",
            "localCenter": [round(x, 4), round((footing + bottom) / 2, 4), round(z, 4)],
            "halfExtents": [half_width, round((bottom - footing) / 2, 4), half_width],
            "rotationYXZ": [0, yaw, 0],
        })
    return colliders


# ---------------------------------------------------------------------------
# Unified OSM loader (merges all tile surveys cleanly by OSM ID)
# ---------------------------------------------------------------------------
def load_merged_osm(frame: dict):
    lon0, lat0 = frame["datum"]
    mx = frame["longitudeMetersAtEquator"] * math.cos(math.radians(lat0))
    mz = frame["latitudeMetersPerDegree"]

    nodes: dict[str, tuple[float, float, dict[str, str]]] = {}
    ways: dict[str, tuple[list[str], dict[str, str]]] = {}
    relations: dict[str, tuple[list[tuple[str, str, str]], dict[str, str]]] = {}

    for tcfg in TARGET_TILES.values():
        tree = ET.parse(ROOT / tcfg["osm"])
        root = tree.getroot()
        for n in root.findall("node"):
            nid = n.attrib["id"]
            if nid not in nodes:
                lat, lon = float(n.attrib["lat"]), float(n.attrib["lon"])
                wx = (lon - lon0) * mx
                wz = (lat0 - lat) * mz
                tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
                nodes[nid] = (wx, wz, tags)
        for w in root.findall("way"):
            wid = w.attrib["id"]
            if wid not in ways:
                nds = [nd.attrib["ref"] for nd in w.findall("nd")]
                tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
                ways[wid] = (nds, tags)
        for r in root.findall("relation"):
            rid = r.attrib["id"]
            if rid not in relations:
                members = [(m.attrib["type"], m.attrib["ref"], m.attrib.get("role", "")) for m in r.findall("member")]
                tags = {t.attrib["k"]: t.attrib["v"] for t in r.findall("tag")}
                relations[rid] = (members, tags)

    return nodes, ways, relations


def stitch_rings(way_ids: list[str], ways: dict, nodes: dict) -> list[list[tuple[float, float]]]:
    """Assemble closed world-coordinate rings from OSM multipolygon member ways."""
    open_chains = []
    closed_rings = []
    for wid in way_ids:
        if wid not in ways:
            continue
        nds, _ = ways[wid]
        pts = [(nodes[r][0], nodes[r][1]) for r in nds if r in nodes]
        if len(pts) < 2:
            continue
        if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.25:
            closed_rings.append(pts)
        else:
            open_chains.append(pts)

    # Stitch open chains end-to-end where needed
    while open_chains:
        chain = open_chains.pop(0)
        changed = True
        while changed:
            changed = False
            for i, other in enumerate(open_chains):
                if math.hypot(chain[-1][0] - other[0][0], chain[-1][1] - other[0][1]) < 0.25:
                    chain = chain + other[1:]
                    open_chains.pop(i)
                    changed = True
                    break
                if math.hypot(chain[-1][0] - other[-1][0], chain[-1][1] - other[-1][1]) < 0.25:
                    chain = chain + list(reversed(other[:-1]))
                    open_chains.pop(i)
                    changed = True
                    break
                if math.hypot(chain[0][0] - other[-1][0], chain[0][1] - other[-1][1]) < 0.25:
                    chain = other + chain[1:]
                    open_chains.pop(i)
                    changed = True
                    break
                if math.hypot(chain[0][0] - other[0][0], chain[0][1] - other[0][1]) < 0.25:
                    chain = list(reversed(other[1:])) + chain
                    open_chains.pop(i)
                    changed = True
                    break
        if len(chain) >= 3:
            closed_rings.append(chain)
    return closed_rings


# ---------------------------------------------------------------------------
# Exact World-Grid Polyline Splitting -> Canonical Paired Seam Ports!
# ---------------------------------------------------------------------------
def tile_id_for_world(wx: float, wz: float) -> str:
    return f"{math.floor(wx / TILE_SIZE)}_{math.floor(wz / TILE_SIZE)}"


def canonical_port_id(t1: str, t2: str, feature: str, wx: float, wz: float) -> str:
    a, b = sorted((t1, t2))
    # Include rounded coordinates so even a way crossing the same seam twice gets distinct canonical IDs
    return f"port-{a}__{b}-{feature}-{int(round(wx*10))}_{int(round(wz*10))}"


def unit_tangent_3d(a: list[float], b: list[float]) -> list[float]:
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    return [round(dx / L, 6), round(dy / L, 6), round(dz / L, 6)]


def split_world_polyline_by_tiles(
    world_pts: list[tuple[float, float]], *, precision: int = 2
) -> list[tuple[str, list[tuple[float, float]], str | None, str | None]]:
    """Cut a directed world-space polyline strictly along 640m tile boundaries.

    Returns ordered list of (tile_id, world_points_in_tile, prev_tile_peer, next_tile_peer).
    Guarantees both tiles on any shared seam see the EXACT same rounded crossing point!
    """
    # Collect micro-segments split at every 640m grid line
    segs: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for a, b in zip(world_pts, world_pts[1:]):
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-4:
            continue
        ticks = {0.0, 1.0}
        for axis in (0, 1):
            lo, hi = a[axis], b[axis]
            if abs(hi - lo) < 1e-9:
                continue
            g0 = math.floor(min(lo, hi) / TILE_SIZE) + 1
            g1 = math.ceil(max(lo, hi) / TILE_SIZE)
            for g in range(g0, g1):
                t = (g * TILE_SIZE - lo) / (hi - lo)
                if 1e-9 < t < 1.0 - 1e-9:
                    ticks.add(t)
        ts = sorted(ticks)
        for t0, t1 in zip(ts, ts[1:]):
            if t1 - t0 < 1e-9:
                continue
            p0 = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0)
            p1 = (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
            mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
            tid = tile_id_for_world(mid[0], mid[1])
            segs.append((tid, p0, p1))

    if not segs:
        return []

    # Group contiguous segments belonging to the same tile
    groups: list[tuple[str, list[tuple[float, float]]]] = []
    for tid, p0, p1 in segs:
        if not groups or groups[-1][0] != tid:
            groups.append((tid, [p0, p1]))
        else:
            if math.hypot(p1[0] - groups[-1][1][-1][0], p1[1] - groups[-1][1][-1][1]) >= 1e-4:
                groups[-1][1].append(p1)

    # Filter out tiny <0.15m grazing sliver runs at tile corners so ports stay clean and well-formed
    result = []
    for idx, (tid, pts) in enumerate(groups):
        # Snap boundary endpoints to exact 0.01m and exact 640m multiples
        cleaned = []
        for i, p in enumerate(pts):
            on_seam = (i == 0 and idx > 0) or (i == len(pts) - 1 and idx < len(groups) - 1)
            decimals = 2 if on_seam else precision
            rx, rz = round(p[0], decimals), round(p[1], decimals)
            for g_mult in (round(rx / TILE_SIZE) * TILE_SIZE,):
                if abs(rx - g_mult) < 0.015:
                    rx = float(g_mult)
            for g_mult in (round(rz / TILE_SIZE) * TILE_SIZE,):
                if abs(rz - g_mult) < 0.015:
                    rz = float(g_mult)
            if not cleaned or math.hypot(rx - cleaned[-1][0], rz - cleaned[-1][1]) >= 0.02:
                cleaned.append((rx, rz))
        if len(cleaned) < 2:
            continue
        prev_peer = groups[idx - 1][0] if idx > 0 else None
        next_peer = groups[idx + 1][0] if idx + 1 < len(groups) else None
        # Verify peer is a strict 4-neighbor (|dtx|<=1, |dtz|<=1, max==1) & point lies on shared edge
        tx, tz = (int(v) for v in tid.split("_"))

        def valid_peer(peer_id, pt):
            if peer_id is None or peer_id == tid:
                return None
            px, pz = (int(v) for v in peer_id.split("_"))
            if max(abs(px - tx), abs(pz - tz)) != 1:
                return None
            x0, z0 = tx * TILE_SIZE, tz * TILE_SIZE
            px0, pz0 = px * TILE_SIZE, pz * TILE_SIZE
            if max(x0, px0) - 1e-4 <= pt[0] <= min(x0, px0) + TILE_SIZE + 1e-4 and max(z0, pz0) - 1e-4 <= pt[1] <= min(z0, pz0) + TILE_SIZE + 1e-4:
                return peer_id
            return None

        result.append((tid, cleaned, valid_peer(prev_peer, cleaned[0]), valid_peer(next_peer, cleaned[-1])))
    return result


# ---------------------------------------------------------------------------
# Main multi-tile generation
# ---------------------------------------------------------------------------
CORE_9_TILES = {"0_1", "0_2", "0_3", "1_3", "1_4", "0_5", "0_6", "1_5", "1_6"}

# Core stitched TransMilenio way IDs (already emitted as continuous chains in main())
CORE_STITCHED_TM_WAYS = {
    "242708697", "242708698", "242708699", "889995785", "979490575",
    "1550957954", "1222853446", "89118761", "1090617086",
    "1550719024", "1550889023", "1551172896", "1551172897",
    "1511779708", "1511779709", "1511779710", "1511779711",
    "1511779713", "1511779714", "1511779715", "1511779716", "1511779717",
    "395223896", "1511779712", "509352045", "509352046",
    "1551576557", "1511147898", "508879568", "508879569",
    "294376930", "294376932", "508879573",
    "143792767", "143792769", "532780096", "321399769", "1511147895",
    "532780098", "1511147888",
    "109198794", "1288172688", "1288172686", "1288172687",
    "231047964", "1299112290", "1299112291", "532780094", "404646506",
}


def load_auto_discovered_specs():
    """Discover all extra surveyed tiles from tiles/*/spec.json and collect their TM ways & station wagons."""
    extra_tm_ways = set()
    auto_wagons_by_tile: dict[str, list[dict]] = defaultdict(list)
    seen_wagon_ways = set()

    for spec_path in sorted(TILES_DIR.glob("*/spec.json")):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        tid = spec["tile"]
        if tid in CORE_9_TILES:
            continue
        ox, oz = float(spec["originXZ"][0]), float(spec["originXZ"][1])
        osm_rel = f"osm/candelaria_{tid}.osm"
        if not (ROOT / osm_rel).exists():
            continue
        TARGET_TILES[tid] = {
            "ox": ox,
            "oz": oz,
            "osm": osm_rel,
            "source": f"{osm_rel} (OpenStreetMap survey bbox {spec.get('bbox', '')}); refs/sources.json (Wikimedia Commons CC0/CC-BY-SA)",
        }
        for tw in spec.get("tmBusWays", []):
            wid = str(tw["id"])
            if tw.get("highway") != "construction":
                TM_BUS_WAY_IDS.add(wid)
                if wid not in CORE_STITCHED_TM_WAYS:
                    extra_tm_ways.add(wid)

        for st in spec.get("stations", []):
            if st.get("construction"):
                continue
            if st.get("relId"):
                SKIP_STATION_RELS.add(str(st["relId"]))
            for wid_s in st.get("wayIds", []):
                SKIP_STATION_WAYS.add(str(wid_s))
            st_name = st.get("name") or "TransMilenio"
            st_ref = st.get("ref") or f"rel{st.get('relId', tid)}"
            for w_idx, wag in enumerate(st.get("wagons", []), start=1):
                wwid = str(wag["wayId"])
                SKIP_STATION_WAYS.add(wwid)
                if wwid in seen_wagon_ways or wwid in {"1020154766", "1020154765"} and tid == "-1_5" and wwid == "1020154766":
                    continue
                seen_wagon_ways.add(wwid)
                s_loc = wag.get("startLocal") or wag.get("startMidLocal")
                e_loc = wag.get("endLocal") or wag.get("endMidLocal")
                c_loc = wag["centerLocal"]
                # Convert to world coords to determine true owner tile!
                wx_c, wz_c = ox + c_loc[0], oz + c_loc[1]
                owner_tid = tile_id_for_world(wx_c, wz_c)
                if owner_tid in CORE_9_TILES:
                    continue
                wx_s, wz_s = ox + s_loc[0], oz + s_loc[1]
                wx_e, wz_e = ox + e_loc[0], oz + e_loc[1]
                auto_wagons_by_tile[owner_tid].append(
                    {
                        "wayId": wwid,
                        "stationName": st_name,
                        "ref": st_ref,
                        "wagonNum": w_idx,
                        "totalWagons": len(st.get("wagons", [])),
                        "startWorld": (wx_s, wz_s),
                        "endWorld": (wx_e, wz_e),
                        "centerWorld": (wx_c, wz_c),
                        "lengthM": float(wag["lengthM"]),
                        "yawRad": float(wag["yawRad"]),
                    }
                )
    return extra_tm_ways, auto_wagons_by_tile


def index_planned_roads(nodes, ways, exclude, active_tiles, selected):
    from carriageway_plan import plan_ordinary_junctions
    from carriageway_surface import build_ordinary_strip

    plan = plan_ordinary_junctions(nodes, ways, elev_at, exclude=exclude, selected=selected)

    def faces():
        for patch in plan.patches:
            yield from patch.faces
        for profile, sections in plan.strips.values():
            for section in sections:
                yield from build_ordinary_strip(profile, section, offset_polyline, resample_polyline, elev_at)

    by_cell = defaultdict(list)
    for face in faces():
        xs, _, zs = zip(*face.points)
        x0, x1 = math.floor(min(xs) / CELL_SIZE), math.floor(max(xs) / CELL_SIZE)
        z0, z1 = math.floor(min(zs) / CELL_SIZE), math.floor(max(zs) / CELL_SIZE)
        for cx in range(x0, x1 + 1):
            for cz in range(z0, z1 + 1):
                tile = f"{cx // 8}_{cz // 8}"
                if tile in active_tiles:
                    by_cell[tile, cx % 8, cz % 8].append(face)
    return plan, by_cell


def emit_planned_road_cell(builder, faces, cx, cz, ox, oz):
    from carriageway_surface import clip_faces_to_cell

    x, z = ox + cx * CELL_SIZE, oz + cz * CELL_SIZE
    for face in clip_faces_to_cell(faces, (x, z, x + CELL_SIZE, z + CELL_SIZE)):
        builder.add_tri(face.material, *((px - ox, py, pz - oz) for px, py, pz in face.points), *face.uv)


def main(selected_tiles=None, output=TILES_DIR, network_bridges=(), network_clearance=None,
         road_junctions=False, road_junction_nodes=(), *, surveyed_trees_only=False, dem_sampler=None,
         surveyed_roofs=None, include_small_building_colliders=False):
    global DEM
    DEM = DEMSampler(DEM_PATH) if dem_sampler is None else dem_sampler
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    frame = contract["frame"]
    extra_tm_ways, auto_wagons_by_tile = load_auto_discovered_specs()
    if selected_tiles and (unknown := set(selected_tiles) - TARGET_TILES.keys()):
        raise SystemExit("unknown surveyed tiles: " + ", ".join(sorted(unknown)))
    nodes, ways, relations = load_merged_osm(frame)
    surveyed_roofs = surveyed_roofs or {}
    for fid, survey in surveyed_roofs.items():
        if fid not in ways or ways[fid][1].get("building") != "roof" or survey["tile"] not in TARGET_TILES:
            raise ValueError(f"{fid}: surveyed roof is missing from its OSM input or tile")
    walk_profiles = surveyed_walk_profiles(nodes, ways, network_bridges, network_clearance) if network_bridges else {}
    walk_widths = {way: walk_bridge_half_width(nodes, *ways[way]) for way, profile in walk_profiles.items()
                   if "footbridge" in profile.roles}
    walk_cuts, walk_landings, walk_mouths = (
        walk_landing_plan(nodes, ways, walk_profiles, walk_widths) if walk_profiles else ({}, (), {})
    )
    if walk_profiles:
        print("Surveyed bridge and landing ways: " + ", ".join(sorted(walk_profiles)))
        print(f"Surveyed bridge junction slabs: {len(walk_landings)}")
        print("Bridge widths (m): " + ", ".join(f"{w} {2 * walk_widths[w]:.3f}" for w in sorted(walk_widths)))
    planned_way_ids, planned_road_cells = set(), {}
    if road_junctions or road_junction_nodes:
        if not DEM.enabled:
            raise ValueError("planned road junctions require the corridor DEM")
        excluded_ways = set(walk_profiles) | set(TM_BUS_WAY_IDS) | set(extra_tm_ways) | set(CALLE_92_UPPER)
        active_tiles = set(selected_tiles or TARGET_TILES)
        plan, planned_road_cells = index_planned_roads(nodes, ways, excluded_ways, active_tiles, road_junction_nodes)
        planned_way_ids = plan.strips.keys()
        applied = []
        for patch in plan.patches:
            tiles = {tile_id_for_world(x, z) for face in patch.faces for x, _, z in face.points} & active_tiles
            if tiles:
                applied.append({"osmNode": patch.node, "tiles": sorted(tiles),
                                "ways": sorted({mouth.way for mouth in patch.mouths})})
        report = {
            "tiles": sorted(active_tiles),
            "applied": applied,
            "plannedOutsideScope": len(plan.patches) - len(applied),
            "retained": plan.retained,
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "road-junctions.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Planned {len(applied)} road junctions in staged tiles; retained {len(plan.retained)} existing joins")
    upper_ways = [[(nodes[r][0], nodes[r][1]) for r in ways.get(wid, ([], {}))[0] if r in nodes]
                  for wid in CALLE_92_UPPER]
    upper_span = []
    if all(upper_ways) and upper_ways[0][-1] == upper_ways[1][0]:
        upper_span = upper_ways[0] + upper_ways[1][1:]
    upper_grade = calle_92_upper_profile(upper_span) if upper_span else None

    # Precompute station-aligned busway waypoints (Museo del Oro in 1_6, Las Aguas in 1_5, San Victorino in 0_6)
    # Museo del Oro (tile 1_6): world mid = (712.05, 3942.96), axis = (0.8573, 0.5148)
    mo_fx, mo_fz = 0.8573, 0.5148
    mo_yaw = round(math.atan2(mo_fx, mo_fz), 4)
    mo_mid_w = (640.0 + 72.05, 3840.0 + 102.96)
    mo_eb_w = (round(mo_mid_w[0] - 3.92 * mo_fz, 2), round(mo_mid_w[1] + 3.92 * mo_fx, 2))
    mo_wb_w = (round(mo_mid_w[0] + 3.92 * mo_fz, 2), round(mo_mid_w[1] - 3.92 * mo_fx, 2))

    # Estación Las Aguas (tile 1_5, REL 20054597):
    # Platform outer way 1462722863: SSW end (553.5, 604.9) -> NNE end (577.8, 557.9), length ~53m
    # World coords: (1193.5, 3804.9) -> (1217.8, 3757.9), dx=+24.3, dz=-47.0, L=52.91
    la_dx, la_dz = 24.3, -47.0
    la_L = math.hypot(la_dx, la_dz)
    la_fx, la_fz = la_dx / la_L, la_dz / la_L  # (0.4593, -0.8883)
    la_yaw = round(math.atan2(la_fx, la_fz), 4)  # ~2.665 rad (NNE)
    la_mid_l = (565.7, 581.4)
    # Busway way 1222853446 runs NNE on the EAST side of Las Aguas platform!
    # Right side of +Z(la_fx, la_fz) is? In glTF Y-up, local +X = (cos(yaw), -sin(yaw)) = (-0.8883, -0.4593) (WNW = LEFT of NNE).
    # So EAST (ESE, right of NNE) is (-la_fz, +la_fx) = (+0.8883, +0.4593)!
    # Wait: if bus travels NNE along EAST side, platform is on the bus's LEFT (+X_bus)! Matches TransMilenio!
    la_bus_l = (round(la_mid_l[0] + 3.92 * (-la_fz), 2), round(la_mid_l[1] + 3.92 * la_fx, 2))
    la_door_l = (round(la_mid_l[0] + 2.50 * (-la_fz), 2), round(la_mid_l[1] + 2.50 * la_fx, 2))
    la_bus_w = (640.0 + la_bus_l[0], 3200.0 + la_bus_l[1])

    # Estación San Victorino (tile 0_6, REL 19455447 — 3 wagons on Carrera 10!):
    # Wagon 1 (509712911): SSW (149.4, 210.8) -> NNE (175.5, 170.9), dx=+26.1, dz=-39.9, L=47.7m
    # Wagon 2 (1353049129): SSW (191.5, 147.6) -> NNE (217.7, 107.8), L=47.7m
    # Wagon 3 (1353049130): SSW (236.0, 80.2) -> NNE (262.2, 40.4), L=47.7m
    sv_dx, sv_dz = 26.15, -39.85
    sv_L = math.hypot(sv_dx, sv_dz)
    sv_fx, sv_fz = sv_dx / sv_L, sv_dz / sv_L  # (0.5488, -0.8360)
    sv_yaw = round(math.atan2(sv_fx, sv_fz), 4)  # ~2.5608 rad (NNE)
    sv_sb_yaw = round(sv_yaw - math.pi, 4)       # ~-0.5808 rad (SSW)
    sv_wagons = [
        ("station-tm0138-w1", 1, (149.4, 210.8), (175.5, 170.9)),
        ("station-tm0138-w2", 2, (191.5, 147.6), (217.7, 107.8)),
        ("station-tm0138-w3", 3, (236.0, 80.2), (262.2, 40.4)),
    ]
    # Wagon 2 midpoint for San Victorino NB & SB boarding poses:
    sv_w2_mid = (204.6, 127.7)
    # NB travels NNE on EAST side (platform on bus's left): offset +3.92 * (-sv_fz, +sv_fx) = +3.92*(0.8360, 0.5488)
    # SB travels SSW on WEST side (platform on bus's left): offset -3.92 * (-sv_fz, +sv_fx)
    sv_nb_bus_w = (round(sv_w2_mid[0] + 3.92 * (-sv_fz), 2), round(3840.0 + sv_w2_mid[1] + 3.92 * sv_fx, 2))
    sv_sb_bus_w = (round(sv_w2_mid[0] - 3.92 * (-sv_fz), 2), round(3840.0 + sv_w2_mid[1] - 3.92 * sv_fx, 2))

    # Tile 0_5 stations:
    # 1. Estación Avenida Jiménez (Calle 13, way 1020154766): WNW (47.1, 546.3) -> ESE (89.3, 583.4), L=56.2m
    aj_dx, aj_dz = 42.2, 37.1
    aj_L = math.hypot(aj_dx, aj_dz)
    aj_fx, aj_fz = aj_dx / aj_L, aj_dz / aj_L
    aj_yaw = round(math.atan2(aj_fx, aj_fz), 4)
    aj_mid_l = (68.2, 564.8)
    aj_eb_l = (round(aj_mid_l[0] - 3.92 * aj_fz, 2), round(aj_mid_l[1] + 3.92 * aj_fx, 2))
    aj_wb_l = (round(aj_mid_l[0] + 3.92 * aj_fz, 2), round(aj_mid_l[1] - 3.92 * aj_fx, 2))

    # 2. Estación Las Nieves (REL 18583150, TM0137 — 2 wagons on Carrera 10):
    # W1: SSW (516.0, 256.8) -> NNE (541.9, 214.1), L=49.9m; W2: (557.3, 188.9) -> (583.3, 145.6), L=50.5m
    ln_dx, ln_dz = 25.95, -43.0
    ln_L = math.hypot(ln_dx, ln_dz)
    ln_fx, ln_fz = ln_dx / ln_L, ln_dz / ln_L
    ln_yaw = round(math.atan2(ln_fx, ln_fz), 4)
    ln_wagons = [
        ("station-tm0137-w1", 1, (516.0, 256.8), (541.9, 214.1)),
        ("station-tm0137-w2", 2, (557.3, 188.9), (583.3, 145.6)),
    ]
    ln_w1_mid = (529.0, 235.4)
    ln_nb_l = (round(ln_w1_mid[0] + 3.92 * (-ln_fz), 2), round(ln_w1_mid[1] + 3.92 * ln_fx, 2))
    ln_sb_l = (round(ln_w1_mid[0] - 3.92 * (-ln_fz), 2), round(ln_w1_mid[1] - 3.92 * ln_fx, 2))

    # 3. Estación Calle 19 (REL 20054932 — 2 full wagons inside 0_5 on Avenida Caracas):
    # W1: (100.3, 237.6) -> (150.3, 167.2), L=86.3 -> 48m; W2: (180.4, 124.5) -> (221.8, 66.4), L=71.3m
    c19_dx, c19_dz = 41.4, -58.1
    c19_L = math.hypot(c19_dx, c19_dz)
    c19_fx, c19_fz = c19_dx / c19_L, c19_dz / c19_L
    c19_yaw = round(math.atan2(c19_fx, c19_fz), 4)
    c19_wagons = [
        ("station-c19-w1", 1, (108.0, 226.8), (144.0, 176.2)),
        ("station-c19-w2", 2, (183.0, 121.0), (219.0, 70.4)),
    ]
    c19_w2_mid = (201.0, 95.7)
    c19_nb_l = (round(c19_w2_mid[0] + 3.92 * (-c19_fz), 2), round(c19_w2_mid[1] + 3.92 * c19_fx, 2))
    c19_sb_l = (round(c19_w2_mid[0] - 3.92 * (-c19_fz), 2), round(c19_w2_mid[1] - 3.92 * c19_fx, 2))

    # Helper to get world points of a way with station boarding alignment applied consistently everywhere!
    def get_world_way_pts(wid: str) -> list[tuple[float, float]]:
        nds, _ = ways[wid]
        pts = [(nodes[r][0], nodes[r][1]) for r in nds if r in nodes]
        if wid == "242708697":
            pts = [mo_eb_w if math.hypot(p[0] - (640 + 69.62), p[1] - (3840 + 107.28)) < 1.5 else p for p in pts]
        elif wid == "242708699":
            pts = [mo_wb_w if math.hypot(p[0] - (640 + 74.82), p[1] - (3840 + 97.60)) < 1.5 else p for p in pts]
        elif wid == "1222853446":
            pts = [la_bus_w if math.hypot(p[0] - (640 + 576.65), p[1] - (3200 + 589.89)) < 10.0 else p for p in pts]
        elif wid == "395223896":
            pts = [sv_nb_bus_w if math.hypot(p[0] - 209.1, p[1] - (3840 + 133.0)) < 6.0 else p for p in pts]
        elif wid == "1511779712":
            pts = [sv_sb_bus_w if math.hypot(p[0] - 198.7, p[1] - (3840 + 125.9)) < 6.0 else p for p in pts]
        return pts

    # -----------------------------------------------------------------------
    # Pre-collect all world-space building footprints (ways + multipolygon relations!)
    # -----------------------------------------------------------------------
    rel_member_ways = set()
    world_buildings: list[tuple[str, list[tuple[float, float]], list[list[tuple[float, float]]], dict[str, str]]] = []
    world_surfaces: list[tuple[str, list[tuple[float, float]], list[list[tuple[float, float]]], dict[str, str]]] = []

    for rid, (members, tags) in relations.items():
        if tags.get("type") != "multipolygon":
            continue
        if rid in SKIP_STATION_RELS:
            continue
        outer_ids = [ref for t, ref, role in members if t == "way" and role == "outer"]
        inner_ids = [ref for t, ref, role in members if t == "way" and role == "inner"]
        outers = stitch_rings(outer_ids, ways, nodes)
        inners = stitch_rings(inner_ids, ways, nodes)
        if not outers:
            continue
        if "building" in tags:
            if tags.get("building") == "construction" or tags.get("construction") in ("yes", "stadium", "building"):
                continue
            rel_member_ways.update(outer_ids)
            rel_member_ways.update(inner_ids)
            for oi, oring in enumerate(outers):
                fid = f"r{rid}" if oi == 0 else f"r{rid}_{oi}"
                world_buildings.append((fid, oring, inners, tags))
        elif tags.get("place") == "square" or tags.get("leisure") in ("park", "garden", "pitch") or tags.get("landuse") in ("grass", "forest", "recreation_ground", "cemetery"):
            rel_member_ways.update(outer_ids)
            for oi, oring in enumerate(outers):
                world_surfaces.append((f"r{rid}_{oi}", oring, inners, tags))

    for wid, (nds, tags) in ways.items():
        if wid in SKIP_STATION_WAYS or wid in rel_member_ways:
            continue
        pts = [(nodes[r][0], nodes[r][1]) for r in nds if r in nodes]
        if len(pts) < 4:
            continue
        if "building" in tags:
            if tags.get("building") == "construction" or tags.get("construction") in ("yes", "stadium", "building"):
                continue
            world_buildings.append((f"w{wid}", pts, [], tags))
        elif (
            tags.get("place") == "square"
            or tags.get("leisure") in ("park", "garden", "pitch")
            or tags.get("landuse") in ("grass", "forest", "recreation_ground", "cemetery")
            or tags.get("natural") in ("water", "wood", "scrub", "grassland")
            or tags.get("amenity") == "fountain"
        ):
            if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.25:
                world_surfaces.append((f"w{wid}", pts, [], tags))

    # -----------------------------------------------------------------------
    # Pre-split ALL directed lanes & boundary ports globally so seam ports match 100%!
    # -----------------------------------------------------------------------
    per_tile_lanes: dict[str, list[dict]] = {tid: [] for tid in TARGET_TILES}
    per_tile_ports: dict[str, dict[str, dict]] = {tid: {} for tid in TARGET_TILES}

    def add_directed_polyline_to_tiles(
        feature_key: str,
        world_pts: list[tuple[float, float]],
        kind: str,
        y_val: float,
        width: float,
        material: str,
        grade=None,
        precision=2,
    ):
        def height(x, z):
            return (grade(x, z) if grade else y_val) + elev_at(x, z)

        chunks = split_world_polyline_by_tiles(world_pts, precision=precision)
        # Keep track of canonical port IDs between consecutive chunks so both tiles share the EXACT same port record!
        for idx, (tid, wpts, prev_peer, next_peer) in enumerate(chunks):
            if tid not in TARGET_TILES:
                continue
            ox, oz = TARGET_TILES[tid]["ox"], TARGET_TILES[tid]["oz"]
            local_xyz = []
            for wx, wz in wpts:
                wy_pt = round(height(wx, wz), precision)
                pt = [round(wx - ox, precision), wy_pt, round(wz - oz, precision)]
                # Clamp tiny rounding error strictly inside [0, 640]
                pt[0] = max(0.0, min(TILE_SIZE, pt[0]))
                pt[2] = max(0.0, min(TILE_SIZE, pt[2]))
                if not local_xyz or local_xyz[-1] != pt:
                    local_xyz.append(pt)
            if len(local_xyz) < 2:
                continue

            sp_id = None
            ep_id = None
            if prev_peer is not None:
                # Tangent at seam computed consistently from the shared 3D seam segment!
                w0, w1 = wpts[0], wpts[1]
                y0_w, y1_w = height(w0[0], w0[1]), height(w1[0], w1[1])
                tang = unit_tangent_3d([w0[0], y0_w, w0[1]], [w1[0], y1_w, w1[1]])
                if idx > 0 and len(chunks[idx - 1][1]) >= 2:
                    pa, pb = chunks[idx - 1][1][-2], chunks[idx - 1][1][-1]
                    t_prev = unit_tangent_3d([pa[0], height(pa[0], pa[1]), pa[1]], [pb[0], height(pb[0], pb[1]), pb[1]])
                    tx, ty, tz = tang[0] + t_prev[0], tang[1] + t_prev[1], tang[2] + t_prev[2]
                    tl = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
                    tang = [round(tx / tl, 6), round(ty / tl, 6), round(tz / tl, 6)]
                pid = canonical_port_id(prev_peer, tid, feature_key, wpts[0][0], wpts[0][1])
                if pid not in per_tile_ports[tid]:
                    per_tile_ports[tid][pid] = {
                        "id": pid,
                        "peer": prev_peer,
                        "feature": feature_key,
                        "kind": kind,
                        "world": [round(wpts[0][0], 2), round(height(wpts[0][0], wpts[0][1]), 2), round(wpts[0][1], 2)],
                        "tangent": tang,
                        "width": width,
                        "material": material,
                    }
                    sp_id = pid

            if next_peer is not None:
                w0, w1 = wpts[-2], wpts[-1]
                y0_w, y1_w = height(w0[0], w0[1]), height(w1[0], w1[1])
                tang = unit_tangent_3d([w0[0], y0_w, w0[1]], [w1[0], y1_w, w1[1]])
                if idx + 1 < len(chunks) and len(chunks[idx + 1][1]) >= 2:
                    na, nb = chunks[idx + 1][1][0], chunks[idx + 1][1][1]
                    t_next = unit_tangent_3d([na[0], height(na[0], na[1]), na[1]], [nb[0], height(nb[0], nb[1]), nb[1]])
                    tx, ty, tz = tang[0] + t_next[0], tang[1] + t_next[1], tang[2] + t_next[2]
                    tl = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
                    tang = [round(tx / tl, 6), round(ty / tl, 6), round(tz / tl, 6)]
                pid = canonical_port_id(tid, next_peer, feature_key, wpts[-1][0], wpts[-1][1])
                if pid not in per_tile_ports[tid]:
                    per_tile_ports[tid][pid] = {
                        "id": pid,
                        "peer": next_peer,
                        "feature": feature_key,
                        "kind": kind,
                        "world": [round(wpts[-1][0], 2), round(height(wpts[-1][0], wpts[-1][1]), 2), round(wpts[-1][1], 2)],
                        "tangent": tang,
                        "width": width,
                        "material": material,
                    }
                    ep_id = pid

            lid = f"lane-{tid}-{feature_key}-{idx}"
            per_tile_lanes[tid].append(
                {
                    "id": lid,
                    "kind": kind,
                    "localCenterline": local_xyz,
                    "ports": [sp_id, ep_id],
                    "nextInTile": [],
                }
            )

    # 1. TransMilenio continuous directed busways across all 4 tiles (0_5 <-> 0_6 <-> 1_6 <-> 1_5)
    # Eje Ambiental / Calle 13 eastbound continuous chain
    tm_eje_eb_pts = (
        get_world_way_pts("1550719024")
        + get_world_way_pts("1551172896")[1:]
        + get_world_way_pts("1511779717")[1:]
        + get_world_way_pts("1511779716")[1:]
        + get_world_way_pts("1511779709")[1:]
        + list(reversed(get_world_way_pts("242708698")))[1:]
        + get_world_way_pts("242708697")[1:]
        + list(reversed(get_world_way_pts("889995785")))[1:]
        + list(reversed(get_world_way_pts("979490575")))[1:]
        + get_world_way_pts("1550957954")[1:]
        + get_world_way_pts("1222853446")[1:]
        + get_world_way_pts("1090617086")[1:]
    )
    add_directed_polyline_to_tiles("tm-eje-eb", tm_eje_eb_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # Eje Ambiental / Calle 13 westbound continuous chain
    tm_eje_wb_pts = (
        get_world_way_pts("89118761")
        + get_world_way_pts("979490575")[1:]
        + get_world_way_pts("889995785")[1:]
        + get_world_way_pts("242708699")[1:]
        + get_world_way_pts("242708698")[1:]
        + get_world_way_pts("1511779708")[1:]
        + get_world_way_pts("1511779714")[1:]
        + get_world_way_pts("1511779715")[1:]
        + get_world_way_pts("1551172897")[1:]
        + get_world_way_pts("1550889023")[1:]
    )
    add_directed_polyline_to_tiles("tm-eje-wb", tm_eje_wb_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # Carrera 10 TransMilenio trunk continuous across 0_6 <-> 0_5 <-> 1_5 <-> 1_4 <-> 1_3
    tm_kr10_nb_pts = (
        get_world_way_pts("395223896")
        + get_world_way_pts("1511779711")[1:]
        + get_world_way_pts("1511779710")[1:]
        + get_world_way_pts("509352045")[1:]
        + get_world_way_pts("1551576557")[1:]
        + get_world_way_pts("508879568")[1:]
        + get_world_way_pts("294376932")[1:]
    )
    tm_kr10_sb_pts = (
        get_world_way_pts("508879573")
        + get_world_way_pts("294376930")[1:]
        + get_world_way_pts("508879569")[1:]
        + get_world_way_pts("1511147898")[1:]
        + get_world_way_pts("509352046")[1:]
        + get_world_way_pts("1511779713")[1:]
        + get_world_way_pts("1511779712")[1:]
    )
    add_directed_polyline_to_tiles("tm-kr10-nb", tm_kr10_nb_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-kr10-sb", tm_kr10_sb_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # Avenida El Dorado / Calle 26 TransMilenio trunk continuous across 0_2 <-> 0_3 <-> 1_3 <-> 1_4
    tm_el_dorado_se_pts = (
        get_world_way_pts("143792767")
        + get_world_way_pts("143792769")[1:]
        + get_world_way_pts("1511147895")[1:]
    )
    tm_el_dorado_nw_pts = (
        get_world_way_pts("532780096")
        + get_world_way_pts("321399769")[1:]
    )
    add_directed_polyline_to_tiles("tm-eldorado-se", tm_el_dorado_se_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-eldorado-nw", tm_el_dorado_nw_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-c26-sd-se", get_world_way_pts("532780098"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-c26-sd-nw", get_world_way_pts("1511147888"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # Avenida Caracas TransMilenio trunk (0_5 and 1_3 Estación Calle 26)
    add_directed_polyline_to_tiles("tm-caracas-nb", get_world_way_pts("109198794"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-caracas-sb", get_world_way_pts("1288172688"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    tm_c26_caracas_nb_pts = (
        get_world_way_pts("1288172686")
        + get_world_way_pts("1288172687")[1:]
        + get_world_way_pts("231047964")[1:]
        + get_world_way_pts("1299112291")[1:]
    )
    add_directed_polyline_to_tiles("tm-c26-caracas-nb", tm_c26_caracas_nb_pts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-c26-caracas-sb", get_world_way_pts("1299112290"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # Las Aguas -> Universidades connector (1_5)
    add_directed_polyline_to_tiles("tm-univ-nb", get_world_way_pts("532780094"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")
    add_directed_polyline_to_tiles("tm-univ-sb", get_world_way_pts("404646506"), "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # Auto-discovered active TransMilenio busways across all Soacha corridor sectors!
    for wid in sorted(extra_tm_ways):
        if wid not in ways:
            continue
        nds, tags = ways[wid]
        if tags.get("highway") == "construction":
            continue
        wpts = [(nodes[r][0], nodes[r][1]) for r in nds if r in nodes]
        if len(wpts) < 2:
            continue
        add_directed_polyline_to_tiles(f"tm-way-{wid}", wpts, "bus-lane", BUSWAY_Y, 3.8, "road.busway")
        if tags.get("oneway") == "alternating" or tags.get("oneway", "yes") == "no":
            add_directed_polyline_to_tiles(f"tm-way-{wid}-rev", list(reversed(wpts)), "bus-lane", BUSWAY_Y, 3.8, "road.busway")

    # 2. General traffic lanes & major pedestrian avenues across all 3 tiles
    for wid, (nds, tags) in ways.items():
        if wid in TM_BUS_WAY_IDS:
            continue
        hw = tags.get("highway", "")
        walk_profile = walk_profiles.get(wid)
        if walk_profile:
            path = [(x, z) for x, _, z in walk_profile.points]
            def grade(x, z):
                return walk_profile.height_at_xz(x, z) - elev_at(x, z)
            elevated = "footbridge" in walk_profile.roles
            surface = "bridge.footdeck" if elevated else "ground.brickPavers" if hw == "cycleway" else "ground.sidewalk"
            width = walk_widths[wid] * 2 if elevated else 2.7 if hw == "cycleway" else 2.5
            # Keep internal knots precise enough for gradients at four-metre spacing.
            # Boundary ports still use the common centimetre survey convention.
            add_directed_polyline_to_tiles(f"way-{wid}", path, "sidewalk", PED_Y, width, surface,
                                          grade=grade, precision=7)
            add_directed_polyline_to_tiles(f"way-{wid}-rev", path[::-1], "sidewalk", PED_Y, width, surface,
                                          grade=grade, precision=7)
            continue
        if hw in ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "tertiary", "residential"):
            kind = "traffic-lane"
            is_br = tags.get("bridge", "") in ("yes", "viaduct", "true", "1")
            y_val = 6.06 if is_br else ROAD_Y
            width = 3.5 if hw in ("motorway", "trunk") else 3.4
            mat = "road.trunk" if hw in ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link") else "road.asphalt"
            oneway = tags.get("oneway", "yes" if hw in ("motorway", "motorway_link", "trunk_link") else "no") in ("yes", "1", "true")
        elif hw == "pedestrian" and any(k in tags.get("name", "") for k in ("Jiménez", "Carrera 7", "Carrera 6", "Calle 12C", "Calle 11", "Calle 10")):
            kind = "sidewalk"
            y_val = PED_Y
            width = 4.0
            mat = "ground.brickPavers"
            oneway = True
        else:
            continue

        wpts = [(nodes[r][0], nodes[r][1]) for r in nds if r in nodes]
        if len(wpts) < 2:
            continue
        grade = upper_grade if wid in CALLE_92_UPPER else None
        if grade:
            wpts = resample_polyline(wpts, 8.0)
        add_directed_polyline_to_tiles(f"way-{wid}", wpts, kind, y_val, width, mat, grade=grade)
        if not oneway and kind == "traffic-lane":
            add_directed_polyline_to_tiles(f"way-{wid}-rev", list(reversed(wpts)), kind, y_val, width, mat)

    # Wire local nextInTile connections inside each tile
    for tid in TARGET_TILES:
        tlanes = per_tile_lanes[tid]
        start_map = defaultdict(list)
        by_id = {l["id"]: l for l in tlanes}
        for l in tlanes:
            start_map[(l["localCenterline"][0][0], l["localCenterline"][0][2])].append(l["id"])
        for l in tlanes:
            if l["ports"][1] is not None:
                continue
            ep = (l["localCenterline"][-1][0], l["localCenterline"][-1][2])
            for cid in start_map.get(ep, []):
                if cid == l["id"]:
                    continue
                cand = by_id[cid]
                if cand["kind"] != l["kind"]:
                    continue
                if "-rev-" in l["id"] and l["id"].replace("-rev-", "-") == cid:
                    continue
                if "-rev-" in cid and cid.replace("-rev-", "-") == l["id"]:
                    continue
                if math.dist(l["localCenterline"][-1], cand["localCenterline"][0]) <= 0.01:
                    l["nextInTile"].append(cid)

    # -----------------------------------------------------------------------
    # Spatial tile indexing (makes building 42 tiles O(N) instead of 42 * N!)
    # -----------------------------------------------------------------------
    surfaces_by_tile: dict[str, list] = defaultdict(list)
    buildings_by_tile: dict[str, list] = defaultdict(list)
    ways_by_tile: dict[str, list] = defaultdict(list)
    signals_by_tile: dict[str, list] = defaultdict(list)
    trees_by_tile: dict[str, list] = defaultdict(list)

    def touched_tiles(pts, pad: float = 0.0):
        xs, zs = [p[0] for p in pts], [p[1] for p in pts]
        tx0, tx1 = math.floor((min(xs) - pad) / TILE_SIZE), math.floor((max(xs) + pad) / TILE_SIZE)
        tz0, tz1 = math.floor((min(zs) - pad) / TILE_SIZE), math.floor((max(zs) + pad) / TILE_SIZE)
        for tx in range(tx0, tx1 + 1):
            for tz in range(tz0, tz1 + 1):
                k = f"{tx}_{tz}"
                if k in TARGET_TILES:
                    yield k

    for item in world_surfaces:
        for k in touched_tiles(item[1], 1.0):
            surfaces_by_tile[k].append(item)

    for item in world_buildings:
        for k in touched_tiles(item[1], 1.0):
            buildings_by_tile[k].append(item)

    for wid, (nds, tags) in ways.items():
        if not (tags.get("highway") or tags.get("waterway") or tags.get("barrier")):
            continue
        if tags.get("highway") == "construction":
            continue
        wpts = get_world_way_pts(wid) if wid in TM_BUS_WAY_IDS else [(nodes[r][0], nodes[r][1]) for r in nds if r in nodes]
        if len(wpts) < 2:
            continue
        for k in touched_tiles(wpts, 15.0):
            ways_by_tile[k].append((wid, wpts, tags))

    for nid, (wx, wz, ntags) in nodes.items():
        if ntags.get("highway") == "traffic_signals":
            k = tile_id_for_world(wx, wz)
            if k in TARGET_TILES:
                signals_by_tile[k].append((nid, wx, wz))
        elif ntags.get("natural") == "tree":
            k = tile_id_for_world(wx, wz)
            if k in TARGET_TILES:
                trees_by_tile[k].append((nid, wx, wz))

    # -----------------------------------------------------------------------
    # Build geometry, placements, colliders, boarding, and handoff per tile!
    # -----------------------------------------------------------------------
    mat_colors = build_material_preview_colors()

    for tid, tcfg in sorted(TARGET_TILES.items()):
        if selected_tiles and tid not in selected_tiles:
            continue
        ox, oz = tcfg["ox"], tcfg["oz"]
        src_tag = tcfg["source"]
        out_dir = output / tid
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.glb"):
            old.unlink()

        terrain_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
        road_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
        building_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
        bridge_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
        prop_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
        placed_tree_pts: list[tuple[float, float]] = []
        pole_candidates: list[tuple[float, float, float, str]] = []

        # Pre-collect local canal/waterway and bridge keep-out corridors so ZERO poles sit in canals
        # and ZERO trees poke up through elevated highway viaduct decks!
        waterway_keepout: list[tuple[list[tuple[float, float]], float]] = []
        bridge_keepout: list[tuple[list[tuple[float, float]], float]] = []
        for _wid, _wpts, _tags in ways_by_tile[tid]:
            _lpts = [(x - ox, z - oz) for x, z in _wpts]
            _ww = _tags.get("waterway", "")
            if _ww in ("river", "canal", "stream", "drain"):
                _wc = 5.5 if _ww == "river" else (3.0 if _ww == "canal" else 1.8)
                waterway_keepout.append((_lpts, _wc + 2.2))
            if _tags.get("bridge") in ("yes", "viaduct", "boardwalk") and _tags.get("highway"):
                _hw = _tags["highway"]
                _bhw = 2.5 if _hw in ("footway", "steps", "pedestrian", "cycleway", "path") else 8.5
                bridge_keepout.append((_lpts, _bhw + 2.5))

        def in_water_or_bridge(lx: float, lz: float, check_bridge: bool = True) -> bool:
            for _pts, _rad in waterway_keepout:
                if dist_point_to_polyline(lx, lz, _pts) < _rad:
                    return True
            if check_bridge:
                for _pts, _rad in bridge_keepout:
                    if dist_point_to_polyline(lx, lz, _pts) < _rad:
                        return True
            return False

        # Base ground per 80x80m cell (4x4 = 20m subgrid so DEM hillside slopes drape seamlessly!)
        for cx in range(8):
            for cz in range(8):
                rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                mb_g = terrain_cells[(cx, cz)]
                nsub = 4
                dx_s = (rx1 - rx0) / nsub
                dz_s = (rz1 - rz0) / nsub
                for ix in range(nsub):
                    for iz in range(nsub):
                        ax0, az0 = rx0 + ix * dx_s, rz0 + iz * dz_s
                        ax1, az1 = ax0 + dx_s, az0 + dz_s
                        mb_g.add_flat_poly("ground.pavement", [(ax0, az0), (ax0, az1), (ax1, az1), (ax1, az0)], GROUND_Y)

        # Precompute station & busway polyline keep-out corridors BEFORE park/median trees so NO trees ever block busways or station entrances!
        st_keepout_pts = []
        for wag in auto_wagons_by_tile.get(tid, []):
            for wp_k in (wag["startWorld"], wag["centerWorld"], wag["endWorld"]):
                st_keepout_pts.append((wp_k[0] - ox, wp_k[1] - oz))
        busway_keepout_lines: list[list[tuple[float, float]]] = []
        for _ln in per_tile_lanes[tid]:
            if _ln["kind"] == "bus-lane" and len(_ln["localCenterline"]) >= 2:
                busway_keepout_lines.append([(_lp[0], _lp[2]) for _lp in _ln["localCenterline"]])

        def in_station_or_busway(x_l: float, z_l: float) -> bool:
            if any(math.hypot(x_l - sx_k, z_l - sz_k) < 10.0 for sx_k, sz_k in st_keepout_pts):
                return True
            for _bpts in busway_keepout_lines:
                if dist_point_to_polyline(x_l, z_l, _bpts) < 7.2:
                    return True
            return False

        # Parks, plazas, pitches, and surveyed water basins
        for sid, outer_w, inners_w, tags in surfaces_by_tile[tid]:
            ring = clean_ring([(x - ox, z - oz) for x, z in outer_w], 0.08)
            if len(ring) < 3:
                continue
            xs, zs = [p[0] for p in ring], [p[1] for p in ring]
            if max(xs) < 0.0 or min(xs) > TILE_SIZE or max(zs) < 0.0 or min(zs) > TILE_SIZE:
                continue
            cx0, cx1 = max(0, int(math.floor(min(xs) / CELL_SIZE))), min(7, int(math.floor(max(xs) / CELL_SIZE)))
            cz0, cz1 = max(0, int(math.floor(min(zs) / CELL_SIZE))), min(7, int(math.floor(max(zs) / CELL_SIZE)))
            jitter = stable_hash("surf_" + sid) * 0.008

            if tags.get("natural") == "water" or tags.get("amenity") == "fountain":
                if poly_signed_area(ring) > 0:
                    ring = list(reversed(ring))
                for i in range(len(ring)):
                    a, b = ring[i], ring[(i + 1) % len(ring)]
                    for cx in range(cx0, cx1 + 1):
                        for cz in range(cz0, cz1 + 1):
                            rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                            rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                            seg = clip_segment_rect(a, b, rx0, rz0, rx1, rz1)
                            if seg is not None:
                                terrain_cells[(cx, cz)].add_wall_seg("road.curb", seg[0], seg[1], PED_Y, PED_Y + 0.32)
                                terrain_cells[(cx, cz)].add_wall_seg("road.curb", seg[0], seg[1], PED_Y, PED_Y + 0.32, flip=True)
                for cx in range(cx0, cx1 + 1):
                    for cz in range(cz0, cz1 + 1):
                        rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                        rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                        clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
                        if len(clipped) >= 3:
                            terrain_cells[(cx, cz)].add_flat_poly("station.floor", clipped, PED_Y + 0.04 + jitter)
                            terrain_cells[(cx, cz)].add_flat_poly("station.glass", clipped, PED_Y + 0.24 + jitter)
                continue

            place = tags.get("place", "")
            leisure = tags.get("leisure", "")
            landuse = tags.get("landuse", "")
            natural = tags.get("natural", "")
            if place == "square":
                mat, y = ("ground.sidewalk" if sid.startswith("r13663349") else "ground.brickPavers"), PLAZA_Y + jitter
            elif leisure == "pitch":
                if tags.get("surface") in ("grass", "artificial_turf") or tags.get("sport") in ("soccer", "football", "rugby", "baseball"):
                    mat, y = "ground.grass", PARK_Y + 0.02 + jitter
                else:
                    mat, y = "ground.pavement", PARK_Y + 0.015 + jitter
            elif leisure in ("park", "garden") or landuse in ("grass", "forest", "recreation_ground", "cemetery"):
                mat, y = "ground.grass", PARK_Y + jitter
            else:
                mat, y = "ground.dirt", PARK_Y - 0.012 + jitter

            # Subdivide large plazas & parks on a 16m subgrid inside each 80m cell so they drape smoothly on DEM slopes with ZERO terrain poke-through!
            for cx in range(cx0, cx1 + 1):
                for cz in range(cz0, cz1 + 1):
                    rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                    rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                    clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
                    if len(clipped) < 3:
                        continue
                    cxs, czs = [p[0] for p in clipped], [p[1] for p in clipped]
                    if max(cxs) - min(cxs) > 18.0 or max(czs) - min(czs) > 18.0:
                        nsub_s = 4
                        dx_s = (rx1 - rx0) / nsub_s
                        dz_s = (rz1 - rz0) / nsub_s
                        for ix in range(nsub_s):
                            for iz in range(nsub_s):
                                sub_c = clip_polygon_rect(clipped, rx0 + ix * dx_s, rz0 + iz * dz_s, rx0 + (ix + 1) * dx_s, rz0 + (iz + 1) * dz_s)
                                if len(sub_c) >= 3:
                                    terrain_cells[(cx, cz)].add_flat_poly(mat, sub_c, y)
                    else:
                        terrain_cells[(cx, cz)].add_flat_poly(mat, clipped, y)

            # Real 3D concrete curb lip around parks, grass medians, and plazas so grass never melts flat into roads!
            if mat in ("ground.grass", "ground.brickPavers", "ground.sidewalk") and abs(poly_signed_area(ring)) >= 40.0:
                c_ring = list(reversed(ring)) if poly_signed_area(ring) > 0 else ring
                for i in range(len(c_ring)):
                    a, b = c_ring[i], c_ring[(i + 1) % len(c_ring)]
                    sx0, sx1 = max(0, int(math.floor(min(a[0], b[0]) / CELL_SIZE))), min(7, int(math.floor(max(a[0], b[0]) / CELL_SIZE)))
                    sz0, sz1 = max(0, int(math.floor(min(a[1], b[1]) / CELL_SIZE))), min(7, int(math.floor(max(a[1], b[1]) / CELL_SIZE)))
                    for cx in range(sx0, sx1 + 1):
                        for cz in range(sz0, sz1 + 1):
                            rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                            rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                            seg = clip_segment_rect(a, b, rx0, rz0, rx1, rz1)
                            if seg is not None:
                                mb = terrain_cells[(cx, cz)]
                                mb.add_wall_seg("road.curb", seg[0], seg[1], GROUND_Y, y + 0.03)
                                mb.add_wall_seg("road.curb", seg[0], seg[1], GROUND_Y, y + 0.03, flip=True)

            # Deterministic urban trees inside mapped parks, gardens, and forests
            if not surveyed_trees_only and mat == "ground.grass" and leisure != "pitch":
                s_area = abs(poly_signed_area(ring))
                if s_area >= 260.0:
                    n_park_trees = min(24, int(s_area / 220.0))
                    px0, px1 = max(2.0, min(xs)), min(TILE_SIZE - 2.0, max(xs))
                    pz0, pz1 = max(2.0, min(zs)), min(TILE_SIZE - 2.0, max(zs))
                    for ti in range(n_park_trees):
                        tx_t = px0 + stable_hash(f"ptx_{sid}_{ti}") * (px1 - px0)
                        tz_t = pz0 + stable_hash(f"ptz_{sid}_{ti}") * (pz1 - pz0)
                        if not point_in_poly_2d((tx_t, tz_t), ring):
                            continue
                        if any(math.hypot(tx_t - ox_t, tz_t - oz_t) < 9.0 for ox_t, oz_t in placed_tree_pts):
                            continue
                        if in_water_or_bridge(tx_t, tz_t, check_bridge=True) or in_station_or_busway(tx_t, tz_t):
                            continue
                        th = 7.0 + stable_hash(f"pth_{sid}_{ti}") * 7.5
                        add_tree_clipped(prop_cells, tx_t, tz_t, th, f"pt_{sid}_{ti}", base_y=PARK_Y + elev_at(ox + tx_t, oz + tz_t))
                        placed_tree_pts.append((tx_t, tz_t))

        # Plaza hero monuments (placed plumb in building_cells at real DEM elevation!)
        if tid == "1_6":
            em = elev_at(ox + 418.6, oz + 535.8)
            add_box_clipped(building_cells, "road.curb", 418.6, 535.8, 2.2, 2.2, em + PLAZA_Y - 1.0, em + PLAZA_Y + 0.55)
            add_box_clipped(building_cells, "road.separator", 418.6, 535.8, 1.0, 1.0, em + PLAZA_Y + 0.55, em + PLAZA_Y + 1.85)
        elif tid == "0_6":
            em = elev_at(ox + 367.5, oz + 437.5)
            # Compact stepped sandstone pedestal + bronze Simón Bolívar statue (never clips diagonally on the sloped plaza!)
            add_box_clipped(building_cells, "road.curb", 367.5, 437.5, 4.4, 4.4, em + PLAZA_Y - 1.2, em + PLAZA_Y + 0.85, yaw=-0.56)
            add_box_clipped(building_cells, "road.tactile", 367.5, 437.5, 2.0, 2.0, em + PLAZA_Y + 0.85, em + PLAZA_Y + 4.1, yaw=-0.56)
            add_cylinder_clipped(building_cells, "station.floor", 367.5, 437.5, 0.52, em + PLAZA_Y + 4.1, em + PLAZA_Y + 6.9, segments=10)
        elif tid == "0_5":
            em = elev_at(ox + 70.1, oz + 614.6)
            add_box_clipped(building_cells, "road.curb", 70.1, 614.6, 5.5, 5.5, em + PLAZA_Y - 1.0, em + PLAZA_Y + 0.5, yaw=0.5)
            add_box_clipped(building_cells, "station.floor", 68.5, 614.6, 3.6, 0.7, em + PLAZA_Y + 0.5, em + PLAZA_Y + 5.2, yaw=0.35)
            add_box_clipped(building_cells, "station.floor", 71.7, 614.6, 3.6, 0.7, em + PLAZA_Y + 0.5, em + PLAZA_Y + 5.2, yaw=-0.35)
            add_box_clipped(building_cells, "station.red", 70.1, 614.6, 1.1, 1.8, em + PLAZA_Y + 0.5, em + PLAZA_Y + 3.4, yaw=0.0)

        # Pre-index building bounding boxes in tile-local coords so footbridge ramps never crash into buildings!
        bldg_aabbs_local = []
        for _fid_b, _ow_b, _iw_b, _tg_b in buildings_by_tile[tid]:
            _xs_b = [p[0] - ox for p in _ow_b]
            _zs_b = [p[1] - oz for p in _ow_b]
            if _xs_b and _zs_b:
                bldg_aabbs_local.append((min(_xs_b) - 1.0, max(_xs_b) + 1.0, min(_zs_b) - 1.0, max(_zs_b) + 1.0))

        def in_building_local(x_l: float, z_l: float) -> bool:
            for bx0, bx1, bz0, bz1 in bldg_aabbs_local:
                if bx0 <= x_l <= bx1 and bz0 <= z_l <= bz1:
                    return True
            return False

        # Pre-index drivable road segments in tile-local coords so untagged footways crossing avenues
        # render as flush painted zebra crosswalks instead of 0.34m raised concrete speedbumps!
        drivable_segs_local = []
        for _wid_r, _wpts_r, _tg_r in ways_by_tile[tid]:
            _hw_r = _tg_r.get("highway", "")
            if _wid_r in TM_BUS_WAY_IDS or _hw_r in ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "trunk_link", "primary_link", "secondary_link"):
                _hw_m = 6.2 if _hw_r in ("motorway", "trunk", "primary") else 4.2
                for _i in range(len(_wpts_r) - 1):
                    drivable_segs_local.append((_wpts_r[_i][0] - ox, _wpts_r[_i][1] - oz, _wpts_r[_i + 1][0] - ox, _wpts_r[_i + 1][1] - oz, _hw_m))

        def crosses_drivable_road(pts_l, margin=0.) -> bool:
            if len(pts_l) < 2:
                return False
            for i in range(len(pts_l) - 1):
                mx = 0.5 * (pts_l[i][0] + pts_l[i + 1][0])
                mz = 0.5 * (pts_l[i][1] + pts_l[i + 1][1])
                for ax, az, bx, bz, width in drivable_segs_local:
                    rad = width + margin
                    if mx < min(ax, bx) - rad or mx > max(ax, bx) + rad or mz < min(az, bz) - rad or mz > max(az, bz) + rad:
                        continue
                    vx, vz = bx - ax, bz - az
                    l2 = vx * vx + vz * vz
                    t = max(0.0, min(1.0, ((mx - ax) * vx + (mz - az) * vz) / l2)) if l2 > 1e-6 else 0.0
                    if math.hypot(mx - (ax + vx * t), mz - (az + vz * t)) < rad:
                        return True
            return False

        # Pre-count footbridge AND vehicular bridge endpoint connectivity so free bridge ends get sloped ramps!
        fb_end_counts: dict[tuple[int, int], int] = defaultdict(int)
        rb_end_counts: dict[tuple[int, int], int] = defaultdict(int)
        for _wid, _wpts, _tags in ways_by_tile[tid]:
            if _tags.get("bridge") in ("yes", "viaduct", "boardwalk") and _tags.get("highway"):
                _hw = _tags["highway"]
                _tgt = fb_end_counts if _hw in ("footway", "steps", "pedestrian", "cycleway", "path") else rb_end_counts
                for _ep in (_wpts[0], _wpts[-1]):
                    _tgt[(int(round(_ep[0] * 0.5)), int(round(_ep[1] * 0.5)))] += 1

        # Roads, TransMilenio busways, pedestrian promenades, barriers (walls/fences/hedges), and linear rivers/canals
        for wid, wpts, tags in ways_by_tile[tid]:
            pts = [(x - ox, z - oz) for x, z in wpts]
            btype = tags.get("barrier", "")
            if btype in ("wall", "retaining_wall", "fence", "hedge", "kerb") and not tags.get("highway"):
                add_osm_barrier(road_cells, pts, btype, wid)
                continue
            ww = tags.get("waterway", "")
            if ww in ("river", "canal", "stream", "drain"):
                w_canal = 5.5 if ww == "river" else (3.0 if ww == "canal" else 1.8)
                wj = stable_hash("water_" + wid) * 0.006
                add_clipped_ribbon(terrain_cells, "station.floor", pts, w_canal, 0.03 + wj)
                add_clipped_ribbon(terrain_cells, "station.glass", pts, w_canal, 0.07 + wj)
                for sg in (1.0, -1.0):
                    add_raised_curb_ribbon(terrain_cells, "road.curb", pts, 0.40, 0.03, 0.44 + wj, center_offset=sg * (w_canal + 0.40), both_sides=True)
                continue
            hw = tags.get("highway", "")
            if not hw:
                continue
            rj = stable_hash("road_" + wid) * 0.008
            is_bridge = tags.get("bridge") in ("yes", "viaduct", "boardwalk")

            if wid in walk_profiles:
                def keepout(x, z):
                    return in_building_local(x, z) or crosses_drivable_road([(x, z), (x, z)], margin=1.7)
                add_network_walk(road_cells, bridge_cells, wid, walk_profiles[wid], tags, ox, oz,
                                 keepout, crosses_drivable_road, walk_cuts.get(wid, ()),
                                 walk_mouths.get(wid), walk_widths.get(wid, WALK_DECK_HALF_WIDTH))
                continue

            if upper_grade and tid == CALLE_92_TILE and wid in CALLE_92_UPPER:
                if wid == CALLE_92_UPPER[0]:
                    add_bridge_structure(
                        bridge_cells, [(x - ox, z - oz) for x, z in upper_span],
                        is_footbridge=False, half_w=5.55, deck_y=6.0,
                        seed_key="rb_" + wid,
                        profile=lambda x, z: upper_grade(x + ox, z + oz),
                    )
                continue

            if is_bridge and hw in ("footway", "steps", "pedestrian", "cycleway", "path"):
                k0 = (int(round(wpts[0][0] * 0.5)), int(round(wpts[0][1] * 0.5)))
                k1 = (int(round(wpts[-1][0] * 0.5)), int(round(wpts[-1][1] * 0.5)))
                add_bridge_structure(
                    bridge_cells,
                    pts,
                    is_footbridge=True,
                    half_w=1.65,
                    deck_y=5.6,
                    seed_key="fb_" + wid,
                    free_start=(fb_end_counts[k0] == 1),
                    free_end=(fb_end_counts[k1] == 1),
                    in_building_fn=in_building_local,
                )
                continue

            if wid in TM_BUS_WAY_IDS:
                is_eje = wid in ("242708697", "242708698", "242708699", "889995785", "979490575", "1550957954", "1222853446", "89118761", "509352039", "1090617086")
                hw_bus = 2.4 if tags.get("oneway") == "alternating" else (1.85 if is_eje else 2.2)
                by = BUSWAY_Y + rj * 0.5
                add_clipped_ribbon(road_cells, "road.busway", pts, hw_bus, by, busway_uv=True, busway_tile_m=9.0)
                for sg in (1.0, -1.0):
                    if is_eje:
                        add_raised_curb_ribbon(road_cells, "road.curb", pts, 0.22, by, CURB_Y + rj * 0.4, center_offset=sg * (hw_bus + 0.22), both_sides=False)
                        if wid not in ("242708697", "242708699") or sg < 0:
                            add_clipped_ribbon(road_cells, "ground.brickPavers", pts, 2.4, PED_Y + rj * 0.3, center_offset=sg * (hw_bus + 2.7))
                    else:
                        # Real 3D raised TransMilenio concrete separator barrier!
                        add_raised_curb_ribbon(road_cells, "road.separator", pts, 0.22, ROAD_Y, SEP_Y + rj * 0.4, center_offset=sg * (hw_bus + 0.22), both_sides=True)
                lane_count = tags.get("lanes", "")
                if lane_count.isascii() and lane_count.isdecimal() and int(lane_count) > 1:
                    add_dashed_markings(road_cells, pts, y=MARKING_Y + rj * 0.3,
                                        dash_len=3.0, gap_len=7.0, half_width=0.07)
                if is_bridge:
                    rk0 = (int(round(wpts[0][0] * 0.5)), int(round(wpts[0][1] * 0.5)))
                    rk1 = (int(round(wpts[-1][0] * 0.5)), int(round(wpts[-1][1] * 0.5)))
                    add_bridge_structure(
                        bridge_cells, pts, is_footbridge=False, half_w=hw_bus + 0.4, deck_y=6.0,
                        seed_key="rb_" + wid, free_start=(rb_end_counts[rk0] == 1), free_end=(rb_end_counts[rk1] == 1),
                    )
            elif hw == "pedestrian":
                is_major_ped = any(k in tags.get("name", "") for k in ("Jiménez", "Carrera 7", "Carrera 6", "Calle 11", "Calle 10"))
                ped_len = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
                if ped_len < 22.0 and crosses_drivable_road(pts):
                    add_dashed_markings(road_cells, pts, y=ROAD_Y + 0.018 + rj * 0.5, dash_len=0.75, gap_len=0.75, half_width=1.45)
                else:
                    w_ped = 4.2 if is_major_ped else 2.8
                    py = PED_Y + rj * 0.5
                    add_clipped_ribbon(road_cells, "ground.brickPavers", pts, w_ped, py)
                    for sg in (1.0, -1.0):
                        add_raised_curb_ribbon(road_cells, "road.curb", pts, 0.18, ROAD_Y, py + 0.015, center_offset=sg * (w_ped + 0.18), both_sides=False)
                    if is_major_ped:
                        add_clipped_ribbon(road_cells, "road.tactile", pts, 0.22, py + 0.008, center_offset=0.0)
            elif hw in ("trunk", "primary", "secondary", "tertiary", "trunk_link", "primary_link", "secondary_link"):
                lanes_n = 2
                if "lanes" in tags:
                    try:
                        lanes_n = max(1, int(tags["lanes"]))
                    except ValueError:
                        pass
                w_road = max(3.4, lanes_n * 1.75)
                mat = "road.trunk" if hw in ("trunk", "primary") else "road.asphalt"
                ry = ROAD_Y + 0.008 + rj
                add_clipped_ribbon(road_cells, mat, pts, w_road, ry)
                for sg in (1.0, -1.0):
                    add_raised_curb_ribbon(road_cells, "road.curb", pts, 0.20, ry, CURB_Y + rj * 0.4, center_offset=sg * (w_road + 0.20), both_sides=False)
                    add_clipped_ribbon(road_cells, "ground.sidewalk", pts, 1.4, PED_Y + rj * 0.4, center_offset=sg * (w_road + 1.80))
                if lanes_n >= 2:
                    add_dashed_markings(road_cells, pts, y=ry + 0.012)
                if is_bridge:
                    rk0 = (int(round(wpts[0][0] * 0.5)), int(round(wpts[0][1] * 0.5)))
                    rk1 = (int(round(wpts[-1][0] * 0.5)), int(round(wpts[-1][1] * 0.5)))
                    add_bridge_structure(
                        bridge_cells, pts, is_footbridge=False, half_w=w_road + 0.3, deck_y=6.0,
                        seed_key="rb_" + wid, free_start=(rb_end_counts[rk0] == 1), free_end=(rb_end_counts[rk1] == 1),
                    )
                else:
                    # Concrete New Jersey highway road walls (+0.82m) along trunk underpasses & expressway dividers
                    if hw in ("trunk", "trunk_link") or tags.get("layer") == "-1":
                        add_raised_curb_ribbon(road_cells, "road.separator", pts, 0.24, ry, ry + 0.82, center_offset=-(w_road + 0.34), both_sides=True)
                    # Sample streetlights on BOTH sides of avenues + double-arm highway poles on trunks!
                    if hw in ("trunk", "primary", "secondary", "tertiary"):
                        p_kind = "highway_double" if hw == "trunk" else ("streetlight" if hw in ("primary", "secondary") else "utility")
                        step_m = 34.0 if hw in ("trunk", "primary") else 38.0
                        sides = (1.0, -1.0) if hw in ("primary", "secondary") else (1.0,)
                        for sg_p in sides:
                            acc_p = 0.0
                            next_p = 14.0 if sg_p > 0 else 28.0
                            for pi in range(len(pts) - 1):
                                pa, pb = pts[pi], pts[pi + 1]
                                dp = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                                if dp < 0.2:
                                    continue
                                ux_p, uz_p = (pb[0] - pa[0]) / dp, (pb[1] - pa[1]) / dp
                                nx_p, nz_p = -uz_p, ux_p
                                pyaw = math.atan2(ux_p, uz_p) if sg_p > 0 else math.atan2(-ux_p, -uz_p)
                                while next_p <= acc_p + dp:
                                    t = (next_p - acc_p) / dp
                                    px_s = pa[0] + (pb[0] - pa[0]) * t + sg_p * nx_p * (w_road + 1.25)
                                    pz_s = pa[1] + (pb[1] - pa[1]) * t + sg_p * nz_p * (w_road + 1.25)
                                    if 6.0 <= px_s <= TILE_SIZE - 6.0 and 6.0 <= pz_s <= TILE_SIZE - 6.0:
                                        pole_candidates.append((px_s, pz_s, pyaw, p_kind))
                                    next_p += step_m
                                acc_p += dp
            elif hw in ("residential", "unclassified", "living_street"):
                w_road = 3.1
                ry = ROAD_Y + rj
                if wid not in planned_way_ids:
                    add_clipped_ribbon(road_cells, "road.asphalt", pts, w_road, ry)
                    for sg in (1.0, -1.0):
                        add_raised_curb_ribbon(road_cells, "road.curb", pts, 0.16, ry, CURB_Y - 0.01 + rj * 0.4, center_offset=sg * (w_road + 0.16), both_sides=False)
                        add_clipped_ribbon(road_cells, "ground.sidewalk", pts, 1.1, PED_Y - 0.01 + rj * 0.4, center_offset=sg * (w_road + 1.42))
                # Concrete utility poles (for Bogotá overhead power lines!) every 42m along residential streets
                acc_p = 0.0
                next_p = 20.0
                for pi in range(len(pts) - 1):
                    pa, pb = pts[pi], pts[pi + 1]
                    dp = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                    if dp < 0.2:
                        continue
                    ux_p, uz_p = (pb[0] - pa[0]) / dp, (pb[1] - pa[1]) / dp
                    nx_p, nz_p = -uz_p, ux_p
                    pyaw = math.atan2(ux_p, uz_p)
                    while next_p <= acc_p + dp:
                        t = (next_p - acc_p) / dp
                        px_s = pa[0] + (pb[0] - pa[0]) * t + nx_p * (w_road + 1.15)
                        pz_s = pa[1] + (pb[1] - pa[1]) * t + nz_p * (w_road + 1.15)
                        if 6.0 <= px_s <= TILE_SIZE - 6.0 and 6.0 <= pz_s <= TILE_SIZE - 6.0:
                            pole_candidates.append((px_s, pz_s, pyaw, "utility"))
                        next_p += 42.0
                    acc_p += dp
            elif hw == "service":
                add_clipped_ribbon(road_cells, "road.asphalt", pts, 2.0, ROAD_Y - 0.015 + rj)
            elif hw in ("footway", "steps", "cycleway"):
                # NEVER extrude street crosswalks (tagged OR untagged footways crossing drivable avenues!) as 0.34m concrete speedbumps!
                if tags.get("footway") == "crossing" or "crossing" in tags or tags.get("cycleway") == "crossing" or crosses_drivable_road(pts):
                    add_dashed_markings(road_cells, pts, y=ROAD_Y + 0.018 + rj * 0.5, dash_len=0.75, gap_len=0.75, half_width=1.25)
                elif hw == "cycleway":
                    add_clipped_ribbon(road_cells, "ground.brickPavers", pts, 1.35, PED_Y - 0.015 + rj)
                else:
                    add_clipped_ribbon(road_cells, "ground.sidewalk", pts, 1.25, PED_Y - 0.015 + rj)

        for center, outline in walk_landings:
            add_walk_landing(bridge_cells, center, outline, ox, oz)

        # Buildings & building colliders
        colliders = []
        for cx in range(8):
            for cz in range(8):
                colliders.append(
                    {
                        "id": f"col-{tid}-ground-{cx}_{cz}",
                        "feature": f"ground-{tid}-{cx}_{cz}",
                        "kind": "ground",
                        "localCenter": [cx * 80 + 40.0, round(ROAD_Y - 0.5, 2), cz * 80 + 40.0],
                        "halfExtents": [40.0, 0.5, 40.0],
                        "rotationYXZ": [0.0, 0.0, 0.0],
                    }
                )

        seen_col_ids = set()
        for fid, outer_w, inners_w, tags in buildings_by_tile[tid]:
            if fid.startswith("w") and (survey := surveyed_roofs.get(fid[1:])) is not None:
                if survey["tile"] != tid:
                    raise ValueError(f"{fid}: surveyed roof crosses into {tid} from {survey['tile']}")
                colliders.extend(add_open_roof(building_cells, fid, outer_w, tags, survey, ox, oz, tid))
                continue
            add_building_to_tile(building_cells, fid, outer_w, inners_w, tags, ox, oz)
            ring_l = clean_ring([(x - ox, z - oz) for x, z in outer_w], 0.15)
            if len(ring_l) >= 3:
                xs, zs = [p[0] for p in ring_l], [p[1] for p in ring_l]
                bcx, bcz = sum(xs) / len(xs), sum(zs) / len(zs)
                # Own building collider in the tile containing its centroid!
                if 0.0 <= bcx < TILE_SIZE and 0.0 <= bcz < TILE_SIZE:
                    if fid == 'w58868750':
                        colliders.extend(templete_colliders(tid, bcx, bcz, GROUND_Y + elev_at(ox + bcx, oz + bcz)))
                        continue
                    area = abs(poly_signed_area(ring_l))
                    bx0, bx1 = max(0.05, min(xs)), min(TILE_SIZE - 0.05, max(xs))
                    bz0, bz1 = max(0.05, min(zs)), min(TILE_SIZE - 0.05, max(zs))
                    large = bx1 - bx0 >= 6.0 and bz1 - bz0 >= 6.0 and (tags.get("name") or area >= 450.0)
                    rendered_small = include_small_building_colliders and area >= 6.0
                    if large or rendered_small:
                        h, *_ = estimate_building_style(fid, tags, bcx + ox, bcz + oz, area)
                        hx = min(0.42 * (bx1 - bx0), bcx - 0.05, TILE_SIZE - 0.05 - bcx)
                        hz = min(0.42 * (bz1 - bz0), bcz - 0.05, TILE_SIZE - 0.05 - bcz)
                        cid = f"col-{tid}-bldg-{fid}"
                        minimum = 0.1 if rendered_small else 1.5
                        if hx >= minimum and hz >= minimum and cid not in seen_col_ids:
                            seen_col_ids.add(cid)
                            colliders.append(
                                {
                                    "id": cid,
                                    "feature": f"osm-{fid}",
                                    "kind": "building",
                                    "localCenter": [round(bcx, 2), round(elev_at(ox + bcx, oz + bcz) + h * 0.5, 2), round(bcz, 2)],
                                    "halfExtents": [round(hx, 2), round(h * 0.5, 2), round(hz, 2)],
                                    "rotationYXZ": [0.0, 0.0, 0.0],
                                }
                            )

        # Surveyed OSM natural=tree nodes in this tile (deduplicated >= 4.5m spacing)
        for nid, wx, wz in trees_by_tile[tid]:
            tx_l, tz_l = wx - ox, wz - oz
            if not (2.0 <= tx_l <= TILE_SIZE - 2.0 and 2.0 <= tz_l <= TILE_SIZE - 2.0):
                continue
            if any(math.hypot(tx_l - ox_t, tz_l - oz_t) < 4.5 for ox_t, oz_t in placed_tree_pts):
                continue
            if in_station_or_busway(tx_l, tz_l):
                continue
            if in_water_or_bridge(tx_l, tz_l, check_bridge=True):
                continue
            th = 6.5 + stable_hash("tree_" + nid) * 9.0
            add_tree_clipped(prop_cells, tx_l, tz_l, th, "osm_" + nid, base_y=GROUND_Y + elev_at(wx, wz))
            placed_tree_pts.append((tx_l, tz_l))

        # Open concrete + steel-railed connecting walkways between consecutive wagons of multi-wagon stations
        # (matching scene_game.html lines 618-623!)
        if tid in auto_wagons_by_tile:
            by_st: dict[str, list[dict]] = defaultdict(list)
            for wag in auto_wagons_by_tile[tid]:
                by_st[wag["stationName"]].append(wag)
            for st_name, wlist in by_st.items():
                if len(wlist) < 2:
                    continue
                for wi in range(len(wlist) - 1):
                    a_end = (wlist[wi]["endWorld"][0] - ox, wlist[wi]["endWorld"][1] - oz)
                    b_start = (wlist[wi + 1]["startWorld"][0] - ox, wlist[wi + 1]["startWorld"][1] - oz)
                    gap = math.hypot(b_start[0] - a_end[0], b_start[1] - a_end[1])
                    if 2.0 <= gap <= 45.0:
                        wpts_lk = [a_end, b_start]
                        add_clipped_ribbon(bridge_cells, "station.floor", wpts_lk, 1.7, STATION_FLOOR_Y)
                        for sg in (1.0, -1.0):
                            add_raised_curb_ribbon(bridge_cells, "road.separator", wpts_lk, 0.14, ROAD_Y, STATION_FLOOR_Y, center_offset=sg * 1.65, both_sides=False)
                            add_raised_curb_ribbon(bridge_cells, "station.steel", wpts_lk, 0.04, STATION_FLOOR_Y + 0.92, STATION_FLOOR_Y + 1.02, center_offset=sg * 1.65, both_sides=True)
                            add_raised_curb_ribbon(bridge_cells, "station.steel", wpts_lk, 0.04, STATION_FLOOR_Y + 0.48, STATION_FLOOR_Y + 0.56, center_offset=sg * 1.65, both_sides=True)

        # Drape terrain, roads, curbs, separators, canals, and bridges onto real Copernicus DEM!
        for builders in (terrain_cells, road_cells, bridge_cells):
            for mb in builders.values():
                if mb.triangle_count() > 0:
                    mb.drape_dem(ox, oz)

        # Planned pavement already contains the surveyed DEM and its off-axis slope.
        for (cx, cz), builder in road_cells.items():
            if faces := planned_road_cells.get((tid, cx, cz)):
                emit_planned_road_cell(builder, faces, cx, cz, ox, oz)

        # Write per-cell GLB files
        geometry_entries = []
        cell_tri_totals = defaultdict(int)
        for role, builders in (
            ("terrain", terrain_cells),
            ("road", road_cells),
            ("building", building_cells),
            ("bridge", bridge_cells),
            ("prop", prop_cells),
        ):
            for cx in range(8):
                for cz in range(8):
                    mb = builders[(cx, cz)]
                    if mb.triangle_count() == 0:
                        continue
                    fname = f"{role}_{cx}_{cz}.glb"
                    mats, tris = mb.write_glb(out_dir / fname, mat_colors)
                    cell_tri_totals[(cx, cz)] += tris
                    geometry_entries.append(
                        {
                            "file": fname,
                            "role": role,
                            "source": src_tag,
                            "coverage": f"c{tid}_{cx}_{cz}",
                            "materials": mats,
                        }
                    )

        # Coverage patches (all 64 surveyed cells)
        coverage_entries = [
            {"id": f"c{tid}_{cx}_{cz}", "cell": [cx, cz], "boundsXZ": [cx * 80, cz * 80, (cx + 1) * 80, (cz + 1) * 80], "source": src_tag}
            for cx in range(8)
            for cz in range(8)
        ]

        # Placements & Boarding per tile
        placements = []
        boarding = []
        tlanes = per_tile_lanes[tid]

        def find_bus_lane(prefix: str) -> str:
            return next(l["id"] for l in tlanes if l["kind"] == "bus-lane" and prefix in l["id"])

        if tid == "1_6":
            st_px = round(50.05 + 7.0 * mo_fx, 2)
            st_pz = round(89.745 + 7.0 * mo_fz, 2)
            placements.append(
                {
                    "id": "station-tm0120",
                    "asset": "station.standard",
                    "localPosition": [st_px, STATION_FLOOR_Y, st_pz],
                    "yaw": mo_yaw,
                    "source": f"{src_tag}; OSM way 509352040 (Estación Museo del Oro, TM0120); Wikimedia File:BOG2561.jpg",
                    "parameters": {"len": 44.3, "fit": True, "fare": True, "name": "Museo del Oro", "wagon": 1, "doorBays": [2, 6, 10, 13], "endWall": True, "startWall": False, "roof": True, "wall": "glass"},
                }
            )
            colliders.append(
                {
                    "id": "col-1_6-platform-tm0120",
                    "feature": "station-tm0120",
                    "kind": "platform",
                    "localCenter": [72.05, round(STATION_FLOOR_Y * 0.5, 2), 102.96],
                    "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 25.6],
                    "rotationYXZ": [0.0, mo_yaw, 0.0],
                }
            )
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0120-eb",
                        "station": "station-tm0120",
                        "lane": find_bus_lane("tm-eje-eb"),
                        "vehiclePosition": [round(mo_eb_w[0] - ox, 2), BUSWAY_Y, round(mo_eb_w[1] - oz, 2)],
                        "doorPosition": [round(72.05 - 2.5 * mo_fz, 2), STATION_FLOOR_Y, round(102.96 + 2.5 * mo_fx, 2)],
                        "yaw": mo_yaw,
                    },
                    {
                        "id": "boarding-tm0120-wb",
                        "station": "station-tm0120",
                        "lane": find_bus_lane("tm-eje-wb"),
                        "vehiclePosition": [round(mo_wb_w[0] - ox, 2), BUSWAY_Y, round(mo_wb_w[1] - oz, 2)],
                        "doorPosition": [round(72.05 + 2.5 * mo_fz, 2), STATION_FLOOR_Y, round(102.96 - 2.5 * mo_fx, 2)],
                        "yaw": round(mo_yaw - math.pi, 4),
                    },
                ]
            )

        elif tid == "1_5":
            # Estación Las Aguas (OSM REL 20054597, ref TM0121)
            la_px = round(553.5 + 7.0 * la_fx, 2)
            la_pz = round(604.9 + 7.0 * la_fz, 2)
            placements.append(
                {
                    "id": "station-tm0121",
                    "asset": "station.standard",
                    "localPosition": [la_px, STATION_FLOOR_Y, la_pz],
                    "yaw": la_yaw,
                    "source": f"{src_tag}; OSM relation 20054597 (Estación Las Aguas, TM0121); Wikimedia File:2019 Bogotá - Estación Las Aguas de Transmilenio.jpg",
                    "parameters": {"len": 45.9, "fit": True, "fare": True, "name": "Las Aguas", "wagon": 1, "doorBays": [2, 6, 10, 13], "endWall": True, "startWall": False, "roof": True, "wall": "glass"},
                }
            )
            colliders.append(
                {
                    "id": "col-1_5-platform-tm0121",
                    "feature": "station-tm0121",
                    "kind": "platform",
                    "localCenter": [la_mid_l[0], round(STATION_FLOOR_Y * 0.5, 2), la_mid_l[1]],
                    "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 26.2],
                    "rotationYXZ": [0.0, la_yaw, 0.0],
                }
            )
            boarding.append(
                {
                    "id": "boarding-tm0121-nb",
                    "station": "station-tm0121",
                    "lane": find_bus_lane("tm-eje-eb"),
                    "vehiclePosition": [la_bus_l[0], BUSWAY_Y, la_bus_l[1]],
                    "doorPosition": [la_door_l[0], STATION_FLOOR_Y, la_door_l[1]],
                    "yaw": la_yaw,
                }
            )

        elif tid == "0_6":
            # Estación San Victorino (OSM REL 19455447, ref TM0138 — 3 wagons on Carrera 10 trunk!)
            for wid_st, wag_num, p_start, p_end in sv_wagons:
                px = round(p_start[0] + 7.0 * sv_fx, 2)
                pz = round(p_start[1] + 7.0 * sv_fz, 2)
                mx_s = round(0.5 * (p_start[0] + p_end[0]), 2)
                mz_s = round(0.5 * (p_start[1] + p_end[1]), 2)
                placements.append(
                    {
                        "id": wid_st,
                        "asset": "station.standard",
                        "localPosition": [px, STATION_FLOOR_Y, pz],
                        "yaw": sv_yaw,
                        "source": f"{src_tag}; OSM relation 19455447 (Estación San Victorino, TM0138, Vagón {wag_num})",
                        "parameters": {"len": 40.7, "fit": True, "fare": wag_num == 1, "name": "San Victorino", "wagon": wag_num, "doorBays": [2, 6, 10], "endWall": wag_num == 3, "startWall": False, "roof": True, "wall": "louvre"},
                    }
                )
                colliders.append(
                    {
                        "id": f"col-0_6-platform-{wid_st}",
                        "feature": wid_st,
                        "kind": "platform",
                        "localCenter": [mx_s, round(STATION_FLOOR_Y * 0.5, 2), mz_s],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 23.8],
                        "rotationYXZ": [0.0, sv_yaw, 0.0],
                    }
                )
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0138-nb",
                        "station": "station-tm0138-w2",
                        "lane": find_bus_lane("tm-kr10-nb"),
                        "vehiclePosition": [round(sv_nb_bus_w[0] - ox, 2), BUSWAY_Y, round(sv_nb_bus_w[1] - oz, 2)],
                        "doorPosition": [round(sv_w2_mid[0] + 2.5 * (-sv_fz), 2), STATION_FLOOR_Y, round(sv_w2_mid[1] + 2.5 * sv_fx, 2)],
                        "yaw": sv_yaw,
                    },
                    {
                        "id": "boarding-tm0138-sb",
                        "station": "station-tm0138-w2",
                        "lane": find_bus_lane("tm-kr10-sb"),
                        "vehiclePosition": [round(sv_sb_bus_w[0] - ox, 2), BUSWAY_Y, round(sv_sb_bus_w[1] - oz, 2)],
                        "doorPosition": [round(sv_w2_mid[0] - 2.5 * (-sv_fz), 2), STATION_FLOOR_Y, round(sv_w2_mid[1] - 2.5 * sv_fx, 2)],
                        "yaw": sv_sb_yaw,
                    },
                ]
            )

        elif tid == "0_5":
            # 1. Estación Avenida Jiménez (Calle 13, way 1020154766, TM0071)
            aj_px = round(47.1 + 7.0 * aj_fx, 2)
            aj_pz = round(546.3 + 7.0 * aj_fz, 2)
            placements.append(
                {
                    "id": "station-tm0071-c13",
                    "asset": "station.standard",
                    "localPosition": [aj_px, STATION_FLOOR_Y, aj_pz],
                    "yaw": aj_yaw,
                    "source": f"{src_tag}; OSM relation 21411580 / way 1020154766 (Estación Av. Jiménez Calle 13, TM0071); Wikimedia File:Ac Caracas Est Av Jiménez, extremo sur.JPG",
                    "parameters": {"len": 49.0, "fit": True, "fare": True, "name": "Av. Jiménez", "wagon": 1, "doorBays": [2, 6, 10, 14], "endWall": True, "startWall": False, "roof": True, "wall": "louvre"},
                }
            )
            colliders.append(
                {
                    "id": "col-0_5-platform-tm0071-c13",
                    "feature": "station-tm0071-c13",
                    "kind": "platform",
                    "localCenter": [aj_mid_l[0], round(STATION_FLOOR_Y * 0.5, 2), aj_mid_l[1]],
                    "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 28.0],
                    "rotationYXZ": [0.0, aj_yaw, 0.0],
                }
            )
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0071-eb",
                        "station": "station-tm0071-c13",
                        "lane": find_bus_lane("tm-eje-eb"),
                        "vehiclePosition": [aj_eb_l[0], BUSWAY_Y, aj_eb_l[1]],
                        "doorPosition": [round(aj_mid_l[0] - 2.5 * aj_fz, 2), STATION_FLOOR_Y, round(aj_mid_l[1] + 2.5 * aj_fx, 2)],
                        "yaw": aj_yaw,
                    },
                    {
                        "id": "boarding-tm0071-wb",
                        "station": "station-tm0071-c13",
                        "lane": find_bus_lane("tm-eje-wb"),
                        "vehiclePosition": [aj_wb_l[0], BUSWAY_Y, aj_wb_l[1]],
                        "doorPosition": [round(aj_mid_l[0] + 2.5 * aj_fz, 2), STATION_FLOOR_Y, round(aj_mid_l[1] - 2.5 * aj_fx, 2)],
                        "yaw": round(aj_yaw - math.pi, 4),
                    },
                ]
            )

            # 2. Estación Las Nieves (REL 18583150, TM0137 — 2 wagons on Carrera 10)
            for wid_st, wag_num, p_start, p_end in ln_wagons:
                px = round(p_start[0] + 7.0 * ln_fx, 2)
                pz = round(p_start[1] + 7.0 * ln_fz, 2)
                mx_s = round(0.5 * (p_start[0] + p_end[0]), 2)
                mz_s = round(0.5 * (p_start[1] + p_end[1]), 2)
                placements.append(
                    {
                        "id": wid_st,
                        "asset": "station.standard",
                        "localPosition": [px, STATION_FLOOR_Y, pz],
                        "yaw": ln_yaw,
                        "source": f"{src_tag}; OSM relation 18583150 (Estación Las Nieves, TM0137, Vagón {wag_num})",
                        "parameters": {"len": 42.9, "fit": True, "fare": wag_num == 1, "name": "Las Nieves", "wagon": wag_num, "doorBays": [2, 6, 10], "endWall": wag_num == 2, "startWall": False, "roof": True, "wall": "louvre"},
                    }
                )
                colliders.append(
                    {
                        "id": f"col-0_5-platform-{wid_st}",
                        "feature": wid_st,
                        "kind": "platform",
                        "localCenter": [mx_s, round(STATION_FLOOR_Y * 0.5, 2), mz_s],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 24.9],
                        "rotationYXZ": [0.0, ln_yaw, 0.0],
                    }
                )
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0137-nb",
                        "station": "station-tm0137-w1",
                        "lane": find_bus_lane("tm-kr10-nb"),
                        "vehiclePosition": [ln_nb_l[0], BUSWAY_Y, ln_nb_l[1]],
                        "doorPosition": [round(ln_w1_mid[0] + 2.5 * (-ln_fz), 2), STATION_FLOOR_Y, round(ln_w1_mid[1] + 2.5 * ln_fx, 2)],
                        "yaw": ln_yaw,
                    },
                    {
                        "id": "boarding-tm0137-sb",
                        "station": "station-tm0137-w1",
                        "lane": find_bus_lane("tm-kr10-sb"),
                        "vehiclePosition": [ln_sb_l[0], BUSWAY_Y, ln_sb_l[1]],
                        "doorPosition": [round(ln_w1_mid[0] - 2.5 * (-ln_fz), 2), STATION_FLOOR_Y, round(ln_w1_mid[1] - 2.5 * ln_fx, 2)],
                        "yaw": round(ln_yaw - math.pi, 4),
                    },
                ]
            )

            # 3. Estación Calle 19 (REL 20054932 — 2 wagons on Avenida Caracas trunk)
            for wid_st, wag_num, p_start, p_end in c19_wagons:
                px = round(p_start[0] + 7.0 * c19_fx, 2)
                pz = round(p_start[1] + 7.0 * c19_fz, 2)
                mx_s = round(0.5 * (p_start[0] + p_end[0]), 2)
                mz_s = round(0.5 * (p_start[1] + p_end[1]), 2)
                placements.append(
                    {
                        "id": wid_st,
                        "asset": "station.standard",
                        "localPosition": [px, STATION_FLOOR_Y, pz],
                        "yaw": c19_yaw,
                        "source": f"{src_tag}; OSM relation 20054932 (Estación Calle 19, Vagón {wag_num})",
                        "parameters": {"len": 54.0, "fit": True, "fare": wag_num == 1, "name": "Calle 19", "wagon": wag_num, "doorBays": [2, 6, 10, 14], "endWall": False, "startWall": False, "roof": True, "wall": "louvre"},
                    }
                )
                colliders.append(
                    {
                        "id": f"col-0_5-platform-{wid_st}",
                        "feature": wid_st,
                        "kind": "platform",
                        "localCenter": [mx_s, round(STATION_FLOOR_Y * 0.5, 2), mz_s],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 30.0],
                        "rotationYXZ": [0.0, c19_yaw, 0.0],
                    }
                )
            boarding.extend(
                [
                    {
                        "id": "boarding-c19-nb",
                        "station": "station-c19-w2",
                        "lane": find_bus_lane("tm-caracas-nb"),
                        "vehiclePosition": [c19_nb_l[0], BUSWAY_Y, c19_nb_l[1]],
                        "doorPosition": [round(c19_w2_mid[0] + 2.5 * (-c19_fz), 2), STATION_FLOOR_Y, round(c19_w2_mid[1] + 2.5 * c19_fx, 2)],
                        "yaw": c19_yaw,
                    },
                    {
                        "id": "boarding-c19-sb",
                        "station": "station-c19-w2",
                        "lane": find_bus_lane("tm-caracas-sb"),
                        "vehiclePosition": [c19_sb_l[0], BUSWAY_Y, c19_sb_l[1]],
                        "doorPosition": [round(c19_w2_mid[0] - 2.5 * (-c19_fz), 2), STATION_FLOOR_Y, round(c19_w2_mid[1] - 2.5 * c19_fx, 2)],
                        "yaw": round(c19_yaw - math.pi, 4),
                    },
                ]
            )

        elif tid == "1_4":
            # Estación San Diego (REL 18583152, TM0136 — 2 wagons on Carrera 10)
            sd_wagons = [
                ("station-tm0136-w1", 1, (177.25, 394.81), (203.09, 350.72), 44.1, 2.6115),
                ("station-tm0136-w2", 2, (245.17, 273.44), (267.42, 227.46), 44.1, 2.6907),
            ]
            for wid_st, wag_num, p_start, p_end, st_len, wyaw in sd_wagons:
                fx, fz = math.sin(wyaw), math.cos(wyaw)
                px, pz = round(p_start[0] + 7.0 * fx, 2), round(p_start[1] + 7.0 * fz, 2)
                mx_s, mz_s = round(0.5 * (p_start[0] + p_end[0]), 2), round(0.5 * (p_start[1] + p_end[1]), 2)
                placements.append(
                    {
                        "id": wid_st,
                        "asset": "station.standard",
                        "localPosition": [px, STATION_FLOOR_Y, pz],
                        "yaw": wyaw,
                        "source": f"{src_tag}; OSM relation 18583152 (Estación San Diego, TM0136, Vagón {wag_num}); Wikimedia File:Bogotá - San Diego estación TransMilenio.JPG",
                        "parameters": {"len": st_len, "fit": True, "fare": wag_num == 1, "name": "San Diego", "wagon": wag_num, "doorBays": [2, 6, 10], "endWall": wag_num == 2, "startWall": False, "roof": True, "wall": "louvre"},
                    }
                )
                colliders.append(
                    {
                        "id": f"col-1_4-platform-{wid_st}",
                        "feature": wid_st,
                        "kind": "platform",
                        "localCenter": [mx_s, round(STATION_FLOOR_Y * 0.5, 2), mz_s],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 25.5],
                        "rotationYXZ": [0.0, wyaw, 0.0],
                    }
                )
            sd_fx, sd_fz = math.sin(2.6115), math.cos(2.6115)
            sd_mid = (190.17, 372.76)
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0136-nb",
                        "station": "station-tm0136-w1",
                        "lane": find_bus_lane("tm-kr10-nb"),
                        "vehiclePosition": [round(sd_mid[0] + 3.92 * (-sd_fz), 2), BUSWAY_Y, round(sd_mid[1] + 3.92 * sd_fx, 2)],
                        "doorPosition": [round(sd_mid[0] + 2.5 * (-sd_fz), 2), STATION_FLOOR_Y, round(sd_mid[1] + 2.5 * sd_fx, 2)],
                        "yaw": 2.6115,
                    },
                    {
                        "id": "boarding-tm0136-sb",
                        "station": "station-tm0136-w1",
                        "lane": find_bus_lane("tm-kr10-sb"),
                        "vehiclePosition": [round(sd_mid[0] - 3.92 * (-sd_fz), 2), BUSWAY_Y, round(sd_mid[1] - 3.92 * sd_fx, 2)],
                        "doorPosition": [round(sd_mid[0] - 2.5 * (-sd_fz), 2), STATION_FLOOR_Y, round(sd_mid[1] - 2.5 * sd_fx, 2)],
                        "yaw": round(2.6115 - math.pi, 4),
                    },
                ]
            )

        elif tid == "1_3":
            # Estación Calle 26 (REL 20048152, TM0010 — 2 wagons on Av. Caracas)
            c26_wagons = [
                ("station-tm0010-w1", 1, (107.85, 388.06), (132.21, 341.54), 45.5, 2.6592),
                ("station-tm0010-w2", 2, (151.23, 304.26), (179.34, 250.44), 53.7, 2.6603),
            ]
            for wid_st, wag_num, p_start, p_end, st_len, wyaw in c26_wagons:
                fx, fz = math.sin(wyaw), math.cos(wyaw)
                px, pz = round(p_start[0] + 7.0 * fx, 2), round(p_start[1] + 7.0 * fz, 2)
                mx_s, mz_s = round(0.5 * (p_start[0] + p_end[0]), 2), round(0.5 * (p_start[1] + p_end[1]), 2)
                placements.append(
                    {
                        "id": wid_st,
                        "asset": "station.standard",
                        "localPosition": [px, STATION_FLOOR_Y, pz],
                        "yaw": wyaw,
                        "source": f"{src_tag}; OSM relation 20048152 (Estación Calle 26, TM0010, Vagón {wag_num}); Wikimedia File:2019 Bogotá-Estación de TransMilenio Calle 26.jpg",
                        "parameters": {"len": st_len, "fit": True, "fare": wag_num == 1, "name": "Calle 26", "wagon": wag_num, "doorBays": [2, 6, 10, 14], "endWall": wag_num == 2, "startWall": False, "roof": True, "wall": "louvre"},
                    }
                )
                colliders.append(
                    {
                        "id": f"col-1_3-platform-{wid_st}",
                        "feature": wid_st,
                        "kind": "platform",
                        "localCenter": [mx_s, round(STATION_FLOOR_Y * 0.5, 2), mz_s],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), round((st_len + 7.0) * 0.5, 2)],
                        "rotationYXZ": [0.0, wyaw, 0.0],
                    }
                )
            c26_fx, c26_fz = math.sin(2.6592), math.cos(2.6592)
            c26_mid = (120.03, 364.80)
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0010-nb",
                        "station": "station-tm0010-w1",
                        "lane": find_bus_lane("tm-c26-caracas-nb"),
                        "vehiclePosition": [round(c26_mid[0] + 3.92 * (-c26_fz), 2), BUSWAY_Y, round(c26_mid[1] + 3.92 * c26_fx, 2)],
                        "doorPosition": [round(c26_mid[0] + 2.5 * (-c26_fz), 2), STATION_FLOOR_Y, round(c26_mid[1] + 2.5 * c26_fx, 2)],
                        "yaw": 2.6592,
                    },
                    {
                        "id": "boarding-tm0010-sb",
                        "station": "station-tm0010-w1",
                        "lane": find_bus_lane("tm-c26-caracas-sb"),
                        "vehiclePosition": [round(c26_mid[0] - 3.92 * (-c26_fz), 2), BUSWAY_Y, round(c26_mid[1] - 3.92 * c26_fx, 2)],
                        "doorPosition": [round(c26_mid[0] - 2.5 * (-c26_fz), 2), STATION_FLOOR_Y, round(c26_mid[1] - 2.5 * c26_fx, 2)],
                        "yaw": round(2.6592 - math.pi, 4),
                    },
                ]
            )

        elif tid == "0_2":
            # Estación Centro Memoria (REL 19135796, TM0123 — 2 wagons on Avenida El Dorado / Calle 26)
            cm_wagons = [
                ("station-tm0123-w1", 1, (286.80, 464.14), (317.98, 508.97), 47.6, 0.6078),
                ("station-tm0123-w2", 2, (333.84, 530.70), (365.06, 575.48), 47.6, 0.6090),
            ]
            for wid_st, wag_num, p_start, p_end, st_len, wyaw in cm_wagons:
                fx, fz = math.sin(wyaw), math.cos(wyaw)
                px, pz = round(p_start[0] + 7.0 * fx, 2), round(p_start[1] + 7.0 * fz, 2)
                mx_s, mz_s = round(0.5 * (p_start[0] + p_end[0]), 2), round(0.5 * (p_start[1] + p_end[1]), 2)
                placements.append(
                    {
                        "id": wid_st,
                        "asset": "station.standard",
                        "localPosition": [px, STATION_FLOOR_Y, pz],
                        "yaw": wyaw,
                        "source": f"{src_tag}; OSM relation 19135796 (Estación Centro Memoria, TM0123, Vagón {wag_num}); Wikimedia File:2018 Bogotá estación Centro Memoria de Transmilenio avenida calle 26.jpg",
                        "parameters": {"len": st_len, "fit": True, "fare": wag_num == 1, "name": "Centro Memoria", "wagon": wag_num, "doorBays": [2, 6, 10, 14], "endWall": wag_num == 2, "startWall": False, "roof": True, "wall": "louvre"},
                    }
                )
                colliders.append(
                    {
                        "id": f"col-0_2-platform-{wid_st}",
                        "feature": wid_st,
                        "kind": "platform",
                        "localCenter": [mx_s, round(STATION_FLOOR_Y * 0.5, 2), mz_s],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 27.3],
                        "rotationYXZ": [0.0, wyaw, 0.0],
                    }
                )
            cm_fx, cm_fz = math.sin(0.6078), math.cos(0.6078)
            cm_mid = (302.39, 486.55)
            # SE-bound (yaw=+0.6078): platform on bus's left (+X_bus = (cm_fz, -cm_fx) = ENE) -> bus sits on WSW (-cm_fz, +cm_fx)
            boarding.extend(
                [
                    {
                        "id": "boarding-tm0123-se",
                        "station": "station-tm0123-w1",
                        "lane": find_bus_lane("tm-eldorado-se"),
                        "vehiclePosition": [round(cm_mid[0] - 3.92 * cm_fz, 2), BUSWAY_Y, round(cm_mid[1] + 3.92 * cm_fx, 2)],
                        "doorPosition": [round(cm_mid[0] - 2.5 * cm_fz, 2), STATION_FLOOR_Y, round(cm_mid[1] + 2.5 * cm_fx, 2)],
                        "yaw": 0.6078,
                    },
                    {
                        "id": "boarding-tm0123-nw",
                        "station": "station-tm0123-w1",
                        "lane": find_bus_lane("tm-eldorado-nw"),
                        "vehiclePosition": [round(cm_mid[0] + 3.92 * cm_fz, 2), BUSWAY_Y, round(cm_mid[1] - 3.92 * cm_fx, 2)],
                        "doorPosition": [round(cm_mid[0] + 2.5 * cm_fz, 2), STATION_FLOOR_Y, round(cm_mid[1] - 2.5 * cm_fx, 2)],
                        "yaw": round(0.6078 - math.pi, 4),
                    },
                ]
            )

        elif tid in auto_wagons_by_tile:
            # Auto-placed stations from sector spec.json (with flush boarding & seam occupiedTiles!)
            bus_lanes_in_tile = [l for l in tlanes if l["kind"] == "bus-lane"]
            station_boarded = set()
            for wag in auto_wagons_by_tile[tid]:
                wwid = wag["wayId"]
                st_name = wag["stationName"]
                wyaw = max(-math.pi, min(math.pi, round(wag["yawRad"], 4)))
                fx, fz = math.sin(wyaw), math.cos(wyaw)
                cx_l = round(wag["centerWorld"][0] - ox, 2)
                cz_l = round(wag["centerWorld"][1] - oz, 2)
                sx_l = wag["startWorld"][0] - ox
                sz_l = wag["startWorld"][1] - oz
                st_len = max(18.0, round(wag["lengthM"], 1))

                # Place pivot cleanly inside [1, 639] x [1, 639]
                piv_x = round(sx_l + 7.0 * fx, 2)
                piv_z = round(sz_l + 7.0 * fz, 2)
                use_fare = wag["wagonNum"] == 1
                if not (0.5 <= piv_x <= TILE_SIZE - 0.5 and 0.5 <= piv_z <= TILE_SIZE - 0.5):
                    piv_x = round(max(1.0, min(TILE_SIZE - 1.0, cx_l)), 2)
                    piv_z = round(max(1.0, min(TILE_SIZE - 1.0, cz_l)), 2)
                    use_fare = False

                occ_tiles = sorted({
                    tile_id_for_world(wag["startWorld"][0], wag["startWorld"][1]),
                    tile_id_for_world(wag["endWorld"][0], wag["endWorld"][1]),
                } - {tid})

                fid_st = f"station-{tid}-w{wwid}"
                eff_len = round(max(14.0, st_len - (7.0 if use_fare else 0.0)), 1)
                nb_bays = max(3, int(eff_len / 2.88 + 1e-6))
                door_bays = [1, 4, nb_bays - 5, nb_bays - 2] if nb_bays >= 11 else ([1, 4] if nb_bays >= 6 else [1])
                p_entry = {
                    "id": fid_st,
                    "asset": "station.standard",
                    "localPosition": [piv_x, STATION_FLOOR_Y, piv_z],
                    "yaw": wyaw,
                    "source": f"{src_tag}; OSM way {wwid} ({st_name}, {wag['ref']})",
                    "parameters": {
                        "len": eff_len,
                        "fit": True,
                        "fare": use_fare,
                        "name": st_name,
                        "wagon": wag["wagonNum"],
                        "doorBays": door_bays,
                        "endWall": wag["wagonNum"] == wag["totalWagons"],
                        "startWall": False,
                        "roof": True,
                        "wall": "louvre",
                    },
                }
                if occ_tiles:
                    p_entry["occupiedTiles"] = occ_tiles
                placements.append(p_entry)

                # Platform collider (half-length clamped so footprint intersects home tile cleanly)
                hl = max(4.0, round(st_len * 0.5, 2))
                col_cx = round(max(2.5, min(TILE_SIZE - 2.5, cx_l)), 2)
                col_cz = round(max(2.5, min(TILE_SIZE - 2.5, cz_l)), 2)
                colliders.append(
                    {
                        "id": f"col-{tid}-platform-w{wwid}",
                        "feature": fid_st,
                        "kind": "platform",
                        "localCenter": [col_cx, round(STATION_FLOOR_Y * 0.5, 2), col_cz],
                        "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), hl],
                        "rotationYXZ": [0.0, wyaw, 0.0],
                    }
                )

                # Emit flush boarding pose(s) for first wagon of each station in tile
                if bus_lanes_in_tile and st_name not in station_boarded:
                    # Pick nearest local bus-lane
                    def lane_dist(ln):
                        return min(math.hypot(pt[0] - cx_l, pt[2] - cz_l) for pt in ln["localCenterline"])

                    nearest_lane = min(bus_lanes_in_tile, key=lane_dist)
                    if lane_dist(nearest_lane) < 35.0:
                        # Left-side TransMilenio boarding along +wyaw (bus on right side (-fz, +fx) of +yaw? Wait:
                        # For forward=(fx,fz), bus left is (+fz, -fx), so platform is at (-fz, +fx) -> bus at (+fz,-fx) has platform on right;
                        # platform on bus LEFT means bus sits at (-fz, +fx) offset from platform! Wait:
                        # check cross(+Y, (fx,0,fz)) = (+fz, 0, -fx) = bus LEFT!
                        # So if bus is at center + (-3.92*fz, +3.92*fx), then platform is at (+3.92*fz, -3.92*fx) relative to bus = bus LEFT!)
                        vp_a = [round(cx_l - 3.92 * fz, 2), BUSWAY_Y, round(cz_l + 3.92 * fx, 2)]
                        dp_a = [round(cx_l - 2.50 * fz, 2), STATION_FLOOR_Y, round(cz_l + 2.50 * fx, 2)]
                        vp_b = [round(cx_l + 3.92 * fz, 2), BUSWAY_Y, round(cz_l - 3.92 * fx, 2)]
                        dp_b = [round(cx_l + 2.50 * fz, 2), STATION_FLOOR_Y, round(cz_l - 2.50 * fx, 2)]
                        if 0.5 <= vp_a[0] <= TILE_SIZE - 0.5 and 0.5 <= vp_a[2] <= TILE_SIZE - 0.5 and 0.5 <= dp_a[0] <= TILE_SIZE - 0.5 and 0.5 <= dp_a[2] <= TILE_SIZE - 0.5:
                            boarding.append(
                                {
                                    "id": f"boarding-{tid}-w{wwid}-a",
                                    "station": fid_st,
                                    "lane": nearest_lane["id"],
                                    "vehiclePosition": vp_a,
                                    "doorPosition": dp_a,
                                    "yaw": wyaw,
                                }
                            )
                            station_boarded.add(st_name)
                        opp_yaw = round(wyaw - math.pi if wyaw >= 0 else wyaw + math.pi, 4)
                        if 0.5 <= vp_b[0] <= TILE_SIZE - 0.5 and 0.5 <= vp_b[2] <= TILE_SIZE - 0.5 and 0.5 <= dp_b[0] <= TILE_SIZE - 0.5 and 0.5 <= dp_b[2] <= TILE_SIZE - 0.5:
                            boarding.append(
                                {
                                    "id": f"boarding-{tid}-w{wwid}-b",
                                    "station": fid_st,
                                    "lane": nearest_lane["id"],
                                    "vehiclePosition": vp_b,
                                    "doorPosition": dp_b,
                                    "yaw": opp_yaw,
                                }
                            )
                            station_boarded.add(st_name)

        # Surveyed traffic signals in this tile (distinct nodes spaced >= 12m apart)
        placed_sig_pts = []
        for nid, wx, wz in signals_by_tile[tid]:
            lx, lz = wx - ox, wz - oz
            if not (4.0 <= lx <= TILE_SIZE - 4.0 and 4.0 <= lz <= TILE_SIZE - 4.0):
                continue
            if any(math.hypot(lx - px, lz - pz) < 12.0 for px, pz in placed_sig_pts):
                continue
            placed_sig_pts.append((lx, lz))
            syaw = round((stable_hash("sig_" + nid) * 2.0 - 1.0) * math.pi, 4)
            pole_x = round(max(1.0, min(TILE_SIZE - 1.0, lx + 2.0 * math.cos(syaw))), 2)
            pole_z = round(max(1.0, min(TILE_SIZE - 1.0, lz - 2.0 * math.sin(syaw))), 2)
            fid = f"signal-{tid}-osm-{nid}"
            placements.append(
                {
                    "id": fid,
                    "asset": "signal.parametric",
                    "localPosition": [pole_x, ROAD_Y, pole_z],
                    "yaw": syaw,
                    "source": f"{src_tag}; OSM node {nid} (highway=traffic_signals)",
                    "parameters": {"poleHeight": 5.6, "armLength": 4.2, "lamp": "green" if len(placed_sig_pts) % 2 else "red"},
                }
            )
            colliders.append(
                {
                    "id": f"col-{fid}",
                    "feature": fid,
                    "kind": "fixture",
                    "localCenter": [pole_x, round(ROAD_Y + 2.8, 2), pole_z],
                    "halfExtents": [0.22, 2.8, 0.22],
                    "rotationYXZ": [0.0, syaw, 0.0],
                }
            )

        # Corridor streetlights & utility poles (utility.pole) along surveyed avenues & streets
        placed_pole_pts = list(placed_sig_pts)
        pole_idx = 0
        for px_s, pz_s, pyaw, p_kind in pole_candidates:
            min_sp = 24.0 if p_kind != "utility" else 28.0
            if any(math.hypot(px_s - ox_p, pz_s - oz_p) < min_sp for ox_p, oz_p in placed_pole_pts):
                continue
            if in_water_or_bridge(px_s, pz_s, check_bridge=True):
                continue
            placed_pole_pts.append((px_s, pz_s))
            pole_idx += 1
            fid_p = f"pole-{tid}-{pole_idx}"
            p_h = 12.5 if p_kind == "highway_double" else (11.0 if p_kind == "streetlight" else 9.5)
            placements.append(
                {
                    "id": fid_p,
                    "asset": "utility.pole",
                    "localPosition": [round(px_s, 2), ROAD_Y, round(pz_s, 2)],
                    "yaw": max(-3.1415, min(3.1415, round(pyaw, 4))),
                    "source": f"{src_tag}; corridor {p_kind} along surveyed street",
                    "parameters": {"height": p_h, "kind": p_kind},
                }
            )

        # Elevate all placements, non-building colliders, and boarding poses onto real Copernicus DEM!
        for p in placements:
            lp = p["localPosition"]
            lp[1] = round(lp[1] + elev_at(ox + lp[0], oz + lp[2]), 2)
        for c in colliders:
            if c["kind"] != "building":
                lc = c["localCenter"]
                lc[1] = round(lc[1] + elev_at(ox + lc[0], oz + lc[2]), 2)
        for b in boarding:
            vp = b["vehiclePosition"]
            dp = b["doorPosition"]
            vp[1] = round(vp[1] + elev_at(ox + vp[0], oz + vp[2]), 2)
            dp[1] = round(dp[1] + elev_at(ox + dp[0], oz + dp[2]), 2)

        # Write handoff.json
        handoff = {
            "contractVersion": contract["version"],
            "tile": tid,
            "coverage": coverage_entries,
            "placements": placements,
            "geometry": geometry_entries,
            "colliders": colliders,
            "boarding": boarding,
            "lanes": tlanes,
            "ports": list(per_tile_ports[tid].values()),
        }
        (out_dir / "handoff.json").write_text(json.dumps(handoff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        max_cell = max(cell_tri_totals.items(), key=lambda kv: kv[1])
        total_tris = sum(cell_tri_totals.values())
        print(
            f"Tile {tid}: {len(geometry_entries)} GLBs ({total_tris:,} tris, peak cell {max_cell[1]:,} @ {max_cell[0]}), "
            f"{len(placements)} placements, {len(tlanes)} lanes, {len(boarding)} boarding, {len(per_tile_ports[tid])} ports"
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tile", action="append")
    parser.add_argument("--output", type=Path, default=TILES_DIR)
    parser.add_argument("--network-bridge", action="append", default=[], metavar="OSM_WAY",
                        help="opt in to a surveyed pedestrian bridge profile and its mapped approaches")
    parser.add_argument("--network-clearance", type=Path, help="surveyed roadway clearance envelope for the selected footbridges")
    junctions = parser.add_mutually_exclusive_group()
    junctions.add_argument("--road-junctions", action="store_true", help="apply ordinary mapped road junctions")
    junctions.add_argument("--road-junction", action="append", default=[], metavar="OSM_NODE",
                           help="apply one mapped road junction within the staged build")
    parser.add_argument("--surveyed-trees-only", action="store_true", help="place trees only at OSM tree nodes")
    parser.add_argument("--surveyed-roofs", type=Path, help="fit open roofing to the listed OSM footprints")
    args = parser.parse_args()
    if args.network_clearance and not args.network_bridge:
        parser.error("--network-clearance requires --network-bridge")
    main(args.tile, args.output, args.network_bridge, args.network_clearance, args.road_junctions, args.road_junction,
         surveyed_trees_only=args.surveyed_trees_only,
         surveyed_roofs=json.loads(args.surveyed_roofs.read_bytes())["roofs"] if args.surveyed_roofs else None)
