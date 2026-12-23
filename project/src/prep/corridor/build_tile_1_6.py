#!/usr/bin/env python3
"""Build Tile 1_6 (La Candelaria — Eje Ambiental & Historic Core) handoff and GLBs.

Reads archived OpenStreetMap survey data (osm/candelaria_1_6.osm) and outputs a
contractVersion 2 handoff folder at src/prep/corridor/tiles/1_6/ conforming to
src/prep/corridor/contract.json and validated by src/prep/corridor/corridor.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORRIDOR_DIR = Path(__file__).resolve().parent
CONTRACT_PATH = CORRIDOR_DIR / "contract.json"
OSM_PATH = ROOT / "osm" / "candelaria_1_6.osm"
OUT_DIR = CORRIDOR_DIR / "tiles" / "1_6"

TILE_ID = "1_6"
TILE_OX = 640.0
TILE_OZ = 3840.0
TILE_SIZE = 640.0
CELL_SIZE = 80.0
CLIP_EPS = 0.002  # keeps all vertex positions cleanly inside [x0, x1] x [z0, z1]

ROAD_Y = 0.17
BUSWAY_Y = 0.242
MARKING_Y = 0.256
PED_Y = 0.212
CURB_Y = 0.226
SEP_Y = 0.42
GROUND_Y = 0.08
PARK_Y = 0.115
PLAZA_Y = 0.138
STATION_FLOOR_Y = 0.90

SOURCE_TAG = "osm/candelaria_1_6.osm (OpenStreetMap survey bbox -74.0736,4.5962,-74.0677,4.6022); refs/sources.json (Wikimedia Commons CC0/CC-BY-SA)"

# Museo del Oro TransMilenio station way ID (placed via reusable station.standard prefab)
MUSEO_STATION_WAY_ID = "509352040"


# ---------------------------------------------------------------------------
# Deterministic hash helpers
# ---------------------------------------------------------------------------
def stable_hash(key: str) -> float:
    h = hashlib.md5(key.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") / 0xFFFFFFFF


def pick_stable(key: str, options: list):
    idx = int(stable_hash(key) * len(options)) % len(options)
    return options[idx]


# ---------------------------------------------------------------------------
# 2D Geometry utilities (polygon clipping, ear-clipping triangulation, ribbons)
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
    """Sutherland-Hodgman polygon clip against axis-aligned rectangle [x0, x1] x [z0, z1]."""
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
    """Liang-Barsky 2D segment clip against [x0, x1] x [z0, z1]."""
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
    """Robust ear-clipping triangulation returning triangles oriented CCW in (x, z) -> +Y normal."""
    ring = clean_ring(pts, 1e-3)
    if len(ring) < 3:
        return []
    # In (x, z) plane, for +Y upward normal in right-handed (X east, Y up, Z south):
    # cross((b-a), (c-a)).y = (b.z-a.z)*(c.x-a.x) - (b.x-a.x)*(c.z-a.z) > 0
    # That corresponds to NEGATIVE signed area in standard (x, z) 2D coordinates!
    area = poly_signed_area(ring)
    if abs(area) < 1e-4:
        return []
    if area > 0:
        ring = list(reversed(ring))
    # Now ring has negative 2D signed area => (a, b, c) has +Y upward normal!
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
            # Convex check for negative-area orientation: cross2d(b-a, c-b) < 0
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
            # Fallback fan for degenerate/self-intersecting OSM polygon
            for i in range(1, len(verts) - 1):
                tris.append((verts[0], verts[i], verts[i + 1]))
            return tris
    if len(verts) == 3:
        tris.append((verts[0], verts[1], verts[2]))
    return tris


def offset_polyline(pts: list[tuple[float, float]], offset: float) -> list[tuple[float, float]]:
    """Miter-limited 2D polyline offset in (x, z) space."""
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
# Minimal, spec-compliant GLB 2.0 writer (no embedded textures, identity node)
# ---------------------------------------------------------------------------
class MeshBuilder:
    """Accumulates triangles grouped by contract material ID."""

    def __init__(self):
        # mat_id -> (positions, normals, uvs, indices)
        self.buckets: dict[str, tuple[list[float], list[float], list[float], list[int]]] = {}

    def _bucket(self, mat: str):
        if mat not in self.buckets:
            self.buckets[mat] = ([], [], [], [])
        return self.buckets[mat]

    def add_tri(self, mat: str, p0, p1, p2, uv0=None, uv1=None, uv2=None, normal=None):
        # Compute flat face normal if not given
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

    def add_flat_poly(self, mat: str, ring_2d: list[tuple[float, float]], y: float, uv_scale: float = 1.0):
        for a, b, c in triangulate_polygon(ring_2d):
            p0 = (a[0], y, a[1])
            p1 = (b[0], y, b[1])
            p2 = (c[0], y, c[1])
            self.add_tri(
                mat,
                p0,
                p1,
                p2,
                (a[0] * uv_scale, a[1] * uv_scale),
                (b[0] * uv_scale, b[1] * uv_scale),
                (c[0] * uv_scale, c[1] * uv_scale),
                normal=(0.0, 1.0, 0.0),
            )

    def add_wall_seg(
        self,
        mat: str,
        a: tuple[float, float],
        b: tuple[float, float],
        y0: float,
        y1: float,
        u0: float = 0.0,
        u1: float | None = None,
        flip: bool = False,
    ):
        seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg_len < 1e-4 or y1 <= y0 + 1e-4:
            return
        if u1 is None:
            u1 = u0 + seg_len
        p0 = (a[0], y0, a[1])
        p1 = (b[0], y0, b[1])
        p2 = (b[0], y1, b[1])
        p3 = (a[0], y1, a[1])
        if flip:
            self.add_quad(mat, p1, p0, p3, p2, (u1, y0), (u0, y0), (u0, y1), (u1, y1))
        else:
            self.add_quad(mat, p0, p1, p2, p3, (u0, y0), (u1, y0), (u1, y1), (u0, y1))

    def triangle_count(self) -> int:
        return sum(len(b[3]) // 3 for b in self.buckets.values())

    def materials(self) -> list[str]:
        return sorted(k for k, v in self.buckets.items() if len(v[3]) > 0)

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
                "pbrMetallicRoughness": {
                    "baseColorFactor": col,
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.88,
                },
            }
            if col[3] < 0.99:
                mat_def["alphaMode"] = "BLEND"
            gltf_materials.append(mat_def)

            # POSITION
            xs = pos[0::3]
            ys = pos[1::3]
            zs = pos[2::3]
            pos_bytes = struct.pack(f"<{len(pos)}f", *pos)
            v_pos = add_view(pos_bytes, 34962)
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

            # NORMAL
            nrm_bytes = struct.pack(f"<{len(nrm)}f", *nrm)
            v_nrm = add_view(nrm_bytes, 34962)
            a_nrm = len(accessors)
            accessors.append(
                {
                    "bufferView": v_nrm,
                    "componentType": 5126,
                    "count": n_verts,
                    "type": "VEC3",
                }
            )

            # TEXCOORD_0
            uv_bytes = struct.pack(f"<{len(uvs)}f", *uvs)
            v_uv = add_view(uv_bytes, 34962)
            a_uv = len(accessors)
            accessors.append(
                {
                    "bufferView": v_uv,
                    "componentType": 5126,
                    "count": n_verts,
                    "type": "VEC2",
                }
            )

            # INDICES
            if n_verts <= 65535:
                idx_bytes = struct.pack(f"<{n_idx}H", *idx)
                comp_type = 5123
            else:
                idx_bytes = struct.pack(f"<{n_idx}I", *idx)
                comp_type = 5125
            v_idx = add_view(idx_bytes, 34963)
            a_idx = len(accessors)
            accessors.append(
                {
                    "bufferView": v_idx,
                    "componentType": comp_type,
                    "count": n_idx,
                    "type": "SCALAR",
                }
            )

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
            "asset": {"version": "2.0", "generator": "bogota-candelaria-tile-builder"},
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
        jpad = (4 - (len(json_bytes) % 4)) % 4
        json_bytes += b" " * jpad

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

    def to_lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return [round(to_lin(r), 4), round(to_lin(g), 4), round(to_lin(b), 4), round(alpha, 3)]


def build_material_preview_colors() -> dict[str, list[float]]:
    """Linear RGBA preview factors for catalog materials (exporter replaces with shared textures)."""
    return {
        "road.asphalt": srgb_hex_to_linear_rgba("#46484C"),
        "road.trunk": srgb_hex_to_linear_rgba("#5A5D62"),
        "road.busway": srgb_hex_to_linear_rgba("#9E988C"),
        "road.curb": srgb_hex_to_linear_rgba("#B4B1A9"),
        "road.separator": srgb_hex_to_linear_rgba("#B9B6AE"),
        "road.marking": srgb_hex_to_linear_rgba("#D6D4CC", 0.78),
        "road.tactile": srgb_hex_to_linear_rgba("#B9A56A"),
        "ground.pavement": srgb_hex_to_linear_rgba("#9C9A94"),
        "ground.sidewalk": srgb_hex_to_linear_rgba("#C2BFB8"),
        "ground.brickPavers": srgb_hex_to_linear_rgba("#A9603F"),
        "ground.grass": srgb_hex_to_linear_rgba("#5D8247"),
        "ground.dirt": srgb_hex_to_linear_rgba("#7C6D55"),
        "building.brick": srgb_hex_to_linear_rgba("#B56C4D"),
        "building.concrete": srgb_hex_to_linear_rgba("#DDD7C9"),
        "building.house": srgb_hex_to_linear_rgba("#E4D8C3"),
        "building.university": srgb_hex_to_linear_rgba("#C89D72"),
        "building.roof": srgb_hex_to_linear_rgba("#7E7D78"),
        "station.floor": srgb_hex_to_linear_rgba("#5D6064"),
        "station.louvre": srgb_hex_to_linear_rgba("#92969A"),
        "station.steel": srgb_hex_to_linear_rgba("#9A9FA4"),
        "station.yellow": srgb_hex_to_linear_rgba("#D9A400"),
        "station.red": srgb_hex_to_linear_rgba("#C4161C"),
        "station.glass": srgb_hex_to_linear_rgba("#BFD6DC", 0.25),
    }


# ---------------------------------------------------------------------------
# Ribbon clipping into 80x80m cells
# ---------------------------------------------------------------------------
def add_clipped_ribbon(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    mat: str,
    pts: list[tuple[float, float]],
    half_width: float,
    y: float,
    center_offset: float = 0.0,
    busway_uv: bool = False,
    busway_tile_m: float = 9.0,
):
    if len(pts) < 2:
        return
    # Remove very short consecutive duplicates
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.15:
            clean.append(p)
    if len(clean) < 2:
        return

    left = offset_polyline(clean, center_offset + half_width)
    right = offset_polyline(clean, center_offset - half_width)

    chainage = 0.0
    for i in range(len(clean) - 1):
        seg_len = math.hypot(clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1])
        a0, b0, b1, a1 = left[i], right[i], right[i + 1], left[i + 1]
        quad = [a0, b0, b1, a1]
        xs = [p[0] for p in quad]
        zs = [p[1] for p in quad]
        cx0 = max(0, int(math.floor(min(xs) / CELL_SIZE)))
        cx1 = min(7, int(math.floor(max(xs) / CELL_SIZE)))
        cz0 = max(0, int(math.floor(min(zs) / CELL_SIZE)))
        cz1 = min(7, int(math.floor(max(zs) / CELL_SIZE)))

        # Precompute projection basis for busway UV mapping if needed
        dx = clean[i + 1][0] - clean[i][0]
        dz = clean[i + 1][1] - clean[i][1]
        ux, uz = (dx / seg_len, dz / seg_len) if seg_len > 1e-6 else (1.0, 0.0)
        nx, nz = -uz, ux  # left normal

        for cx in range(cx0, cx1 + 1):
            for cz in range(cz0, cz1 + 1):
                rx0 = cx * CELL_SIZE + CLIP_EPS
                rz0 = cz * CELL_SIZE + CLIP_EPS
                rx1 = (cx + 1) * CELL_SIZE - CLIP_EPS
                rz1 = (cz + 1) * CELL_SIZE - CLIP_EPS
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
                        mb.add_tri(
                            mat,
                            (ta[0], y, ta[1]),
                            (tb[0], y, tb[1]),
                            (tc[0], y, tc[1]),
                            uvs[0],
                            uvs[1],
                            uvs[2],
                            normal=(0.0, 1.0, 0.0),
                        )
                else:
                    mb.add_flat_poly(mat, clipped, y)
        chainage += seg_len


def add_dashed_markings(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    pts: list[tuple[float, float]],
    y: float = MARKING_Y,
    dash_len: float = 3.5,
    gap_len: float = 7.5,
    half_width: float = 0.08,
):
    acc = 0.0
    next_dash = 2.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        dx, dz = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dz)
        if d < 0.2:
            continue
        ux, uz = dx / d, dz / d
        while next_dash < acc + d:
            t0 = (next_dash - acc) / d
            t1 = min(1.0, (next_dash + dash_len - acc) / d)
            if (t1 - t0) * d >= 0.8:
                p0 = (a[0] + dx * t0, a[1] + dz * t0)
                p1 = (a[0] + dx * t1, a[1] + dz * t1)
                add_clipped_ribbon(cell_builders, "road.marking", [p0, p1], half_width, y)
            next_dash += dash_len + gap_len
        acc += d


# ---------------------------------------------------------------------------
# Building generation (clipped cleanly across 80x80m cells, colonial + modern)
# ---------------------------------------------------------------------------
def estimate_building_style(wid: str, tags: dict[str, str], cx: float, cz: float, area: float):
    """Determine height, wall material, roof style & material from OSM tags and Candelaria zoning."""
    name = tags.get("name", "")
    btype = tags.get("building", "yes")
    amenity = tags.get("amenity", "")

    # Height from explicit OSM tags first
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

    # Landmark overrides grounded in real Bogotá architecture
    if wid == "570392438":  # Procuraduría General de la Nación (25F / 80m)
        return 80.0, "building.concrete", "flat", "building.roof", "procuraduria"
    if wid == "406356815":  # Banco de la República - Sede Central (14F)
        return 49.0, "building.concrete", "flat", "building.roof", "banco"
    if wid == "24457190":  # Iglesia de la Candelaria
        return 14.0, "building.house", "pitched", "ground.brickPavers", "church_candelaria"
    if wid == "58868750":  # Templete del Libertador (Parque de los Periodistas)
        return 7.5, "building.concrete", "dome", "building.roof", "templete"
    if wid == "24251972":  # Biblioteca Luis Ángel Arango
        return 14.5, "building.brick", "flat", "building.roof", "modern_civic"
    if wid == "58868715":  # Casa de la Moneda
        return 9.5, "building.house", "pitched", "ground.brickPavers", "colonial"
    if wid == "425343994":  # Academia Colombiana de la Lengua
        return 11.0, "building.concrete", "flat", "building.roof", "modern_civic"
    if wid == "537244959":  # Torre Bicentenario
        return 36.0, "building.concrete", "flat", "building.roof", "tower"
    if wid == "625451563":  # Plaza de mercado de la Concordia
        return 10.5, "building.brick", "pitched", "ground.brickPavers", "colonial"

    hval = stable_hash(wid)
    # Zone: Northern strip (z < 160) along Av. Jiménez / Parque Santander is denser modern/institutional;
    # Southern/Eastern core (z >= 160) is colonial La Candelaria (2-3 story terracotta roofs)
    is_modern_zone = cz < 145 and cx < 460
    is_university = btype == "university" or amenity == "university"
    is_public = btype in ("public", "civic", "commercial", "hotel", "office")

    if height is None:
        if is_modern_zone and area > 300:
            height = 16.0 + hval * 26.0  # 5 to 12 stories
        elif is_modern_zone:
            height = 10.0 + hval * 14.0
        elif is_university or is_public:
            height = 9.0 + hval * 6.0
        elif area > 500:
            height = 8.5 + hval * 4.5
        else:
            height = 5.8 + hval * 4.2  # 2-3 story colonial houses

    if is_university:
        wall_mat = "building.university"
    elif is_modern_zone and height >= 14.0:
        wall_mat = pick_stable(wid + "_m", ["building.concrete", "building.brick"])
    elif btype == "house" or not is_modern_zone:
        wall_mat = pick_stable(wid + "_c", ["building.house", "building.house", "building.brick", "building.concrete"])
    else:
        wall_mat = pick_stable(wid + "_g", ["building.brick", "building.concrete", "building.house"])

    if height <= 11.5 and not (is_modern_zone and height > 10.0):
        roof_style = "pitched"
        roof_mat = "ground.brickPavers"  # terracotta colonial clay tiles
    else:
        roof_style = "flat"
        roof_mat = "building.roof"

    return height, wall_mat, roof_style, roof_mat, "standard"


def add_building_to_cells(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    wid: str,
    raw_pts: list[tuple[float, float]],
    tags: dict[str, str],
):
    ring = clean_ring(raw_pts, 0.15)
    if len(ring) < 3:
        return
    area = abs(poly_signed_area(ring))
    if area < 6.0:
        return
    # Ensure consistent outward winding: negative 2D signed area => (a -> b) has outward normal to right of edge!
    # Wait: check! For CCW in (x, z) (z south), e.g. square (0,0)->(0,10)->(10,10)->(10,0):
    # area = 0.5*(0 + 0 + (10*0-10*10) + 0) = -50 < 0!
    # Edge (0,0)->(0,10): p0=(0,0,0), p1=(0,0,10), p2=(0,h,10), p3=(0,h,0).
    # u = p1-p0 = (0,0,10), v = p2-p0 = (0,h,10). u x v = (0*10 - 10*h, 0, 0) = (-10h, 0, 0) -> points WEST (OUTWARD!)!
    # So negative 2D signed area gives OUTWARD normals for add_wall_seg(a, b, y0, y1, flip=False)!
    if poly_signed_area(ring) > 0:
        ring = list(reversed(ring))

    xs = [p[0] for p in ring]
    zs = [p[1] for p in ring]
    bcx = sum(xs) / len(xs)
    bcz = sum(zs) / len(zs)
    height, wall_mat, roof_style, roof_mat, special = estimate_building_style(wid, tags, bcx, bcz, area)

    cx0 = max(0, int(math.floor(min(xs) / CELL_SIZE)))
    cx1 = min(7, int(math.floor(max(xs) / CELL_SIZE)))
    cz0 = max(0, int(math.floor(min(zs) / CELL_SIZE)))
    cz1 = min(7, int(math.floor(max(zs) / CELL_SIZE)))

    base_y = GROUND_Y

    # 1. Extrude ONLY real exterior perimeter walls (clipped segment-by-segment into cells so no fake seam walls!)
    if special == "templete":
        # Templete del Libertador (ref Wikimedia File:Parque de los Periodistas Bogotá.jpg):
        # Rusticated circular stone base drum + 8 open classical columns + circular entablature + stone dome!
        add_cylinder_clipped(cell_builders, "building.concrete", bcx, bcz, 4.4, base_y, 3.2, segments=16)
        add_cylinder_clipped(cell_builders, "road.curb", bcx, bcz, 4.6, 3.1, 3.4, segments=16)
        for k in range(8):
            ang = 2.0 * math.pi * k / 8.0
            col_x = bcx + 3.55 * math.cos(ang)
            col_z = bcz + 3.55 * math.sin(ang)
            add_cylinder_clipped(cell_builders, "building.house", col_x, col_z, 0.34, 3.4, 7.6, segments=8)
        # Central bronze statue pedestal inside the colonnade
        add_cylinder_clipped(cell_builders, "station.floor", bcx, bcz, 0.65, 3.4, 5.6, segments=8)
        # Entablature ring + hemispherical stone dome
        add_cylinder_clipped(cell_builders, "building.concrete", bcx, bcz, 4.5, 7.6, 8.6, segments=16)
        add_dome_clipped(cell_builders, "building.roof", bcx, bcz, 4.15, 8.6, 11.7, segments=16)
        return

    n = len(ring)
    for i in range(n):
        a = ring[i]
        b = ring[(i + 1) % n]
        sx0 = max(0, int(math.floor(min(a[0], b[0]) / CELL_SIZE)))
        sx1 = min(7, int(math.floor(max(a[0], b[0]) / CELL_SIZE)))
        sz0 = max(0, int(math.floor(min(a[1], b[1]) / CELL_SIZE)))
        sz1 = min(7, int(math.floor(max(a[1], b[1]) / CELL_SIZE)))
        for cx in range(sx0, sx1 + 1):
            for cz in range(sz0, sz1 + 1):
                rx0 = cx * CELL_SIZE + CLIP_EPS
                rz0 = cz * CELL_SIZE + CLIP_EPS
                rx1 = (cx + 1) * CELL_SIZE - CLIP_EPS
                rz1 = (cz + 1) * CELL_SIZE - CLIP_EPS
                seg = clip_segment_rect(a, b, rx0, rz0, rx1, rz1)
                if seg is None:
                    continue
                mb = cell_builders[(cx, cz)]
                mb.add_wall_seg(wall_mat, seg[0], seg[1], base_y, height)
                # Subtle dark parapet band at top of flat modern buildings
                if roof_style == "flat" and height >= 10.0:
                    mb.add_wall_seg("road.curb", seg[0], seg[1], height, height + 0.55)

    # 2. Clipped roof per cell
    for cx in range(cx0, cx1 + 1):
        for cz in range(cz0, cz1 + 1):
            rx0 = cx * CELL_SIZE + CLIP_EPS
            rz0 = cz * CELL_SIZE + CLIP_EPS
            rx1 = (cx + 1) * CELL_SIZE - CLIP_EPS
            rz1 = (cz + 1) * CELL_SIZE - CLIP_EPS
            clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
            if len(clipped) < 3:
                continue
            mb = cell_builders[(cx, cz)]
            if roof_style == "pitched" and cx0 == cx1 and cz0 == cz1 and len(clipped) <= 10:
                # Hipped colonial terracotta roof rising toward footprint centroid
                ccx = sum(p[0] for p in clipped) / len(clipped)
                ccz = sum(p[1] for p in clipped) / len(clipped)
                # Ensure apex stays inside cell bounds & polygon
                ccx = max(rx0, min(rx1, ccx))
                ccz = max(rz0, min(rz1, ccz))
                ridge_h = min(2.8, max(1.1, math.sqrt(area) * 0.14))
                # Check if polygon is roughly star-shaped around centroid (all tris have positive Y normal)
                apex = (ccx, height + ridge_h, ccz)
                # Ensure clipped has negative 2D signed area
                if poly_signed_area(clipped) > 0:
                    clipped = list(reversed(clipped))
                ok_hip = True
                for k in range(len(clipped)):
                    p1 = clipped[k]
                    p2 = clipped[(k + 1) % len(clipped)]
                    # Check 2D cross for positive Y normal of (p1, p2, apex)
                    cross = (p2[0] - p1[0]) * (ccz - p1[1]) - (p2[1] - p1[1]) * (ccx - p1[0])
                    if cross >= -0.05:
                        ok_hip = False
                        break
                if ok_hip:
                    for k in range(len(clipped)):
                        p1 = clipped[k]
                        p2 = clipped[(k + 1) % len(clipped)]
                        mb.add_tri(
                            roof_mat,
                            (p1[0], height, p1[1]),
                            (p2[0], height, p2[1]),
                            apex,
                            (p1[0] * 0.4, p1[1] * 0.4),
                            (p2[0] * 0.4, p2[1] * 0.4),
                            (ccx * 0.4, ccz * 0.4),
                        )
                else:
                    mb.add_flat_poly(roof_mat, clipped, height, uv_scale=0.4)
            else:
                ry = height + (0.55 if roof_style == "flat" and height >= 10.0 else 0.0)
                mb.add_flat_poly(roof_mat, clipped, ry, uv_scale=0.25 if roof_style == "flat" else 0.4)

    # 3. Architectural hero landmark accents (strictly clipped to their containing cell)
    if special == "church_candelaria":
        # Twin stepped colonial bell towers with ochre cornices & dark slate cupolas
        # (ref Wikimedia File:Bogotá, Iglesia de Nuestra Señora de La Candelaria, 2023-06 CN-01.jpg)
        for tx, tz in ((bcx - 7.0, bcz + 4.0), (bcx + 3.0, bcz + 9.0)):
            add_box_clipped(cell_builders, "building.house", tx, tz, 2.35, 2.35, height, height + 5.2)
            add_box_clipped(cell_builders, "road.tactile", tx, tz, 2.55, 2.55, height + 5.1, height + 5.5)
            add_box_clipped(cell_builders, "building.house", tx, tz, 1.85, 1.85, height + 5.5, height + 8.6)
            add_box_clipped(cell_builders, "road.tactile", tx, tz, 2.0, 2.0, height + 8.5, height + 8.85)
            add_dome_clipped(cell_builders, "station.floor", tx, tz, 1.75, height + 8.85, height + 10.9, segments=8)
            add_cylinder_clipped(cell_builders, "station.floor", tx, tz, 0.52, height + 10.7, height + 12.2, segments=8)
    elif special == "procuraduria":
        # Stepped mechanical penthouse crown atop Procuraduría tower
        add_box_clipped(cell_builders, "building.concrete", bcx, bcz, 7.5, 6.0, height + 0.55, height + 6.5)
        add_box_clipped(cell_builders, "building.roof", bcx, bcz, 7.5, 6.0, height + 6.5, height + 6.8)
    elif special == "banco":
        # Offset vertical service/elevator core atop Banco de la República (ref File:BOG2561.jpg)
        add_box_clipped(cell_builders, "building.concrete", bcx + 6.0, bcz - 4.0, 5.5, 4.5, height + 0.55, height + 6.2)
        add_box_clipped(cell_builders, "building.roof", bcx + 6.0, bcz - 4.0, 5.5, 4.5, height + 6.2, height + 6.5)


def add_cylinder_clipped(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    mat: str,
    cx_p: float,
    cz_p: float,
    radius: float,
    y0: float,
    y1: float,
    segments: int = 12,
):
    cell_x = int(math.floor(cx_p / CELL_SIZE))
    cell_z = int(math.floor(cz_p / CELL_SIZE))
    if not (0 <= cell_x < 8 and 0 <= cell_z < 8):
        return
    rx0, rz0 = cell_x * CELL_SIZE + CLIP_EPS, cell_z * CELL_SIZE + CLIP_EPS
    rx1, rz1 = (cell_x + 1) * CELL_SIZE - CLIP_EPS, (cell_z + 1) * CELL_SIZE - CLIP_EPS
    if not (rx0 <= cx_p - radius and cx_p + radius <= rx1 and rz0 <= cz_p - radius and cz_p + radius <= rz1):
        return
    ring = []
    for s in range(segments):
        # Negative 2D signed area order for outward wall normals + +Y top cap
        th = -2.0 * math.pi * s / segments
        ring.append((cx_p + radius * math.cos(th), cz_p + radius * math.sin(th)))
    mb = cell_builders[(cell_x, cell_z)]
    for i in range(segments):
        mb.add_wall_seg(mat, ring[i], ring[(i + 1) % segments], y0, y1)
    mb.add_flat_poly(mat, ring, y1)


def add_box_clipped(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    mat: str,
    cx_p: float,
    cz_p: float,
    hx: float,
    hz: float,
    y0: float,
    y1: float,
):
    ring = [
        (cx_p - hx, cz_p - hz),
        (cx_p - hx, cz_p + hz),
        (cx_p + hx, cz_p + hz),
        (cx_p + hx, cz_p - hz),
    ]  # negative 2D area => outward normals
    cell_x = int(math.floor(cx_p / CELL_SIZE))
    cell_z = int(math.floor(cz_p / CELL_SIZE))
    if not (0 <= cell_x < 8 and 0 <= cell_z < 8):
        return
    rx0, rz0 = cell_x * CELL_SIZE + CLIP_EPS, cell_z * CELL_SIZE + CLIP_EPS
    rx1, rz1 = (cell_x + 1) * CELL_SIZE - CLIP_EPS, (cell_z + 1) * CELL_SIZE - CLIP_EPS
    clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
    if len(clipped) < 3:
        return
    if poly_signed_area(clipped) > 0:
        clipped = list(reversed(clipped))
    mb = cell_builders[(cell_x, cell_z)]
    for i in range(len(clipped)):
        mb.add_wall_seg(mat, clipped[i], clipped[(i + 1) % len(clipped)], y0, y1)
    mb.add_flat_poly(mat, clipped, y1)


def add_pyramid_clipped(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    mat: str,
    cx_p: float,
    cz_p: float,
    hr: float,
    y0: float,
    y1: float,
):
    cell_x = int(math.floor(cx_p / CELL_SIZE))
    cell_z = int(math.floor(cz_p / CELL_SIZE))
    if not (0 <= cell_x < 8 and 0 <= cell_z < 8):
        return
    rx0, rz0 = cell_x * CELL_SIZE + CLIP_EPS, cell_z * CELL_SIZE + CLIP_EPS
    rx1, rz1 = (cell_x + 1) * CELL_SIZE - CLIP_EPS, (cell_z + 1) * CELL_SIZE - CLIP_EPS
    if not (rx0 <= cx_p - hr and cx_p + hr <= rx1 and rz0 <= cz_p - hr and cz_p + hr <= rz1):
        return
    ring = [
        (cx_p - hr, cz_p - hr),
        (cx_p - hr, cz_p + hr),
        (cx_p + hr, cz_p + hr),
        (cx_p + hr, cz_p - hr),
    ]
    mb = cell_builders[(cell_x, cell_z)]
    apex = (cx_p, y1, cz_p)
    for i in range(4):
        a, b = ring[i], ring[(i + 1) % 4]
        mb.add_tri(mat, (a[0], y0, a[1]), (b[0], y0, b[1]), apex)


def add_dome_clipped(
    cell_builders: dict[tuple[int, int], MeshBuilder],
    mat: str,
    cx_p: float,
    cz_p: float,
    radius: float,
    y0: float,
    y1: float,
    segments: int = 12,
):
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
        rad0 = radius * math.cos(f0 * math.pi * 0.5)
        rad1 = radius * math.cos(f1 * math.pi * 0.5)
        yy0 = y0 + h * math.sin(f0 * math.pi * 0.5)
        yy1 = y0 + h * math.sin(f1 * math.pi * 0.5)
        for s in range(segments):
            # Reverse angle direction so outward normals face out
            th0 = -2.0 * math.pi * s / segments
            th1 = -2.0 * math.pi * ((s + 1) % segments) / segments
            p0 = (cx_p + rad0 * math.cos(th0), yy0, cz_p + rad0 * math.sin(th0))
            p1 = (cx_p + rad0 * math.cos(th1), yy0, cz_p + rad0 * math.sin(th1))
            p2 = (cx_p + rad1 * math.cos(th1), yy1, cz_p + rad1 * math.sin(th1))
            p3 = (cx_p + rad1 * math.cos(th0), yy1, cz_p + rad1 * math.sin(th0))
            mb.add_quad(mat, p0, p1, p2, p3)
    # Cap
    f_last = rings[-1]
    rad_last = radius * math.cos(f_last * math.pi * 0.5)
    yy_last = y0 + h * math.sin(f_last * math.pi * 0.5)
    apex = (cx_p, y1, cz_p)
    for s in range(segments):
        th0 = -2.0 * math.pi * s / segments
        th1 = -2.0 * math.pi * ((s + 1) % segments) / segments
        p0 = (cx_p + rad_last * math.cos(th0), yy_last, cz_p + rad_last * math.sin(th0))
        p1 = (cx_p + rad_last * math.cos(th1), yy_last, cz_p + rad_last * math.sin(th1))
        mb.add_tri(mat, p0, p1, apex)


# ---------------------------------------------------------------------------
# Polyline clipping to tile [0, 640] x [0, 640] for lane/port extraction
# ---------------------------------------------------------------------------
def clip_polyline_to_tile(pts: list[tuple[float, float]]) -> list[tuple[list[tuple[float, float]], str | None, str | None]]:
    """Splits a polyline into continuous sub-polylines inside [0, 640] x [0, 640].

    Returns list of (sub_pts, start_peer, end_peer).
    """
    runs: list[tuple[list[tuple[float, float]], str | None, str | None]] = []
    cur: list[tuple[float, float]] = []
    cur_start_peer: str | None = None

    def peer_at(p: tuple[float, float]) -> str | None:
        x, z = p
        if abs(x - 0.0) < 1e-4:
            return "0_6"
        if abs(x - TILE_SIZE) < 1e-4:
            return "2_6"
        if abs(z - 0.0) < 1e-4:
            return "1_5"
        if abs(z - TILE_SIZE) < 1e-4:
            return "1_7"
        return None

    for i in range(len(pts) - 1):
        seg = clip_segment_rect(pts[i], pts[i + 1], 0.0, 0.0, TILE_SIZE, TILE_SIZE)
        if seg is None:
            if len(cur) >= 2:
                runs.append((cur, cur_start_peer, peer_at(cur[-1])))
            cur = []
            cur_start_peer = None
            continue
        p0, p1 = seg
        # Clamp near-boundary endpoints strictly to 0.0 or 640.0
        def snap(p):
            x, z = p
            if abs(x) < 1e-4:
                x = 0.0
            elif abs(x - TILE_SIZE) < 1e-4:
                x = TILE_SIZE
            if abs(z) < 1e-4:
                z = 0.0
            elif abs(z - TILE_SIZE) < 1e-4:
                z = TILE_SIZE
            return (x, z)

        p0, p1 = snap(p0), snap(p1)
        if not cur:
            cur = [p0, p1]
            cur_start_peer = peer_at(p0) if (pts[i][0] < 0 or pts[i][0] > TILE_SIZE or pts[i][1] < 0 or pts[i][1] > TILE_SIZE) else None
        else:
            if math.hypot(p0[0] - cur[-1][0], p0[1] - cur[-1][1]) < 0.05:
                if math.hypot(p1[0] - cur[-1][0], p1[1] - cur[-1][1]) >= 0.05:
                    cur.append(p1)
            else:
                if len(cur) >= 2:
                    runs.append((cur, cur_start_peer, peer_at(cur[-1])))
                cur = [p0, p1]
                cur_start_peer = peer_at(p0)

        # If p1 hit boundary because pts[i+1] went outside, close run
        nx, nz = pts[i + 1]
        if nx < -1e-4 or nx > TILE_SIZE + 1e-4 or nz < -1e-4 or nz > TILE_SIZE + 1e-4:
            if len(cur) >= 2:
                runs.append((cur, cur_start_peer, peer_at(cur[-1])))
            cur = []
            cur_start_peer = None

    if len(cur) >= 2:
        runs.append((cur, cur_start_peer, None))

    # Deduplicate consecutive identical points & snap boundary coords to centimetre precision
    cleaned_runs = []
    for run, sp, ep in runs:
        dedup = []
        for idx_p, p in enumerate(run):
            rp = (round(p[0], 2), round(p[1], 2))
            if not dedup or math.hypot(rp[0] - dedup[-1][0], rp[1] - dedup[-1][1]) >= 0.02:
                dedup.append(rp)
        if len(dedup) >= 2:
            cleaned_runs.append((dedup, sp, ep))
    return cleaned_runs


def unit_tangent(a: tuple[float, float, float], b: tuple[float, float, float]) -> list[float]:
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    return [round(dx / L, 6), round(dy / L, 6), round(dz / L, 6)]


# ---------------------------------------------------------------------------
# Main build pipeline
# ---------------------------------------------------------------------------
def main():
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    frame = contract["frame"]
    lon0, lat0 = frame["datum"]
    mx = frame["longitudeMetersAtEquator"] * math.cos(math.radians(lat0))
    mz = frame["latitudeMetersPerDegree"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale GLBs in output folder
    for old in OUT_DIR.glob("*.glb"):
        old.unlink()

    tree = ET.parse(OSM_PATH)
    root = tree.getroot()

    nodes: dict[str, tuple[float, float, dict[str, str]]] = {}
    for n in root.findall("node"):
        lat, lon = float(n.attrib["lat"]), float(n.attrib["lon"])
        lx = (lon - lon0) * mx - TILE_OX
        lz = (lat0 - lat) * mz - TILE_OZ
        tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
        nodes[n.attrib["id"]] = (lx, lz, tags)

    ways: list[tuple[str, list[str], list[tuple[float, float]], dict[str, str]]] = []
    for w in root.findall("way"):
        wid = w.attrib["id"]
        nds = [nd.attrib["ref"] for nd in w.findall("nd") if nd.attrib["ref"] in nodes]
        pts = [(nodes[r][0], nodes[r][1]) for r in nds]
        tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
        if len(pts) >= 2:
            ways.append((wid, nds, pts, tags))

    terrain_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
    road_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}
    building_cells = {(cx, cz): MeshBuilder() for cx in range(8) for cz in range(8)}

    # -----------------------------------------------------------------------
    # 1. Base ground per 80x80m cell + parks, grass, brick plazas
    # -----------------------------------------------------------------------
    for cx in range(8):
        for cz in range(8):
            rx0 = cx * CELL_SIZE + CLIP_EPS
            rz0 = cz * CELL_SIZE + CLIP_EPS
            rx1 = (cx + 1) * CELL_SIZE - CLIP_EPS
            rz1 = (cz + 1) * CELL_SIZE - CLIP_EPS
            terrain_cells[(cx, cz)].add_flat_poly(
                "ground.pavement",
                [(rx0, rz0), (rx0, rz1), (rx1, rz1), (rx1, rz0)],
                GROUND_Y,
            )

    # Surveyed parks, grass, forest, squares/plazas, and Rogelio Salmona's Eje Ambiental water basins
    for wid, nds, pts, tags in ways:
        is_closed = len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.2
        if not is_closed:
            continue
        leisure = tags.get("leisure", "")
        landuse = tags.get("landuse", "")
        place = tags.get("place", "")
        natural = tags.get("natural", "")
        amenity = tags.get("amenity", "")
        jitter = stable_hash("surf_" + wid) * 0.008

        # Rogelio Salmona stepped Eje Ambiental water canal basins (ways 516720969..516720985) & Parque Santander fountain
        if natural == "water" or amenity == "fountain":
            ring = clean_ring(pts, 0.08)
            if len(ring) >= 3:
                if poly_signed_area(ring) > 0:
                    ring = list(reversed(ring))
                xs = [p[0] for p in ring]
                zs = [p[1] for p in ring]
                cx0 = max(0, int(math.floor(min(xs) / CELL_SIZE)))
                cx1 = min(7, int(math.floor(max(xs) / CELL_SIZE)))
                cz0 = max(0, int(math.floor(min(zs) / CELL_SIZE)))
                cz1 = min(7, int(math.floor(max(zs) / CELL_SIZE)))
                # Stone rim around basin perimeter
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
                # Basin dark floor + reflective water surface
                for cx in range(cx0, cx1 + 1):
                    for cz in range(cz0, cz1 + 1):
                        rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                        rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                        clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
                        if len(clipped) >= 3:
                            terrain_cells[(cx, cz)].add_flat_poly("station.floor", clipped, PED_Y + 0.04 + jitter)
                            terrain_cells[(cx, cz)].add_flat_poly("station.glass", clipped, PED_Y + 0.24 + jitter)
            continue

        mat = None
        y = PARK_Y
        if place == "square":
            mat = "ground.brickPavers"
            y = PLAZA_Y + jitter
        elif leisure == "pitch":
            mat = "ground.pavement"
            y = PARK_Y + 0.015 + jitter
        elif leisure in ("park", "garden") or landuse in ("grass", "forest", "recreation_ground"):
            mat = "ground.grass"
            y = PARK_Y + jitter
        elif natural in ("wood", "scrub", "grassland"):
            mat = "ground.dirt"
            y = PARK_Y - 0.012 + jitter
        if mat is None:
            continue

        ring = clean_ring(pts, 0.1)
        if len(ring) < 3:
            continue
        xs = [p[0] for p in ring]
        zs = [p[1] for p in ring]
        cx0 = max(0, int(math.floor(min(xs) / CELL_SIZE)))
        cx1 = min(7, int(math.floor(max(xs) / CELL_SIZE)))
        cz0 = max(0, int(math.floor(min(zs) / CELL_SIZE)))
        cz1 = min(7, int(math.floor(max(zs) / CELL_SIZE)))
        for cx in range(cx0, cx1 + 1):
            for cz in range(cz0, cz1 + 1):
                rx0, rz0 = cx * CELL_SIZE + CLIP_EPS, cz * CELL_SIZE + CLIP_EPS
                rx1, rz1 = (cx + 1) * CELL_SIZE - CLIP_EPS, (cz + 1) * CELL_SIZE - CLIP_EPS
                clipped = clip_polygon_rect(ring, rx0, rz0, rx1, rz1)
                if len(clipped) >= 3:
                    terrain_cells[(cx, cz)].add_flat_poly(mat, clipped, y)

    # Chorro de Quevedo central stone fountain pedestal (surveyed square way 449279151)
    add_box_clipped(terrain_cells, "road.curb", 418.6, 535.8, 2.2, 2.2, PLAZA_Y, PLAZA_Y + 0.55)
    add_box_clipped(terrain_cells, "road.separator", 418.6, 535.8, 1.0, 1.0, PLAZA_Y + 0.55, PLAZA_Y + 1.85)

    # -----------------------------------------------------------------------
    # 2. Roads, TransMilenio Eje Ambiental busway, pedestrian promenades
    # -----------------------------------------------------------------------
    TM_BUS_WAY_IDS = {
        "242708697",
        "242708699",
        "889995785",
        "979490575",
        "1550957954",
        "1222853446",
        "89118761",
        "509352039",
    }

    st_fx, st_fz = 0.8573, 0.5148
    st_mid_x = round(0.5 * (50.05 + 94.055), 2)
    st_mid_z = round(0.5 * (89.745 + 116.17), 2)
    eb_stop_pt = (round(st_mid_x - 3.92 * st_fz, 2), round(st_mid_z + 3.92 * st_fx, 2))
    wb_stop_pt = (round(st_mid_x + 3.92 * st_fz, 2), round(st_mid_z - 3.92 * st_fx, 2))

    for wid, nds, pts, tags in ways:
        hw = tags.get("highway", "")
        if not hw:
            continue
        # Deterministic micro-offset eliminates coplanar z-fighting at street intersections
        rj = stable_hash("road_" + wid) * 0.008
        if wid in TM_BUS_WAY_IDS:
            # Align station-side busway pavement to exact flush boarding track at Museo del Oro
            if wid == "242708697":
                pts = [eb_stop_pt if math.hypot(p[0] - 69.62, p[1] - 107.28) < 1.5 else p for p in pts]
            elif wid == "242708699":
                pts = [wb_stop_pt if math.hypot(p[0] - 74.82, p[1] - 97.60) < 1.5 else p for p in pts]
            # Eje Ambiental TransMilenio busway (ref File:Eje ambiental, Bogotá, Colombia.jpg):
            # Brick-flanked flush transitway cleanly layered above pedestrian & local street heights
            hw_bus = 2.4 if tags.get("oneway") == "alternating" else 1.85
            by = BUSWAY_Y + rj * 0.5
            add_clipped_ribbon(road_cells, "road.busway", pts, hw_bus, by, busway_uv=True, busway_tile_m=9.0)
            for sg in (1.0, -1.0):
                # Subtle granite/concrete edge curb flanking busway (kept below busway plane where ways merge)
                add_clipped_ribbon(road_cells, "road.curb", pts, 0.22, CURB_Y + rj * 0.4, center_offset=sg * (hw_bus + 0.22))
                if wid not in ("242708697", "242708699") or sg < 0:
                    add_clipped_ribbon(road_cells, "ground.brickPavers", pts, 2.4, PED_Y + rj * 0.3, center_offset=sg * (hw_bus + 2.7))
            add_dashed_markings(road_cells, pts, y=MARKING_Y + rj * 0.3, dash_len=3.0, gap_len=7.0, half_width=0.07)
        elif hw == "pedestrian":
            # Signature Bogotá terracotta brick pedestrian avenues (Carrera 7, Avenida Jiménez, Calle 12C)
            is_major_ped = any(k in tags.get("name", "") for k in ("Jiménez", "Carrera 7", "Carrera 6"))
            w_ped = 4.2 if is_major_ped else 2.8
            py = PED_Y + rj * 0.5
            add_clipped_ribbon(road_cells, "ground.brickPavers", pts, w_ped, py)
            for sg in (1.0, -1.0):
                add_clipped_ribbon(road_cells, "road.curb", pts, 0.18, py - 0.004, center_offset=sg * (w_ped + 0.18))
            if is_major_ped:
                add_clipped_ribbon(road_cells, "road.tactile", pts, 0.22, py + 0.006, center_offset=0.0)
        elif hw in ("primary", "secondary", "tertiary"):
            lanes = 2
            if "lanes" in tags:
                try:
                    lanes = max(1, int(tags["lanes"]))
                except ValueError:
                    pass
            w_road = max(3.4, lanes * 1.75)
            mat = "road.trunk" if hw == "primary" else "road.asphalt"
            ry = ROAD_Y + 0.008 + rj
            add_clipped_ribbon(road_cells, mat, pts, w_road, ry)
            for sg in (1.0, -1.0):
                add_clipped_ribbon(road_cells, "road.curb", pts, 0.18, ry + 0.014, center_offset=sg * (w_road + 0.18))
                add_clipped_ribbon(road_cells, "ground.sidewalk", pts, 1.1, ry + 0.010, center_offset=sg * (w_road + 1.46))
            if lanes >= 2:
                add_dashed_markings(road_cells, pts, y=ry + 0.012)
        elif hw in ("residential", "unclassified", "living_street"):
            w_road = 3.1
            ry = ROAD_Y + rj
            add_clipped_ribbon(road_cells, "road.asphalt", pts, w_road, ry)
            for sg in (1.0, -1.0):
                add_clipped_ribbon(road_cells, "road.curb", pts, 0.16, ry + 0.012, center_offset=sg * (w_road + 0.16))
                add_clipped_ribbon(road_cells, "ground.sidewalk", pts, 0.9, ry + 0.008, center_offset=sg * (w_road + 1.22))
        elif hw == "service":
            add_clipped_ribbon(road_cells, "road.asphalt", pts, 2.0, ROAD_Y - 0.015 + rj)
        elif hw in ("footway", "steps", "cycleway"):
            add_clipped_ribbon(road_cells, "ground.sidewalk", pts, 1.25, PED_Y - 0.012 + rj)

    # -----------------------------------------------------------------------
    # 3. Surveyed Buildings (705 buildings; Museo del Oro station uses prefab)
    # -----------------------------------------------------------------------
    building_colliders = []
    for wid, nds, pts, tags in ways:
        if "building" not in tags:
            continue
        if wid == MUSEO_STATION_WAY_ID:
            continue
        add_building_to_cells(building_cells, wid, pts, tags)

        # Build compact AABB collider strictly inside tile for significant buildings
        ring = clean_ring(pts, 0.15)
        if len(ring) >= 3:
            area = abs(poly_signed_area(ring))
            xs = [p[0] for p in ring]
            zs = [p[1] for p in ring]
            bx0, bx1 = max(0.05, min(xs)), min(TILE_SIZE - 0.05, max(xs))
            bz0, bz1 = max(0.05, min(zs)), min(TILE_SIZE - 0.05, max(zs))
            if bx1 - bx0 >= 6.0 and bz1 - bz0 >= 6.0 and area >= 120.0:
                # Only emit building colliders for major civic/named or large footprints
                # whose AABB fits cleanly without encroaching on streets
                if tags.get("name") or area >= 450.0:
                    bcx = 0.5 * (bx0 + bx1)
                    bcz = 0.5 * (bz0 + bz1)
                    h, *_ = estimate_building_style(wid, tags, bcx, bcz, area)
                    hx = min(0.42 * (bx1 - bx0), bcx - 0.05, TILE_SIZE - 0.05 - bcx)
                    hz = min(0.42 * (bz1 - bz0), bcz - 0.05, TILE_SIZE - 0.05 - bcz)
                    if hx >= 1.5 and hz >= 1.5:
                        building_colliders.append(
                            {
                                "id": f"col-bldg-{wid}",
                                "feature": f"osm-way-{wid}",
                                "kind": "building",
                                "localCenter": [round(bcx, 2), round(h * 0.5, 2), round(bcz, 2)],
                                "halfExtents": [round(hx, 2), round(h * 0.5, 2), round(hz, 2)],
                                "rotationYXZ": [0.0, 0.0, 0.0],
                            }
                        )

    # -----------------------------------------------------------------------
    # 4. Write per-cell GLB files
    # -----------------------------------------------------------------------
    mat_colors = build_material_preview_colors()
    geometry_entries = []
    cell_tri_totals = defaultdict(int)

    for role, builders in (("terrain", terrain_cells), ("road", road_cells), ("building", building_cells)):
        for cx in range(8):
            for cz in range(8):
                mb = builders[(cx, cz)]
                if mb.triangle_count() == 0:
                    continue
                fname = f"{role}_{cx}_{cz}.glb"
                mats, tris = mb.write_glb(OUT_DIR / fname, mat_colors)
                cell_tri_totals[(cx, cz)] += tris
                geometry_entries.append(
                    {
                        "file": fname,
                        "role": role,
                        "source": SOURCE_TAG,
                        "coverage": f"c1_6_{cx}_{cz}",
                        "materials": mats,
                    }
                )

    # -----------------------------------------------------------------------
    # 5. Coverage patches (all 64 surveyed 80x80m render cells)
    # -----------------------------------------------------------------------
    coverage_entries = []
    for cx in range(8):
        for cz in range(8):
            coverage_entries.append(
                {
                    "id": f"c1_6_{cx}_{cz}",
                    "cell": [cx, cz],
                    "boundsXZ": [cx * 80, cz * 80, (cx + 1) * 80, (cz + 1) * 80],
                    "source": SOURCE_TAG,
                }
            )

    # -----------------------------------------------------------------------
    # 6. Placements (Museo del Oro station, 6 traffic signals, Eje Ambiental poles)
    # -----------------------------------------------------------------------
    placements = []
    colliders = []

    # Ground colliders per cell (top surface at ROAD_Y = 0.17)
    for cx in range(8):
        for cz in range(8):
            colliders.append(
                {
                    "id": f"col-ground-{cx}_{cz}",
                    "feature": f"ground-cell-{cx}_{cz}",
                    "kind": "ground",
                    "localCenter": [cx * 80 + 40.0, round(ROAD_Y - 0.5, 2), cz * 80 + 40.0],
                    "halfExtents": [40.0, 0.5, 40.0],
                    "rotationYXZ": [0.0, 0.0, 0.0],
                }
            )

    # Estación Museo del Oro (OSM way 509352040, TM0120)
    # Surveyed NW end (50.05, 89.745) -> SE end (94.055, 116.17), len=51.33m, axis=(0.8573, 0.5148)
    st_fx, st_fz = 0.8573, 0.5148
    st_yaw = round(math.atan2(st_fx, st_fz), 4)  # ~1.0300 rad
    # Pivot is at carriage module start (7m SE of NW fare entrance)
    st_px = round(50.05 + 7.0 * st_fx, 2)  # 56.05
    st_pz = round(89.745 + 7.0 * st_fz, 2)  # 93.35
    placements.append(
        {
            "id": "station-tm0120",
            "asset": "station.standard",
            "localPosition": [st_px, STATION_FLOOR_Y, st_pz],
            "yaw": st_yaw,
            "source": f"{SOURCE_TAG}; OSM way 509352040 (Estación Museo del Oro, ref TM0120); Wikimedia File:BOG2561.jpg",
            "parameters": {
                "len": 44.3,
                "fit": True,
                "fare": True,
                "name": "Museo del Oro",
                "wagon": 1,
                "doorBays": [2, 6, 10, 13],
                "endWall": True,
                "startWall": False,
                "roof": True,
                "wall": "glass",
            },
        }
    )
    # Platform collider for Museo del Oro (centered on total 51.3m structure)
    st_mid_x = round(0.5 * (50.05 + 94.055), 2)
    st_mid_z = round(0.5 * (89.745 + 116.17), 2)
    colliders.append(
        {
            "id": "col-platform-tm0120",
            "feature": "station-tm0120",
            "kind": "platform",
            "localCenter": [st_mid_x, round(STATION_FLOOR_Y * 0.5, 2), st_mid_z],
            "halfExtents": [2.45, round(STATION_FLOOR_Y * 0.5, 2), 25.6],
            "rotationYXZ": [0.0, st_yaw, 0.0],
        }
    )

    # 6 surveyed traffic signals from OSM
    signal_specs = [
        ("265804341", 379.27, 134.66, -1.52, 5.6, 4.2, "green"),
        ("317470710", 173.50, 139.69, 1.36, 5.6, 4.2, "green"),
        ("4714304214", 12.52, 293.49, -0.58, 5.2, 3.6, "red"),
        ("5015387998", 385.98, 121.36, 2.05, 5.6, 4.2, "red"),
        ("13436260252", 35.10, 74.07, -2.11, 5.6, 4.5, "green"),
        ("13436260253", 8.65, 69.70, 1.03, 5.6, 4.5, "green"),
    ]
    for nid, sx, sz, syaw, ph, al, lamp in signal_specs:
        # Offset pole shaft 2.2m to the right of roadway centerline so cantilever spans over lane cleanly
        # Signal arm extends toward -X; local +X is (cos(yaw), -sin(yaw))
        pole_x = round(max(1.0, min(TILE_SIZE - 1.0, sx + 2.2 * math.cos(syaw))), 2)
        pole_z = round(max(1.0, min(TILE_SIZE - 1.0, sz - 2.2 * math.sin(syaw))), 2)
        fid = f"signal-osm-{nid}"
        placements.append(
            {
                "id": fid,
                "asset": "signal.parametric",
                "localPosition": [pole_x, ROAD_Y, pole_z],
                "yaw": syaw,
                "source": f"{SOURCE_TAG}; OSM node {nid} (highway=traffic_signals)",
                "parameters": {"poleHeight": ph, "armLength": al, "lamp": lamp},
            }
        )
        # Shaft-only collider (open driveable space underneath cantilever)
        colliders.append(
            {
                "id": f"col-{fid}",
                "feature": fid,
                "kind": "fixture",
                "localCenter": [pole_x, round(ROAD_Y + ph * 0.5, 2), pole_z],
                "halfExtents": [0.22, round(ph * 0.5, 2), 0.22],
                "rotationYXZ": [0.0, syaw, 0.0],
            }
        )

    # Streetlight utility poles along surveyed lit Eje Ambiental promenade (way 88855854, lit=yes)
    eje_way = next((pts for wid, _, pts, _ in ways if wid == "88855854"), None)
    if eje_way:
        acc = 0.0
        next_p = 18.0
        pole_i = 0
        for i in range(len(eje_way) - 1):
            a, b = eje_way[i], eje_way[i + 1]
            dx, dz = b[0] - a[0], b[1] - a[1]
            d = math.hypot(dx, dz)
            if d < 0.1:
                continue
            ux, uz = dx / d, dz / d
            while next_p < acc + d:
                t = (next_p - acc) / d
                px = a[0] + dx * t - uz * 3.4  # south edge of pedestrian walk, clear of busway
                pz = a[1] + dz * t + ux * 3.4
                if 4.0 <= px <= TILE_SIZE - 4.0 and 4.0 <= pz <= TILE_SIZE - 4.0:
                    pole_i += 1
                    placements.append(
                        {
                            "id": f"pole-eje-{pole_i:02d}",
                            "asset": "utility.pole",
                            "localPosition": [round(px, 2), PED_Y, round(pz, 2)],
                            "yaw": round(math.atan2(ux, uz), 4),
                            "source": f"{SOURCE_TAG}; OSM way 88855854 (Avenida Jiménez, lit=yes)",
                            "parameters": {"height": 7.5, "kind": "streetlight"},
                        }
                    )
                next_p += 32.0
            acc += d

    colliders.extend(building_colliders)

    # -----------------------------------------------------------------------
    # 7. Directed Lanes, Boundary Ports, and Station Boarding Poses
    # -----------------------------------------------------------------------
    lanes = []
    ports = []
    port_counter = defaultdict(int)

    def register_port(
        pid: str, peer: str, feature: str, kind: str, local_pt: tuple[float, float], y: float, tangent: list[float], width: float, material: str
    ):
        wx = round(TILE_OX + local_pt[0], 2)
        wy = round(y, 2)
        wz = round(TILE_OZ + local_pt[1], 2)
        ports.append(
            {
                "id": pid,
                "peer": peer,
                "feature": feature,
                "kind": kind,
                "world": [wx, wy, wz],
                "tangent": tangent,
                "width": width,
                "material": material,
            }
        )

    def make_way_pts(wid: str) -> list[tuple[float, float]]:
        return next(pts for w, _, pts, _ in ways if w == wid)

    # --- 7A. TransMilenio Eje Ambiental bus-lane network (two-way connected!) ---
    def to_xyz(pts_2d: list[tuple[float, float]], y: float) -> list[list[float]]:
        out = []
        for p in pts_2d:
            pt = [round(p[0], 2), round(y, 2), round(p[1], 2)]
            if not out or out[-1] != pt:
                out.append(pt)
        return out

    # Eastbound west segment (way 242708697 clipped into tile -> ends at merge (123.64, 130.34))
    # Align the station-side stop point cleanly to 3.92m off platform centerline (0.15m door gap)
    eb_stop_pt = (round(st_mid_x - 3.92 * st_fz, 2), round(st_mid_z + 3.92 * st_fx, 2))
    wb_stop_pt = (round(st_mid_x + 3.92 * st_fz, 2), round(st_mid_z - 3.92 * st_fx, 2))

    eb_raw = list(make_way_pts("242708697"))
    eb_raw = [eb_stop_pt if math.hypot(p[0] - 69.62, p[1] - 107.28) < 1.5 else p for p in eb_raw]
    eb_west_runs = clip_polyline_to_tile(eb_raw)
    eb_west_2d, eb_w_sp, _ = eb_west_runs[0]
    eb_west_xyz = to_xyz(eb_west_2d, BUSWAY_Y)
    register_port(
        "port-1_6-tm-eb-w",
        eb_w_sp,
        "tm-eje-ambiental-eb",
        "bus-lane",
        eb_west_2d[0],
        BUSWAY_Y,
        unit_tangent(eb_west_xyz[0], eb_west_xyz[1]),
        3.8,
        "road.busway",
    )

    # Eastbound mid alternating corridor (reversed 889995785 + reversed 979490575: (123.64,130.34) -> (379.27,134.66) -> (476.71,126.34))
    w889 = list(reversed(make_way_pts("889995785")))
    w979 = list(reversed(make_way_pts("979490575")))
    eb_mid_2d = w889 + w979[1:]
    eb_mid_xyz = to_xyz(eb_mid_2d, BUSWAY_Y)

    # Eastbound/northbound to Las Aguas (1550957954 + 1222853446 clipped to z=0)
    w155 = make_way_pts("1550957954")
    w122 = make_way_pts("1222853446")
    eb_la_runs = clip_polyline_to_tile(w155 + w122[1:])
    eb_la_2d, _, eb_la_ep = eb_la_runs[0]
    eb_la_xyz = to_xyz(eb_la_2d, BUSWAY_Y)
    register_port(
        "port-1_6-tm-nb-n",
        eb_la_ep,
        "tm-eje-ambiental-eb",
        "bus-lane",
        eb_la_2d[-1],
        BUSWAY_Y,
        unit_tangent(eb_la_xyz[-2], eb_la_xyz[-1]),
        3.8,
        "road.busway",
    )

    # Westbound returning from Las Aguas loop (way 89118761 clipped from x=640 -> (476.71, 126.34))
    wb_loop_runs = clip_polyline_to_tile(make_way_pts("89118761"))
    wb_loop_2d, wb_loop_sp, _ = wb_loop_runs[0]
    wb_loop_xyz = to_xyz(wb_loop_2d, BUSWAY_Y)
    register_port(
        "port-1_6-tm-wb-e",
        wb_loop_sp,
        "tm-eje-ambiental-wb",
        "bus-lane",
        wb_loop_2d[0],
        BUSWAY_Y,
        unit_tangent(wb_loop_xyz[0], wb_loop_xyz[1]),
        3.8,
        "road.busway",
    )

    # Westbound mid alternating corridor ((476.71,126.34) -> (379.27,134.66) -> (123.64,130.34))
    wb_mid_2d = list(reversed(eb_mid_2d))
    wb_mid_xyz = to_xyz(wb_mid_2d, BUSWAY_Y)

    # Westbound west segment (way 242708699 from (123.64,130.34) -> x=0)
    wb_raw = list(make_way_pts("242708699"))
    wb_raw = [wb_stop_pt if math.hypot(p[0] - 74.82, p[1] - 97.60) < 1.5 else p for p in wb_raw]
    wb_west_runs = clip_polyline_to_tile(wb_raw)
    wb_west_2d, _, wb_w_ep = wb_west_runs[0]
    wb_west_xyz = to_xyz(wb_west_2d, BUSWAY_Y)
    register_port(
        "port-1_6-tm-wb-w",
        wb_w_ep,
        "tm-eje-ambiental-wb",
        "bus-lane",
        wb_west_2d[-1],
        BUSWAY_Y,
        unit_tangent(wb_west_xyz[-2], wb_west_xyz[-1]),
        3.8,
        "road.busway",
    )

    # Ensure exact junction snapping between linked bus lanes
    eb_mid_xyz[0] = eb_west_xyz[-1]
    eb_la_xyz[0] = eb_mid_xyz[-1]
    wb_mid_xyz[0] = wb_loop_xyz[-1]
    wb_west_xyz[0] = wb_mid_xyz[-1]

    lanes.extend(
        [
            {
                "id": "lane-1_6-tm-eb-west",
                "kind": "bus-lane",
                "localCenterline": eb_west_xyz,
                "ports": ["port-1_6-tm-eb-w", None],
                "nextInTile": ["lane-1_6-tm-eb-mid"],
            },
            {
                "id": "lane-1_6-tm-eb-mid",
                "kind": "bus-lane",
                "localCenterline": eb_mid_xyz,
                "ports": [None, None],
                "nextInTile": ["lane-1_6-tm-eb-las-aguas"],
            },
            {
                "id": "lane-1_6-tm-eb-las-aguas",
                "kind": "bus-lane",
                "localCenterline": eb_la_xyz,
                "ports": [None, "port-1_6-tm-nb-n"],
                "nextInTile": [],
            },
            {
                "id": "lane-1_6-tm-wb-loop",
                "kind": "bus-lane",
                "localCenterline": wb_loop_xyz,
                "ports": ["port-1_6-tm-wb-e", None],
                "nextInTile": ["lane-1_6-tm-wb-mid"],
            },
            {
                "id": "lane-1_6-tm-wb-mid",
                "kind": "bus-lane",
                "localCenterline": wb_mid_xyz,
                "ports": [None, None],
                "nextInTile": ["lane-1_6-tm-wb-west"],
            },
            {
                "id": "lane-1_6-tm-wb-west",
                "kind": "bus-lane",
                "localCenterline": wb_west_xyz,
                "ports": [None, "port-1_6-tm-wb-w"],
                "nextInTile": [],
            },
        ]
    )

    # --- 7B. Boarding poses at Estación Museo del Oro (both directions) ---
    # Flush TransMilenio left-side boarding: platform HW=2.50m, bus HW=1.265m, gap=0.155m -> 3.92m offset
    wb_yaw = round(st_yaw - math.pi, 4)
    boarding = [
        {
            "id": "boarding-tm0120-eb",
            "station": "station-tm0120",
            "lane": "lane-1_6-tm-eb-west",
            "vehiclePosition": [eb_stop_pt[0], BUSWAY_Y, eb_stop_pt[1]],
            "doorPosition": [round(st_mid_x - 2.5 * st_fz, 2), STATION_FLOOR_Y, round(st_mid_z + 2.5 * st_fx, 2)],
            "yaw": st_yaw,
        },
        {
            "id": "boarding-tm0120-wb",
            "station": "station-tm0120",
            "lane": "lane-1_6-tm-wb-west",
            "vehiclePosition": [wb_stop_pt[0], BUSWAY_Y, wb_stop_pt[1]],
            "doorPosition": [round(st_mid_x + 2.5 * st_fz, 2), STATION_FLOOR_Y, round(st_mid_z - 2.5 * st_fx, 2)],
            "yaw": wb_yaw,
        },
    ]

    # --- 7C. General traffic lanes & major pedestrian sidewalks with boundary ports ---
    road_lane_entries = []
    start_node_map: dict[tuple[float, float], list[str]] = defaultdict(list)

    for wid, nds, pts, tags in ways:
        hw = tags.get("highway", "")
        if wid in TM_BUS_WAY_IDS:
            continue
        if hw in ("primary", "secondary", "tertiary", "residential"):
            kind = "traffic-lane"
            y_val = ROAD_Y
            width = 3.4
            mat = "road.trunk" if hw == "primary" else "road.asphalt"
            oneway = tags.get("oneway", "no") in ("yes", "1", "true")
        elif hw == "pedestrian" and any(k in tags.get("name", "") for k in ("Jiménez", "Carrera 7", "Carrera 6", "Calle 12C")):
            kind = "sidewalk"
            y_val = PED_Y
            width = 4.0
            mat = "ground.brickPavers"
            oneway = True
        else:
            continue

        runs = clip_polyline_to_tile(pts)
        for r_idx, (run_2d, sp, ep) in enumerate(runs):
            if len(run_2d) < 2:
                continue
            # Forward direction
            fwd_xyz = to_xyz(run_2d, y_val)
            if len(fwd_xyz) < 2:
                continue
            lid = f"lane-1_6-{kind[:3]}-{wid}-{r_idx}"
            sp_id = None
            ep_id = None
            if sp is not None:
                port_counter[f"{sp}-{kind}"] += 1
                sp_id = f"port-1_6-{wid}-{r_idx}-s"
                register_port(sp_id, sp, f"osm-way-{wid}", kind, run_2d[0], y_val, unit_tangent(fwd_xyz[0], fwd_xyz[1]), width, mat)
            if ep is not None:
                port_counter[f"{ep}-{kind}"] += 1
                ep_id = f"port-1_6-{wid}-{r_idx}-e"
                register_port(ep_id, ep, f"osm-way-{wid}", kind, run_2d[-1], y_val, unit_tangent(fwd_xyz[-2], fwd_xyz[-1]), width, mat)

            entry = {
                "id": lid,
                "kind": kind,
                "localCenterline": fwd_xyz,
                "ports": [sp_id, ep_id],
                "nextInTile": [],
            }
            road_lane_entries.append(entry)
            start_node_map[(fwd_xyz[0][0], fwd_xyz[0][2])].append(lid)

            # For two-way residential/tertiary streets, also add reverse lane (offset slightly? No, keep centerline clean
            # with distinct port IDs so opposite direction works seamlessly)
            if not oneway and kind == "traffic-lane":
                rev_2d = list(reversed(run_2d))
                rev_xyz = to_xyz(rev_2d, y_val)
                rlid = f"lane-1_6-{kind[:3]}-{wid}-{r_idx}-rev"
                rsp_id = None
                rep_id = None
                if ep is not None:
                    rsp_id = f"port-1_6-{wid}-{r_idx}-rs"
                    register_port(rsp_id, ep, f"osm-way-{wid}-rev", kind, rev_2d[0], y_val, unit_tangent(rev_xyz[0], rev_xyz[1]), width, mat)
                if sp is not None:
                    rep_id = f"port-1_6-{wid}-{r_idx}-re"
                    register_port(rep_id, sp, f"osm-way-{wid}-rev", kind, rev_2d[-1], y_val, unit_tangent(rev_xyz[-2], rev_xyz[-1]), width, mat)
                rentry = {
                    "id": rlid,
                    "kind": kind,
                    "localCenterline": rev_xyz,
                    "ports": [rsp_id, rep_id],
                    "nextInTile": [],
                }
                road_lane_entries.append(rentry)
                start_node_map[(rev_xyz[0][0], rev_xyz[0][2])].append(rlid)

    # Wire local nextInTile connections where a lane's endpoint exactly meets another lane's start
    lane_by_id = {e["id"]: e for e in road_lane_entries}
    for e in road_lane_entries:
        if e["ports"][1] is not None:
            continue
        end_pt = (e["localCenterline"][-1][0], e["localCenterline"][-1][2])
        for cand_id in start_node_map.get(end_pt, []):
            if cand_id == e["id"]:
                continue
            cand = lane_by_id[cand_id]
            if cand["kind"] != e["kind"]:
                continue
            # Avoid immediate U-turn onto own reverse
            if e["id"].startswith(cand_id) or cand_id.startswith(e["id"]):
                continue
            if math.dist(e["localCenterline"][-1], cand["localCenterline"][0]) <= 0.01:
                e["nextInTile"].append(cand_id)

    lanes.extend(road_lane_entries)

    # -----------------------------------------------------------------------
    # 8. Write handoff.json
    # -----------------------------------------------------------------------
    handoff = {
        "contractVersion": contract["version"],
        "tile": TILE_ID,
        "coverage": coverage_entries,
        "placements": placements,
        "geometry": geometry_entries,
        "colliders": colliders,
        "boarding": boarding,
        "lanes": lanes,
        "ports": ports,
    }
    handoff_path = OUT_DIR / "handoff.json"
    handoff_path.write_text(json.dumps(handoff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Summary stats
    max_cell = max(cell_tri_totals.items(), key=lambda kv: kv[1])
    total_tris = sum(cell_tri_totals.values())
    print(f"Built Tile {TILE_ID} (La Candelaria) -> {handoff_path}")
    print(f"  Coverage cells : {len(coverage_entries)} (8x8 grid)")
    print(f"  Geometry GLBs  : {len(geometry_entries)} ({total_tris:,} total tris)")
    print(f"  Peak cell tris : {max_cell[1]:,} in cell {max_cell[0]} (T0 cap 65,000, T1 cap 28,000)")
    print(f"  Placements     : {len(placements)} (1 station, {len(signal_specs)} signals, {len(placements)-1-len(signal_specs)} poles)")
    print(f"  Colliders      : {len(colliders)}")
    print(f"  Lanes          : {len(lanes)} (6 TransMilenio bus lanes + {len(road_lane_entries)} traffic/pedestrian)")
    print(f"  Boarding poses : {len(boarding)}")
    print(f"  Boundary ports : {len(ports)}")


if __name__ == "__main__":
    main()
