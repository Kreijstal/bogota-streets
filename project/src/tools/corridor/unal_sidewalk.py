"""Fit the west Universidad Nacional ramp forecourt to the original NQS world."""

import itertools
import math
import shutil
import tempfile
from argparse import ArgumentParser
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import shapely as sh
import unal_ramp
from footbridge_review import source_module
from intersection_surfaces import mesh_arrays
from lane_finish import append_geometry
from legacy_road_surfaces import compact_legacy_buffers
from mapped_barriers import IRON as FENCE
from mapped_barriers import build_feature, prism
from nqs_tunnels import surveyed_paths
from pack_tiles import (
    add_accessor,
    load_elevation,
    read_glb,
    read_json,
    seam_adjustment,
    world_xz,
    write_glb,
    write_json,
)
from sidewalk_paving import REPEAT_M
from tunnel_calle26 import cut_faces, triangles

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src/prep/corridor"
PHOTO = "1183252269042598"
MARK = "unalWestSidewalk"
CELLS = {"-1_-3": (-168, -160), "-1_-2": (-160, -128)}
WAYS = ("800830544", "188699718", "188699721", "1025049605", "1091740595", "553412190")
PAVING, CONCRETE, METAL = "ground.unalPavers", "road.unalStone", "fixture.unalMetal"
# Offsets in metres from the carriageway edge, positive towards the campus.
# Registration is approximate. Use the existing lamp and ramp turn as anchors.
HYDRANT = (0.87, -135.75)
LIDS = ((2.42, -137.3, 1.12, 1.36), (0.62, -141.35, 0.43, 0.52))
DRAIN = (0.56, -137.64, 0.48, 0.55)
ROUND = (1.22, -145.60)
IRON = (0.16, 0.17, 0.172)
DARK = (0.045, 0.042, 0.04)
RED = (0.7, 0.042, 0.038)
BAND = (0.48, 0.23, 0.182)


# Crown envelopes estimated from the tree line behind the surveyed fence
# in the street photo. They stay entirely off the pedestrian and road decks.
TREES = [
    (-46.2, -133.2, 9.3),
    (-46.3, -138.55, 9.9),
    (-47.5, -144.1, 10.8),
    (-46.8, -149.15, 10.35),
    (-48.0, -155.45, 9.6),
]
LEAVES = "tree.leaves"
tree_geometry = source_module("tree_geometry")
cell_audit = source_module("corridor")


class Survey:
    def __init__(self, assets, contract, meta, instances):
        project = partial(world_xz, frame=contract["frame"])
        paths = surveyed_paths(ROOT / "osm/candelaria_-1_-1.osm", WAYS, project)
        self.ramp = sh.LineString(paths["188699718"].coords[-4:])
        self.walk = paths["800830544"]
        self.fence = paths["1091740595"]
        self.station = unal_ramp.ReturnRamp(SOURCE, paths)
        self.dem = load_elevation(SOURCE, ROOT)
        # Match the actual outer edge of the southbound lanes at every cross
        # section. Sharing these samples across all tiers prevents curb gaps.
        edge = {}
        for cell in CELLS:
            doc, raw = read_glb(assets / f"chunks/t0/{cell}.glb")
            for node, material, part in roads(doc):
                if material != "m6":
                    continue
                vertices, _ = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
                for x, _, z in vertices[:, :3]:
                    if -168 <= z <= -128:
                        edge[z] = min(edge.get(z, 0), x)
        self.z, self.x = np.array(sorted(edge.items())).T
        if not np.array_equal(self.z, np.arange(-168, -127, 4)):
            raise ValueError("Resurvey the NQS carriageway edge")
        for z, x in edge.items():
            road = sh.Point(x, z)
            if not (4 < road.distance(paths["1025049605"]) < 8 and 2 < road.distance(self.walk) < 4):
                raise ValueError("Road and footway no longer align")
        self.poles = [
            (x, z)
            for x, _, z in matrices(meta, instances, "utility pole")[:, 12:15]
            if -168 < z < -128 and 0 < self.edge(z) - x < 4
        ]
        if len(self.poles) != 2:
            raise ValueError("Recheck lamp and utility pole sockets")
        self.piers = [(x, z) for x, _, z in meta_piers(assets)]

    def edge(self, z):
        return float(np.interp(z, self.z, self.x))

    def level(self, z, y=0.34):
        # The downtown grade correction ties the DEM to the original station
        # world. Lower the two ends to the adjoining 20 cm paving strips.
        x = self.edge(z)
        grade = self.dem(x, z) + seam_adjustment(self.dem, x, z)
        return grade + 0.20 + (y - 0.20) * min(1.0, (z + 168) / 2, (-128 - z) / 2)

    def back(self, z):
        # Chamfer the two outside corners back to the existing sidewalk.
        return min(11.25, 4.12 + 3.58 * (z + 168), 4.12 + 1.80 * (-128 - z))

    def position(self, offset, z):
        return self.edge(z) - offset, z


def meta_piers(assets):
    doc, _ = read_glb(assets / "world.glb")
    for node in doc["nodes"]:
        if node.get("name") == "pier":
            x, y, z = node["translation"]
            if -38 < x < -28 and -168 < z < -128:
                yield x, y, z


def matrices(meta, data, name):
    (record,) = (r for r in meta["inst"] if r["name"] == name)
    start, count = record["mOff"], record["count"]
    return data[start : start + 16 * count].reshape(-1, 16)


def roads(doc):
    live = set(doc["scenes"][doc.get("scene", 0)]["nodes"])
    for node in doc["nodes"]:
        live.update(node.get("children", []))
    for i, node in enumerate(doc["nodes"]):
        if i not in live or "mesh" not in node or not node.get("name", "").startswith("chunk|roads|"):
            continue
        if node["extras"]["chunk"] in CELLS:
            for part in doc["meshes"][node["mesh"]]["primitives"]:
                yield node, doc["materials"][part["material"]]["name"], part


class Model:
    """Collect textured, welded primitives. Vertex tint keeps all hardware in one draw."""

    def __init__(self, survey, tier):
        self.s = survey
        self.tier = tier
        self.parts = defaultdict(list)

    def face(self, material, tint, points, uv=None, normals=None):
        p = np.asarray(points, dtype=float)
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        length = np.linalg.norm(normal)
        if length < 1e-10:
            return
        if uv is None:
            uv = np.delete(p, np.argmax(abs(normal)), axis=1) / (3 if material == CONCRETE else 0.85)
        if normals is None:
            normals = np.tile(normal / length, (len(p), 1))
        v = np.column_stack((p, normals, uv, np.broadcast_to(tint, p.shape)))
        for i in range(1, len(p) - 1):
            self.parts[material].append(v[[0, i, i + 1]])

    def block(self, material, tint, x, z, w, d, bottom, top):
        lo = [(x + u * w / 2, bottom, z + v * d / 2) for u, v in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        hi = [(a, top, b) for a, _, b in lo]
        self.face(material, tint, hi)
        for i in range(4):
            self.face(material, tint, [lo[i - 1], lo[i], hi[i], hi[i - 1]])

    def turn(self, material, tint, origin, profile, sides=16, axis=1):
        """Lathe a section (axial distance, radius), including shoulders and bevels."""
        u, v = (axis + 1) % 3, (axis + 2) % 3
        t = np.arange(sides) * math.tau / sides
        radial = np.zeros((sides, 3))
        radial[:, u], radial[:, v] = np.cos(t), np.sin(t)
        along = np.eye(3)[axis]
        for (h, r), (k, q) in itertools.pairwise(profile):
            a, b = origin + h * along + r * radial, origin + k * along + q * radial
            n = ((k - h) * radial + (r - q) * along) / math.hypot(k - h, q - r)
            for i in range(sides):
                if not q:
                    ids = [i - 1, i, i]
                    points = [a[i - 1], a[i], b[i]]
                else:
                    ids = [i - 1, i, i, i - 1]
                    points = [a[i - 1], a[i], b[i], b[i - 1]]
                self.face(material, tint, points, normals=n[ids] if sides >= 10 else None)

    def paving(self, start, end):
        s = self.s
        # Bands divide the walk into bays. Actual cut-outs keep pavers out
        # of the drain well and avoid a second surface under the access lids.
        holes = []
        if self.tier == 0:
            for offset, z, w, d in (*LIDS, DRAIN):
                x = s.edge(z) - offset
                holes.append(sh.box(x - w / 2, z - d / 2, x + w / 2, z + d / 2))
            holes.append(sh.Point(*s.position(*ROUND)).buffer(0.38, quad_segs=8))
        openings = sh.union_all(holes)
        step = (1, 2, 4)[self.tier]
        breaks = set(range(start, end + 1, step))
        breaks.update(z for z in (-166, -132, -130) if start < z < end)
        if self.tier < 2:
            breaks.update(z + 0.20 for z in range(start, end, 4) if -166 <= z <= -132)
        if self.tier == 0:
            breaks.update(z + 0.5 for z in range(start, end))
        cuts = sorted(breaks)
        for a, b in itertools.pairwise(cuts):
            sections = [0.24, 0.46, 1.30, 1.48, 3.98] if self.tier < 2 else [0.24, 1.48]
            if self.tier == 0:
                sections += [d for d in (4.9, 5.9, 7.6, 9.0, 10.5) if d < min(s.back(a), s.back(b))]
            bays = [[s.position(d, z) for d in [*sections, s.back(z)]] for z in (a, b)]
            for j in range(len(sections)):
                quad = np.array([bays[0][j], bays[0][j + 1], bays[1][j + 1], bays[1][j]])
                band = b - a < 0.3 or j in (0, 2)
                tint = BAND if band else ((0.75, 0.565, 0.50) if j == 1 else (0.68, 0.442, 0.382))
                patch = sh.Polygon(quad)
                faces = triangles(patch.difference(openings)) if patch.intersects(openings) else [quad]
                for plan in faces:
                    if sh.is_ccw(sh.LinearRing(plan)):
                        plan = plan[::-1]
                    points = [(x, s.level(z), z) for x, z in plan]
                    uv = np.column_stack((plan[:, 1], plan[:, 0] - 0.031 * plan[:, 1])) / REPEAT_M
                    shade = np.array([self.shade(x, z) for x, z in plan])
                    self.face(PAVING, shade[:, None] * tint, points, uv)
            x, _ = bays[0][-1]
            y, _ = bays[1][-1]
            self.face(
                CONCRETE,
                (0.52, 0.47, 0.42),
                [(x, s.level(a), a), (x, -0.05, a), (y, -0.05, b), (y, s.level(b), b)],
            )
        self.curbs(start, end)

    def shade(self, x, z):
        ramp = self.s.ramp.distance(sh.Point(x, z))
        shadow = min(1.0, max(0.0, (3.55 - ramp) * 0.48))
        d = min(
            math.hypot(x - a, z - b) for a, b in self.s.poles + self.s.piers + [self.s.position(*HYDRANT)]
        )
        return (
            (
                0.91
                + 0.034 * math.sin(1.43 * x + 0.8 * z)
                + 0.076 * math.cos(3.3 * x - 1.6 * z)
                + 0.043 * math.sin(8.7 * x - 4.8 * z)
            )
            * (1 - 0.59 * shadow)
            * (1 - 0.5 * max(0, 1.1 - d))
        )

    def curbs(self, start, end):
        s = self.s
        # A graded gutter, dark toe, bevel and cap. The narrow end returns
        # expose mortar between successive precast stones.
        profile = [
            (-0.28, 0.163),
            (-0.052, 0.17),
            (0, 0.17),
            (0, 0.329),
            (0.022, 0.355),
            (0.224, 0.355),
            (0.24, 0.34),
        ]
        if self.tier == 2:
            profile = [(-0.28, 0.163), (0, 0.17), (0, 0.355), (0.24, 0.34)]
        for a in range(start, end, 1 if self.tier < 2 else 4):
            b = min(end, a + (1 if self.tier < 2 else 4))

            def section(z, joint=False):
                return [
                    (
                        s.edge(z) - d - (0.009 if joint and d == 0 else 0),
                        (s.level(z, y) if y > 0.2 else y) - (0.007 if joint and y > 0.21 else 0),
                        z,
                    )
                    for d, y in profile
                ]

            rings = [section(a), section(b)]
            if self.tier == 0:
                rings = [section(a, True), section(a + 0.012), section(b - 0.012), section(b, True)]
            for left, right in itertools.pairwise(rings):
                for i in range(len(profile) - 1):
                    intensity = 0.68 if i >= 3 else 0.4 if i == 2 else 0.26 if i == 1 else 0.54
                    if len(rings) > 2 and i >= 2 and (left is rings[0] or right is rings[-1]):
                        intensity *= 0.54
                    tint = intensity * (1 + 0.075 * math.sin(a * 43)) * np.array([0.99, 0.96, 0.93])
                    p = [left[i], left[i + 1], right[i + 1], right[i]]
                    uv = [(z / 3, (x - s.edge(z) - y) / 3) for x, y, z in p]
                    self.face(CONCRETE, tint, p, uv)

    def hardware(self):
        for x, z in self.s.poles:
            y = self.s.level(z)
            self.block(CONCRETE, (0.88, 0.84, 0.77), x, z, 0.66, 0.66, y - 0.024, y + 0.019)
            self.block(METAL, IRON, x, z, 0.54, 0.54, y + 0.019, y + 0.047)
            self.turn(
                METAL,
                (0.4, 0.4, 0.385),
                (x, y, z),
                [(0.045, 0.242), (0.07, 0.242), (0.19, 0.21), (0.25, 0.21), (0.265, 0.155)],
                16,
            )
            if self.tier == 0:
                for a in (-0.208, 0.208):
                    for b in (-0.208, 0.208):
                        self.turn(
                            METAL,
                            (0.5, 0.465, 0.4),
                            (x + a, y, z + b),
                            [(0.045, 0.031), (0.08, 0.031), (0.08, 0)],
                            6,
                        )
                radius = 0.211 if z > -144 else 0.178
                for h in (0.88, 2.52, 2.59):
                    self.turn(
                        METAL,
                        (0.36, 0.35, 0.34),
                        (x, y + h, z),
                        [(0, radius - 0.043), (0, radius), (0.044, radius), (0.044, radius - 0.043)],
                    )
        x, z = self.s.position(*HYDRANT)
        origin = np.array([x, self.s.level(z), z])
        self.turn(METAL, IRON, origin, [(-0.025, 0.169), (0.046, 0.169), (0.06, 0.127)])
        self.turn(
            METAL,
            RED,
            origin,
            [
                (0.05, 0.145),
                (0.09, 0.145),
                (0.1, 0.094),
                (0.36, 0.091),
                (0.395, 0.115),
                (0.54, 0.115),
                (0.59, 0.099),
                (0.60, 0.136),
                (0.637, 0.137),
                (0.67, 0.108),
                (0.71, 0.071),
                (0.724, 0.045),
                (0.724, 0),
            ],
            20,
        )
        self.turn(METAL, (0.32, 0.19, 0.12), origin, [(0.72, 0.035), (0.772, 0.035), (0.772, 0)], 6)
        for axis in (0, 2):
            c = origin + [0, 0.475, 0]
            self.turn(
                METAL,
                RED,
                c,
                [(0.05, 0.075), (0.148, 0.075), (0.152, 0.089), (0.185, 0.089), (0.206, 0.07), (0.206, 0)],
                12,
                axis,
            )
            self.turn(METAL, (0.52, 0.04, 0.021), c, [(0.205, 0.038), (0.245, 0.038), (0.245, 0)], 6, axis)
        if self.tier == 0:
            for a in np.arange(8) * math.pi / 4:
                for h in (0.09, 0.637):
                    c = origin + [0.118 * math.cos(a), h, 0.118 * math.sin(a)]
                    self.turn(METAL, (0.35, 0.17, 0.085), c, [(0, 0.013), (0.016, 0.013), (0.016, 0)], 6)
            self.covers()

    def covers(self):
        for offset, z, w, d in (*LIDS, DRAIN):
            x, y = self.s.edge(z) - offset, self.s.level(z)
            self.block(METAL, DARK, x, z, w, d, y - 0.102, y - 0.075)
            # Poured reveal, flush metal rim, recessed lid or slotted drain.
            for k, thickness, color, material, h in [
                (0, 0.055, (0.9, 0.86, 0.81), CONCRETE, 0.002),
                (0.055, 0.023, IRON, METAL, 0.004),
            ]:
                for side in (-1, 1):
                    self.block(
                        material,
                        color,
                        x + side * (w - 2 * k - thickness) / 2,
                        z,
                        thickness,
                        d - 2 * k,
                        y - 0.074,
                        y + h,
                    )
                    self.block(
                        material,
                        color,
                        x,
                        z + side * (d - 2 * k - thickness) / 2,
                        w - 2 * (k + thickness),
                        thickness,
                        y - 0.074,
                        y + h,
                    )
            if z == DRAIN[1]:
                for a in np.linspace(-0.126, 0.126, 6):
                    self.block(METAL, IRON, x + a, z, 0.021, d - 0.156, y - 0.044, y - 0.002)
            else:
                panels = 2 if w > 0.8 else 1
                for j in range(panels):
                    length = (d - 0.17) / panels
                    pz = z + (j - (panels - 1) / 2) * length
                    self.block(
                        CONCRETE, (0.615, 0.595, 0.552), x, pz, w - 0.17, length - 0.012, y - 0.055, y - 0.002
                    )
                    for side in (-1, 1):
                        self.block(
                            METAL, DARK, x + side * (w * 0.5 - 0.124), pz, 0.025, 0.084, y - 0.003, y + 0.001
                        )
        x, z = self.s.position(*ROUND)
        y = self.s.level(z)
        at = np.array([x, y, z])
        self.turn(CONCRETE, (0.90, 0.855, 0.79), at, [(-0.057, 0.38), (0.002, 0.38), (0.002, 0.33)], 32)
        self.turn(
            METAL, IRON, at, [(-0.033, 0.33), (0.005, 0.33), (0.005, 0.303), (-0.003, 0.297), (-0.003, 0)], 32
        )
        for i in range(-5, 6):
            w = 2 * math.sqrt(0.282**2 - (i * 0.05) ** 2)
            self.block(METAL, (0.27, 0.268, 0.24), x, z + i * 0.05, w, 0.011, y - 0.003, y + 0.002)

    def boundary(self, start, end):
        # The mapped campus fence sits behind the west landing.
        line = self.s.fence.intersection(sh.box(-46, max(start, -166), -40, min(end, -136.71)))
        a, b = np.asarray(line.coords)
        mesh = defaultdict(list)
        if self.tier < 2:
            build_feature(mesh, np.array([a, b]), 1.92, "bar-fence", lambda p: 0.38, "1091740595")
        prism(mesh, CONCRETE, a, b, (-0.08, -0.08), 0.25, 0.46, a)
        for tag, faces in mesh.items():
            for f in faces:
                self.face(
                    METAL if tag == FENCE else CONCRETE,
                    (0.115, 0.143, 0.14) if tag == FENCE else (0.48, 0.46, 0.43),
                    f[:, :3],
                    f[:, 6:] / 3,
                )

    def canopy(self):
        for i, (x, z, h) in enumerate(TREES):
            self.turn(
                CONCRETE, (0.23, 0.158, 0.104), (x, 0, z), [(-0.14, 0.28), (0.52, 0.202), (4.5, 0.15)], 10
            )
            # Use the same welded crown as the other surveyed city trees.
            for j in range((5, 2, 1)[self.tier]):
                dx = [0, -1.7, 1.8, 0.4, -0.5][j]
                dz = [0, 0.9, -0.6, 1.9, -1.95][j]
                r = 3.78 if not j else 2.34
                y = 2.76 if not j else 2.17 + 0.37 * ((i + j) % 3)
                base = (x + dx, y, z + dz)
                bounds = (np.array(base) - [r, 0, r], np.array(base) + [r, h - y - 0.38 * j, r])
                crown = tree_geometry.build_tree_crown([x, 0, z], [x, 4.4, z], bounds, (PHOTO, i, j))
                colors = crown.colors * (0.73 if j else 0.95)
                vertices = np.column_stack(
                    (crown.positions, crown.normals, crown.positions[:, [0, 2]] / 2, colors)
                )
                self.parts[LEAVES].extend(vertices[crown.triangles])

    def supports(self, start, end):
        for x, z in self.s.piers:
            if not start <= z < end:
                continue
            y = self.s.level(z)
            self.block(CONCRETE, (0.79, 0.75, 0.70), x, z, 0.82, 0.82, y - 0.02, y + 0.095)
            self.block(METAL, (0.26, 0.24, 0.21), x, z, 0.66, 0.66, y + 0.095, y + 0.132)
            if self.tier == 0:
                for a in (-0.291, 0.291):
                    for b in (-0.291, 0.291):
                        self.turn(
                            METAL, IRON, (x + a, y, z + b), [(0.13, 0.027), (0.17, 0.027), (0.17, 0)], 6
                        )


def material_index(doc, name, shared, contract):
    index = len(doc["materials"])
    mat = {"name": name}
    doc["materials"].append(mat)
    if not shared:
        return index
    # T0 and T1 refer to the same material instances that the T2 world loads.
    pbr = {"roughnessFactor": 0.89, "metallicFactor": 0}
    mat.update(doubleSided=True, pbrMetallicRoughness=pbr)
    recipe = contract["materials"][name]
    if name == LEAVES:
        pbr["roughnessFactor"] = 1
    elif name == unal_ramp.DECK:
        deck = next(m for m in doc["materials"] if m.get("name") == "m17")
        pbr.update(deck["pbrMetallicRoughness"])
    elif name == PAVING:
        for field, key in (
            ("texture", "baseColorTexture"),
            ("normal", "normalTexture"),
            ("roughness", "metallicRoughnessTexture"),
        ):
            target = mat if field == "normal" else pbr
            target[key] = {"index": len(doc["textures"])}
            doc["textures"].append({"sampler": 0, "source": len(doc["images"])})
            doc["images"].append({"uri": "corridor/textures/" + recipe[field]})
    else:
        curb = next(m for m in doc["materials"] if m.get("name") == "m12")
        pbr["baseColorTexture"] = curb["pbrMetallicRoughness"]["baseColorTexture"]
        if name == METAL:
            pbr.update(roughnessFactor=recipe["roughnessFactor"], metallicFactor=recipe["metalness"])
    return index


def write_part(doc, data, scene, cell, material, index, faces, group, marker=MARK):
    v, indices = np.unique(np.asarray(faces, dtype="<f4").reshape(-1, 11), axis=0, return_inverse=True)
    attrs = {}
    for key, values in [
        ("POSITION", v[:, :3]),
        ("NORMAL", v[:, 3:6]),
        ("TEXCOORD_0", v[:, 6:8]),
        ("COLOR_0", v[:, 8:]),
    ]:
        bounds = [values.min(0).tolist(), values.max(0).tolist()] if key == "POSITION" else None
        attrs[key] = add_accessor(doc, data, values, 5126, len(v), f"VEC{values.shape[1]}", 34962, bounds)
    if len(v) > 65535:
        raise ValueError("Split oversize sidewalk primitive")
    accessor = add_accessor(doc, data, indices.astype("<u2"), 5123, indices.size, "SCALAR", 34963)
    scene.append(len(doc["nodes"]))
    doc["nodes"].append(
        {
            "name": f"chunk|{group}|{cell}",
            "mesh": len(doc["meshes"]),
            "extras": {
                "keep": 1,
                "cs": int(material in (METAL, LEAVES) or group in ("bridges", "buildings")),
                "group": group,
                "chunk": cell,
                marker: True,
            },
        }
    )
    doc["meshes"].append(
        {"name": material, "primitives": [{"material": index, "attributes": attrs, "indices": accessor}]}
    )
    return indices.size // 3


def collisions(doc, survey):
    root = next(n for n in doc["nodes"] if n.get("name") == "transmilenio_world")

    def collider(name, x, z, width, length, top, yaw=0, base=0.14):
        root["children"].append(len(doc["nodes"]))
        doc["nodes"].append(
            {
                "name": name,
                "translation": [x, (top + base) / 2, z],
                "rotation": [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)],
                "scale": [width / 2, (top - base) / 2, length / 2],
                "extras": {"data": "physics", "type": "box", MARK: True},
            }
        )

    fence = survey.fence.intersection(sh.box(-46, -166, -40, -136.71))
    a, b = np.array(fence.coords)
    collider("UNAL fence", *(a + b) / 2, 0.08, math.dist(a, b), 2.3, math.atan2(*(b - a)))
    for x, z, _ in TREES:
        collider("UNAL tree", x, z, 0.34, 0.34, 4.4)
    joins = [-168, -167, -166, *range(-164, -131, 4), -131, -130, -129, -128]
    for i, j in itertools.pairwise(joins):
        z = (i + j) / 2
        width = survey.back(z)
        yaw = math.atan((survey.edge(j) - survey.edge(i)) / (j - i))
        for name, offset, w, height in [
            ("UNAL sidewalk", 0.24, width - 0.24, 0.34),
            ("UNAL curb", 0, 0.24, 0.355),
        ]:
            collider(name, survey.edge(z) - offset - w / 2, z, w, j - i + 0.018, survey.level(z, height), yaw)
    x, z = survey.position(*HYDRANT)
    collider("UNAL hydrant", x, z, 0.24, 0.24, survey.level(z) + 0.76, base=survey.level(z))


def patch(path, dest, survey, tier, contract, meta):
    doc, raw = read_glb(path)
    if MARK in doc.get("extras", {}):
        raise ValueError(f"Use unmixed original tiers for {path}")
    data = bytearray(raw)
    scene = doc["scenes"][doc.get("scene", 0)]["nodes"]
    if tier == 2:
        scene = next(n for n in doc["nodes"] if n.get("name") == "world_visual")["children"]
        collisions(doc, survey)
        survey.station.physics(doc)
    stats = meta["tiers"]["stats"][f"T{tier}"]
    bridge_delta = survey.station.remove_old(doc, raw, data, stats)
    # Retire all four old flat strips in the footprint, including the small
    # spur that joined the ramp across the -160 m cell boundary.
    region = sh.box(-41, -168, -26.8, -128)
    delta = 0
    for node, tag, part in roads(doc):
        if tag not in ("m10", "m11", "m12", "m13"):
            continue
        v, ind = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
        kept = cut_faces(v[ind], region, np.zeros(2))
        if kept is None:
            continue
        delta += len(kept) - len(ind)
        append_geometry(doc, data, part, kept.reshape(-1, 8), np.zeros(3), np.ones(3), add_accessor)
    materials = {}
    slabs = []
    for cell in [*CELLS, *unal_ramp.CENTER]:
        if tier != 2 and path.stem != cell:
            continue
        m = Model(survey, tier)
        if cell in CELLS:
            start, end = CELLS[cell]
            m.paving(start, end)
            m.boundary(start, end)
            if cell == "-1_-2":
                m.canopy()
            if tier < 2:
                m.supports(start, end)
                if cell == "-1_-2":
                    m.hardware()
            elif cell == "-1_-2":
                x, z = survey.position(*HYDRANT)
                m.turn(METAL, RED, (x, 0.34, z), [(0, 0.11), (0.65, 0.11), (0.74, 0)], 8)
        else:
            slabs.extend(survey.station.geometry(m, cell))
            unal_ramp.close_gaps(m, cell)
        for material, faces in m.parts.items():
            if material not in materials:
                materials[material] = material_index(doc, material, tier == 2, contract=contract)
            n = write_part(
                doc,
                data,
                scene,
                cell,
                material,
                materials[material],
                faces,
                "roads" if cell in CELLS else "bridges",
            )
            if cell in CELLS:
                delta += n
            else:
                bridge_delta += n
        if cell == "-1_-2":
            rails = Model(survey, tier)
            unal_ramp.close_gaps(rails, cell)
            bridge_delta += write_part(
                doc, data, scene, cell, METAL, materials[METAL], rails.parts[METAL], "bridges"
            )
    if tier == 2:
        survey.station.fit_slabs(meta, slabs)
    stats["bridges"] += bridge_delta
    stats["roads"] += delta
    doc.setdefault("extras", {})[MARK] = {"mapillary": PHOTO, "osmWays": WAYS}
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_glb(dest, doc, compact_legacy_buffers(doc, data), compress=False)
    return delta, bridge_delta


def fit_people(meta, instances, survey):
    # Legs, torso, hair and backpack are separate instance sets. Snap all
    # components together, leaving the people already up on the deck alone.
    for r in meta["inst"]:
        if r["group"] != "people" or not r["name"].startswith("people "):
            continue
        for mat in matrices(meta, instances, r["name"]):
            x, y, z = mat[12:15]
            if -168 < z < -128 and -36 < x < -28 and abs(y - 0.2) < 0.01:
                mat[12] = survey.edge(z) - (2.12 if z > -153 else 2.71)
                mat[13] = survey.level(z)


def install(assets):
    contract = read_json(SOURCE / "contract.json")
    meta = read_json(assets / "world_meta.json")
    if MARK in meta:
        return
    instances = np.fromfile(assets / "world_inst.bin", "<f4")
    survey = Survey(assets, contract, meta, instances)
    fit_people(meta, instances, survey)
    survey.station.instances(meta, instances)
    cells = {c["cell"]: c for c in meta["tiers"]["cells"]}
    cells["0_-3"]["groups"].remove("vehicles")
    for tier in range(3):
        meta["tiers"]["stats"][f"T{tier}"]["inst:bridges"] = sum(
            rec["count"] * rec["tris"]
            for rec in meta["inst"]
            if rec["group"] == "bridges" and f"t{tier}" in rec["tiers"]
        )
    with tempfile.TemporaryDirectory(dir=assets) as stage:
        folder = Path(stage)
        for tier in range(3):
            files = (
                ["world.glb"]
                if tier == 2
                else [f"chunks/t{tier}/{k}.glb" for k in [*CELLS, *unal_ramp.CENTER]]
            )
            for filename in files:
                dest = folder / filename
                delta, bridge_delta = patch(assets / filename, dest, survey, tier, contract, meta)
                if tier == 2:
                    meta["tiers"]["worldBytes"] = dest.stat().st_size
                else:
                    cell = cells[dest.stem]
                    cell["tris"][tier] = cell_audit.count_triangles(read_glb(dest)[0])
                    cell["bytes"][tier] = dest.stat().st_size
                print(f"{filename} roads {delta:+d}, bridge {bridge_delta:+d}")
        instances.tofile(folder / "world_inst.bin")
        meta[MARK] = {"mapillary": PHOTO, "osmWays": WAYS}
        write_json(folder / "world_meta.json", meta)
        write_json(folder / "bridges.json", meta["bridges"])
        for path in folder.rglob("*"):
            if path.is_file():
                dest = assets / path.relative_to(folder)
                if dest.exists():
                    shutil.copymode(dest, path)
                path.replace(dest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    install(parser.parse_args().assets)
