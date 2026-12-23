"""Remove the added stair across the UNAL west sidewalk and reconnect the median ramp."""

import itertools
import math

import numpy as np
from footbridge_landings import normals
from intersection_surfaces import mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, read_json
from scipy.spatial import cKDTree

CELLS = ("-1_-2", "0_-2", "0_-3")
CENTER = ("0_-2", "0_-3")
DECK = "bridge.unalWalk"
METAL = "fixture.unalMetal"
STONE = "road.unalStone"
Z_TURN = -193.4
Z_END = -151.31
Z_TOP = -160.4
Y_TURN = 3.48
HANDRAIL = (1.0, 0.69, 0.035)
ZINC = (0.65, 0.7, 0.76)
# Midpoints between the inner m8 separator faces at the UNAL switchback.
STATIONS = [-195.5, -194, -174, -162, -150]
CENTER_X = [8.78, 8.645, 6.945, 5.89, 4.605]
HALF_WIDTH = 0.965
OFFSET = 1.055


def axis(z):
    return float(np.interp(z, STATIONS, CENTER_X))


def level(z, upper):
    if upper:
        return float(np.interp(z, [Z_TURN, -162.5, Z_TOP], [Y_TURN, 6.2, 6.2]))
    return float(np.interp(z, [Z_TURN, Z_END], [Y_TURN, 0.20]))


def slab(a, b, width):
    x, y, z = (a + b) / 2
    dx, dy, dz = b - a
    pitch = math.atan2(dy, math.hypot(dx, dz))
    yaw = math.atan2(dx, dz)
    shift = 0.16 * math.sin(pitch)
    return [
        x + shift * math.sin(yaw),
        y - 0.16 * math.cos(pitch),
        z + shift * math.cos(yaw),
        width / 2,
        0.16,
        math.dist(a, b) / 2 + 0.012,
        yaw,
        -pitch,
        1,
    ]


def beam(model, a, b, width, height, tint):
    dx, _, dz = b - a
    across = np.array([dz, 0.0, -dx]) * width / (2 * math.hypot(dx, dz))
    p, q = np.array([0, height / 2, 0]), across
    corners = [-q - p, q - p, q + p, -q + p]
    for i in range(4):
        u, v = corners[i - 1], corners[i]
        model.face(METAL, tint, [a + u, a + v, b + v, b + u])


def guard(model, a, b, existing=False):
    # All heights are measured above the sloping deck at the same chainage.
    rails = [(0.05, 0.105, 0.1, ZINC), (1.13, 0.14, 0.08, ZINC), (0.978, 0.053, 0.054, HANDRAIL)]
    if existing:
        rails = [
            (0.06, 0.1, 0.12, ZINC),
            (1.16, 0.30, 0.12, ZINC),
            (0.91, 0.06, 0.06, HANDRAIL),
            (1.03, 0.06, 0.06, HANDRAIL),
        ]
    for h, w, d, color in rails:
        beam(model, a + [0, h, 0], b + [0, h, 0], w, d, color)
    if model.tier < 2:
        for p, q in ((a, b), (b, a)):
            beam(model, p + [0, 0.17, 0], q + [0, 0.85, 0], 0.024, 0.039, ZINC)
        x, y, z = a
        model.block(METAL, ZINC, x, z, 0.066, 0.094, y + 0.082, y + 1.12)
        if model.tier == 0:
            model.block(METAL, (0.36, 0.41, 0.44), x, z, 0.123, 0.16, y + 0.092, y + 0.126)
            beam(model, a + [0, 0.34, 0], b + [0, 0.34, 0], 0.033, 0.073, ZINC)


# Endpoints of the rail runs clipped by the added stair and by the
# overlapping, formerly level return. Heights here are deck heights.
GAPS = {
    "-1_-2": [
        [(-35.08, 4.28, -144.26), (-34.90, 3.87, -140.44)],
        [(-37.85, 4.23, -143.65), (-37.67, 3.82, -139.83)],
    ],
    "0_-2": [
        [(4.97, 6.20, -154.92), (5.05, 6.20, -157.55), (1.42, 6.20, -158.07)],
        [(7.84, 6.20, -157.30), (7.91, 6.20, -160.08)],
    ],
    "0_-3": [
        [(1.80, 6.20, -160.84), (5.34, 6.20, -160.35)],
    ],
}


def close_gaps(model, cell):
    for line in GAPS.get(cell, ()):
        for a, b in itertools.pairwise(line):
            p = np.linspace(a, b, math.ceil(math.dist(a, b) / 1.45) + 1)
            for x, y in itertools.pairwise(p):
                guard(model, x, y, True)


class ReturnRamp:
    def __init__(self, source, paths):
        # The baked source appended a flight after the final mapped node.
        # Retain exactly the other crossing's mitred deck vertices even where
        # the two decks shared a draw or actually intersected each other.
        layout = read_json(source.parent / "scenegame/bridge-layout.json")
        ways = {s["id"]: s for s in layout["ways"]}
        cross = ways[250]
        pts = np.asarray(cross["p"]) * [1, -1]
        bounds = normals(pts) * cross["w"]
        edges = np.vstack((pts - bounds, pts + bounds))
        self.crossing = cKDTree(edges)
        approach = ways[613]
        old = np.asarray(approach["p"]) * [1, -1]
        mapped = np.array(paths["553412190"].coords)
        if not np.allclose(old[[0, 8, 9, 18]], mapped) or not np.isclose(mapped[-1, 1], Z_END):
            raise ValueError("Check the UNAL return ramp endpoints")
        self.original = (old[:-1] + old[1:]) / 2
        # The high edge of the crossing runs from [1.81,-160.94] to
        # [8.02,-160.08]. Meet it on the existing opening in the railing.
        distance, index = self.crossing.query([8.02, -160.08])
        if distance > 0.05:
            raise ValueError("Recheck upper landing")
        self.join = edges[index]
        self.piers = [
            (axis(z) + side * OFFSET, z, level(z, side > 0) - 0.32)
            for side, stations in ((1, (-166, -180)), (-1, (-179, -166)))
            for z in stations
        ]
        self.piers.append((axis(-194.4) - OFFSET, -194.4, Y_TURN - 0.32))

    def remove_old(self, doc, raw, data, stats):
        """Keep the other bridge. Drop the obsolete pier and generated stair."""
        live = set(doc["scenes"][doc.get("scene", 0)]["nodes"])
        for n in doc["nodes"]:
            live.update(n.get("children", []))
        delta = 0
        for i, node in enumerate(doc["nodes"]):
            cell = node.get("extras", {}).get("chunk")
            if i not in live or "mesh" not in node or cell not in CELLS:
                continue
            if node["name"].startswith("chunk|vehicles|") and cell == "0_-3":
                # The engine removes the static diorama vehicles on load.
                # Omit them before streaming this cell, keeping all live traffic.
                for part in doc["meshes"][node["mesh"]]["primitives"]:
                    accessor = part.get("indices", part["attributes"]["POSITION"])
                    stats["vehicles"] -= doc["accessors"][accessor]["count"] // 3
                del node["mesh"]
                continue
            if not node["name"].startswith("chunk|bridges|"):
                continue
            mesh = doc["meshes"][node["mesh"]]
            for part in mesh["primitives"][:]:
                v, ix = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
                material = doc["materials"][part["material"]]["name"]
                faces = v[ix]
                if material in ("m16", "m17"):
                    keep = self.crossing.query(faces[:, :, [0, 2]])[0].max(axis=1) < 0.01
                elif material == "m15":
                    keep = faces[:, :, 0].mean(axis=1) > -38 if cell != "0_-3" else np.zeros(len(ix), bool)
                else:
                    continue
                delta -= int((~keep).sum())
                if keep.any():
                    append_geometry(
                        doc, data, part, faces[keep].reshape(-1, 8), np.zeros(3), np.ones(3), add_accessor
                    )
                else:
                    mesh["primitives"].remove(part)
            if not mesh["primitives"]:
                del node["mesh"]
        used = sorted({n["mesh"] for n in doc["nodes"] if "mesh" in n})
        mapping = {m: i for i, m in enumerate(used)}
        doc["meshes"] = [doc["meshes"][i] for i in used]
        for n in doc["nodes"]:
            if "mesh" in n:
                n["mesh"] = mapping[n["mesh"]]
        return delta

    def instances(self, meta, instances):
        for rec in meta["inst"]:
            if rec["group"] not in ("bridges", "people") or not rec["count"]:
                continue
            start = rec["mOff"]
            v = instances[start : start + 16 * rec["count"]].reshape(-1, 16)
            x, y, z = v[:, 12:15].T
            if rec["group"] == "people":
                for p in v[(z < -169) & (z > -196) & (x > 3) & (x < 11) & (y > 5)]:
                    upper = p[12] > axis(p[14])
                    p[12] = axis(p[14]) + (OFFSET if upper else -OFFSET)
                    p[13] = level(p[14], upper)
                continue
            # The exporter emits each bridge's instances consecutively. Only
            # the median return reaches the turn north of the two busways.
            ids = np.flatnonzero((x > -50) & (x < 12) & (z < -115) & (z > -201))
            runs = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
            (old,) = [r for r in runs if len(r) and z[r].min() < -192]
            if x[old].min() > -39 or rec["cOff"] >= 0:
                raise ValueError("Recheck UNAL railing instance ranges")
            keep = np.delete(v, old, axis=0)
            v[: len(keep)] = keep
            rec["count"] = len(keep)

    def section(self, z, upper):
        x = axis(z) + (OFFSET if upper else -OFFSET)
        height = level(z, upper)
        if upper and z == Z_TOP:
            return [np.array([a, height, self.join[1] + (a - self.join[0]) * 0.1387]) for a in (5.33, 7.90)]
        return [np.array([x + r, height, z]) for r in (-HALF_WIDTH, HALF_WIDTH)]

    def geometry(self, m, cell):
        bodies = []

        def panel(a, b, c, d, rails):
            # Top edges run east to west. UVs follow the 3 m deck slab texture.
            low = np.array([0, 0.32, 0])
            p = np.array([a, b, c, d])
            if np.cross(b - a, c - a)[1] < 0:
                p = p[::-1]
            m.face(
                DECK,
                (0.98, 0.98, 0.98),
                p,
                np.column_stack(((p[:, 0] - np.interp(p[:, 2], STATIONS, CENTER_X)) / 2, p[:, 2] / 3)),
            )
            m.face(STONE, (0.43, 0.44, 0.44), p[::-1] - low)
            for u, v in rails:
                m.face(STONE, (0.61, 0.62, 0.62), [u, v, v - low, u - low])
                guard(m, u, v)
            bodies.append(slab((a + b) / 2, (c + d) / 2, math.dist(a, b)))

        for upper in (True, False):
            if upper and cell == "0_-2":
                continue
            start, end = (Z_TURN, Z_TOP if upper else -160) if cell == "0_-3" else (-160, Z_END)
            corners = [start] + [z for z in [-174.0, -162.5, -162.0] if start < z < end] + [end]
            cuts = []
            for a, b in itertools.pairwise(corners):
                n = math.ceil((b - a) / 2)
                cuts.extend(a + (b - a) * i / n for i in range(n))
            cuts.append(end)
            for a, b in itertools.pairwise(cuts):
                l, r = self.section(a, upper)
                j, k = self.section(b, upper)
                panel(l, r, k, j, [(l, j), (r, k)])
            if not upper and cell == "0_-2":
                for x, y, z in self.section(end, upper):
                    m.block(METAL, ZINC, x, z, 0.066, 0.094, y, y + 1.14)
        if cell == "0_-3":

            def ends(z):
                return [
                    np.array([axis(z) + x, Y_TURN, z]) for x in (-OFFSET - HALF_WIDTH, OFFSET + HALF_WIDTH)
                ]

            l, r = ends(-195.4)
            j, k = ends(Z_TURN)
            mid = (l + r) / 2
            panel(l, r, k, j, [(l, j), (r, k), (l, mid), (mid, r)])
        for x, z, h in self.piers:
            if cell == "0_-3":
                m.block(STONE, (0.53, 0.5, 0.456), x, z, 0.44, 0.44, -0.16, h)
                m.block(STONE, (0.70, 0.69, 0.65), x, z, 0.84, 0.64, h - 0.19, h)
        return bodies

    def physics(self, doc):
        root = next(n for n in doc["nodes"] if n.get("name") == "transmilenio_world")
        for n in doc["nodes"]:
            if n.get("name") != "pier":
                continue
            x, _, z = n["translation"]
            if (-196 < z < -162 and 4 < x < 10) or (abs(x + 38.617) < 0.01 and abs(z + 141.636) < 0.01):
                n.pop("extras", None)
                n["name"] = "retired"
        for x, z, h in self.piers:
            root["children"].append(len(doc["nodes"]))
            doc["nodes"].append(
                {
                    "name": "pier",
                    "translation": [x, h / 2, z],
                    "scale": [0.22, h / 2, 0.22],
                    "extras": {"data": "physics", "type": "box", "osmWay": "553412190"},
                }
            )

    def fit_slabs(self, meta, slabs_to_add):
        slabs = np.array(meta["bridges"])
        match = cKDTree(slabs[:, [0, 2]]).query(self.original)
        if max(match[0]) > 0.1 or len(np.unique(match[1])) != len(self.original):
            raise ValueError("Unexpected UNAL deck collision layout")
        meta["bridges"] = np.delete(slabs, match[1], axis=0).tolist()

        # SceneryDamage.linkDecks follows the array order. Keep both halves
        # of the lower flight adjacent across the render-cell boundary.
        def distance_from_top(s):
            x, _, z = s[:3]
            if z < Z_TURN:
                return 0
            return Z_TURN - z if x > axis(z) else z - Z_TURN

        meta["bridges"].extend(sorted(slabs_to_add, key=distance_from_top))
