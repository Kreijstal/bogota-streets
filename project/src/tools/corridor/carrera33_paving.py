"""Reconcile both at-grade turns across the NQS at Carrera 33 in all three distance tiers."""

from pathlib import Path

import numpy as np
import shapely as sh
from shapely.ops import substring

from intersection_surfaces import mesh_arrays
from lane_finish import append_geometry
from legacy_road_surfaces import compact_legacy_buffers
from nqs_tunnels import surveyed_paths
from regulatory_signage import PLAN, unit, normal2
from roadside_fixtures import read_glb
from tunnel_calle26 import cut_faces, triangles

OUT = ("915335616", "1006826688", "915154161", "1006826691")
IN = ("589307070", "589678023", "1006826685")
MARKER = "carrera33Junction"
CELLS = ("-1_6", "-2_6", "-3_7")


def chain(paths, keys):
    return sh.LineString([paths[keys[0]].coords[0]] + [p for k in keys for p in paths[k].coords[1:]])


def face(points, y, uv):
    v = np.zeros((3, 8))
    v[:, PLAN] = points
    v[:, 1] = y
    v[:, 4] = 1
    v[:, 6:] = uv
    return v if np.linalg.det(points[1:] - points[0]) < 0 else v[::-1]


def clip(verts, area):
    # The sides of the raised kerbs project to lines, not polygons.
    # Split these in their own vertical plane to keep matching ends on
    # the cap, bevel and sides, including the texture coordinates.
    q = verts[:, :, PLAN]
    vertical = abs(np.linalg.det(q[:, 1:] - q[:, :1])) < 1e-6
    new = []
    if not vertical.all():
        rest = cut_faces(verts[~vertical], area, np.zeros(2))
        new.extend(verts[~vertical] if rest is None else rest)
    for tri in verts[vertical]:
        p = tri[:, PLAN]
        axis = np.ptp(p, axis=0).argmax()
        a, b = p[p[:, axis].argmin()], p[p[:, axis].argmax()]
        if np.linalg.norm(a - b) < 1e-6:
            continue
        edge = sh.LineString([a, b])
        if not edge.intersects(area):
            new.append(tri)
            continue
        d = unit(b - a)
        yz = np.column_stack(((p - a) @ d, tri[:, 1]))
        basis = yz[1:] - yz[:1]
        if abs(np.linalg.det(basis)) < 1e-8:
            continue
        lift = np.linalg.solve(basis, tri[1:] - tri[:1])
        for seg in sh.get_parts(edge.difference(area)):
            if seg.is_empty:
                continue
            lo, hi = np.sort((np.asarray(seg.coords)[[0, -1]] - a) @ d)
            for x in triangles(sh.Polygon(yz).intersection(sh.box(lo, -1, hi, 2))):
                piece = tri[0] + (x - yz[0]) @ lift
                new.append(
                    piece
                    if np.dot(np.cross(*np.diff(piece[:, :3], axis=0)), tri[0, 3:6]) > 0
                    else piece[::-1]
                )
    return np.asarray(new).reshape(-1, 3, 8)


def crosses(ways):
    west = chain(ways, OUT)
    east = chain(ways, IN)
    # The outer edge moves west between the two through-road sections.
    # Match the existing curb cuts, including the flare at the second turn.
    through = sh.Polygon(
        [
            (-74.2, 496),
            (-74.55, 515),
            (-74.9, 535.96),
            (-78.85, 540),
            (-78.85, 554),
            (-59.0, 554),
            (-53.7, 496),
        ]
    )
    outbound = substring(west, 0, 47).buffer(3.77, cap_style="flat")
    inbound = substring(east, east.length - 46, east.length).buffer(3.77, cap_style="flat")
    # Two road edges run through the other road's opening. Trim each at
    # the swept carriageway, leaving the raised separators on the islands.
    foot = sh.union_all([outbound, inbound, through])
    dividers = through.intersection(sh.union_all([outbound, inbound]).buffer(0.98))
    markings = sh.union_all([inbound, outbound]).intersection(through.buffer(1.0))
    # At the other end the two ways share an OSM split node. Remove
    # only the part of the continuous divider that spans the fork.
    fork = sh.LineString([(-216.44, 626.73), (-206.8, 616.3), (-199.5, 609.3), (-192.0, 602.6)])
    dividers = dividers.union(fork.buffer(2.32, cap_style="square"))
    return west, east, through, foot, dividers, markings


def turn_strip(west, existing):
    # The connector is a single PSV lane at the median. Widen it to meet
    # the two lanes on Carrera 33. Keep the concrete grain along the bend.
    s0 = np.linalg.norm(np.diff(np.array(west.coords), axis=0), axis=1).cumsum()
    sections = []
    for s in [0, *s0[:8]]:
        p = np.array(west.interpolate(s).coords[0])
        n = normal2(
            unit(
                np.array(west.interpolate(s + 0.1).coords[0])
                - np.array(west.interpolate(max(0, s - 0.1)).coords[0])
            )
        )
        width = np.interp(s, [0, 6, s0[6]], [1.84, 2.1, 3.7])
        sections.append((p - n * width, p + n * width, s))
    for (a, b, s), (c, d, t) in zip(sections, sections[1:]):
        p = np.array([a, b, d, c])
        uv = np.array([[0, s], [1, s], [1, t], [0, t]]) / [1, 9.0]
        for k in [[0, 1, 2], [0, 2, 3]]:
            tri = p[k]
            texture = np.linalg.solve(tri[1:] - tri[:1], uv[k][1:] - uv[k][:1])
            for q in triangles(sh.Polygon(tri).difference(existing)):
                yield face(q, 0.18, uv[k[0]] + (q - tri[0]) @ texture)


def guides(line, lo, hi, offset, period=3.0):
    for s in np.arange(lo, hi - 1.0, period):
        stripe = (
            substring(line, s, s + period * 0.45).offset_curve(offset).buffer(0.067, cap_style="flat")
        )
        for q in triangles(stripe):
            yield face(q, 0.211, np.zeros((3, 2)))


def trim_collisions(doc, cut):
    # The world also carries a rotated physics box per separator. Clip
    # their centre segments to the same openings as the visible concrete.
    for node in doc["nodes"]:
        if node.get("name") != "separator" or node.get("extras", {}).get("data") != "physics":
            continue
        pos = np.asarray(node["translation"])
        if not (-230 < pos[0] < -49 and 482 < pos[2] < 645):
            continue
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        half = node["scale"][2]
        tangent = np.array([2 * (x * z + w * y), 1 - 2 * (x * x + y * y)])
        axis = sh.LineString([pos[PLAN] + k * half * tangent for k in (-1, 1)])
        if not axis.intersects(cut):
            continue
        fragments = [seg for seg in sh.get_parts(axis.difference(cut)) if seg.length > 0.15]
        if not fragments:
            node.pop("extras")
            node["name"] = "trimmed divider"
        else:
            if len(fragments) > 1:
                raise ValueError("Check second divider end")
            seg = fragments[0]
            pos[PLAN] = np.array(seg.coords).mean(axis=0)
            node["translation"] = pos.tolist()
            node["scale"][2] = seg.length * 0.5


def move_fixture(assets, meta):
    # One lamp originally stood directly below the raised carriageway.
    # Preserve the pole, arm and luminaire as a single installation. Its
    # collision boxes are built from the same three instance transforms.
    path = assets / "world_inst.bin"
    buffer = np.fromfile(path, dtype="<f4")
    offsets = {"utility pole": 0.0, "utility crossarm": 1.10, "streetlight head": 2.2}
    for record in meta["inst"]:
        if record["name"] not in offsets:
            continue
        start = record["mOff"]
        matrices = buffer[start : start + 16 * record["count"]].reshape(-1, 16)
        x = -75.18 + offsets[record["name"]]
        match = (abs(matrices[:, 12] - x) < 0.04) & (abs(matrices[:, 14] - 520) < 0.04)
        matrices[match, 12] -= 0.65
        matrices[match, 14] += 8.25

    # Keep both street trees on the verge when the western approach widens.
    def matrices(k):
        record = meta["inst"][k]
        start = record["mOff"]
        return buffer[start : start + 16 * record["count"]].reshape(-1, 16)

    trunks, leaves = matrices(24), matrices(25)
    for x, z in ((-193.2, 599.3), (-202.0, 605.9)):
        mask = np.hypot(trunks[:, 12] - x, trunks[:, 14] - z) < 0.10
        if mask.any():
            crown = np.hypot(leaves[:, 12] - x, leaves[:, 14] - z) < 3.9
            for group, pick in ((trunks, mask), (leaves, crown)):
                group[pick, 12] -= 1.07
                group[pick, 14] -= 1.44
    buffer.tofile(path)


def patch(path, parameters, add_accessor, write_glb):
    doc, raw = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return None
    west, east, through, foot, divider, markings = parameters
    active = set(doc["scenes"][doc.get("scene", 0)]["nodes"])
    for node in doc["nodes"]:
        active.update(node.get("children", []))
    parts = {}
    for i, node in enumerate(doc["nodes"]):
        key = node.get("name", "")
        if i not in active or "mesh" not in node or not key.startswith("chunk|roads|"):
            continue
        cell = key.rsplit("|", 1)[-1]
        if cell not in CELLS:
            continue
        for part in doc["meshes"][node["mesh"]]["primitives"]:
            tag = doc["materials"][part["material"]]["name"]
            if node.get("extras", {}).get("cs"):
                tag += "-upper"
            if tag not in ("m5-upper", "m6", "m7", "m8", "m9", "m10", "m11", "m12", "m13", "m14"):
                continue
            v, ix = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
            if cell == "-3_7" and tag not in ("m8", "m14"):
                continue
            parts[cell, tag] = part, v[ix].astype(float)
    if path.name == "world.glb":
        trim_collisions(doc, divider)
    binary = bytearray(raw)
    delta = 0
    for (cell, tag), (part, verts) in parts.items():
        main = cell == CELLS[0]
        if tag in ("m6", "m7", "m5-upper") and not main:
            continue
        if tag == "m6":
            # Continue the general lanes under both turns. The existing
            # road stops at z=536 and only resumes beyond the curve.
            gap = through.intersection(sh.box(-80, 532, -55, 553))
            covered = sh.union_all(sh.polygons(verts[:, :, PLAN]))
            extra = [face(q, 0.155, q * [1 / 7, -1 / 7]) for q in triangles(gap.difference(covered), 8)]
            kept = np.concatenate([verts, extra])
        elif tag == "m7":
            existing = sh.union_all(sh.polygons(verts[:, :, PLAN]))
            kept = np.concatenate([verts, list(turn_strip(west, existing))])
        elif tag == "m5-upper":
            # A flat duplicate of the bridge was drawn over the through lanes.
            kept = clip(verts, through.buffer(0.12))
        elif tag == "m9":
            kept = clip(verts, markings)
            if main:
                kept = np.concatenate(
                    [
                        kept,
                        list(guides(west, 4, 26, 0)),
                        list(guides(east, east.length - 34, east.length - 6, 0)),
                    ]
                )
        else:
            kept = clip(verts, divider if tag in ("m8", "m14") else foot)
        if len(kept) == len(verts) and np.array_equal(kept, verts):
            continue
        delta += len(kept) - len(verts)
        append_geometry(doc, binary, part, kept.reshape(-1, 8), np.zeros(3), np.ones(3), add_accessor)
    doc.setdefault("extras", {})[MARKER] = True
    write_glb(path, doc, compact_legacy_buffers(doc, binary), compress=False)
    return delta


def apply(assets, osm, project, add_accessor, write_glb):
    from pack_tiles import read_json, write_json

    ways = surveyed_paths(osm / "candelaria_-1_0.osm", OUT + IN, project)
    parameters = crosses(ways)
    meta = read_json(assets / "world_meta.json")
    cells = {e["cell"]: e for e in meta["tiers"]["cells"]}
    for tier in range(3):
        paths = (
            [assets / "world.glb"] if tier == 2 else [assets / f"chunks/t{tier}/{k}.glb" for k in CELLS]
        )
        for path in paths:
            delta = patch(path, parameters, add_accessor, write_glb)
            if delta is None:
                continue
            if tier == 2:
                meta["tiers"]["worldBytes"] = path.stat().st_size
            else:
                cells[path.stem]["tris"][tier] += delta
                cells[path.stem]["bytes"][tier] = path.stat().st_size
            meta["tiers"]["stats"][f"T{tier}"]["roads"] += delta
    # The through lanes were cut at the first BRT crossing and the 48 m
    # gap exceeded the game's 10 m limit for joining downstream traffic.
    for lane in meta["lanes"]:
        x, z = lane["pts"][-1]
        if -72 < x < -66 and 500 < z < 501:
            target = (-73.19 if not lane["lane"] else -69.9, 548.5)
        elif -62 < x < -60 and 536 < z < 537:
            target = (-62.97, 554.19)
        else:
            continue
        end = min(
            (r["pts"][0] for r in meta["lanes"] if r["lane"] == lane["lane"]),
            key=lambda q: np.linalg.norm(np.subtract(q, target)),
        )
        if np.linalg.norm(np.subtract(end, target)) > 0.2:
            raise ValueError("Check NQS downstream traffic paths")
        lane["pts"].extend(
            np.linspace([x, z], end, 1 + int(np.ceil((end[1] - z) / 6.0)))[1:].round(5).tolist()
        )
    move_fixture(assets, meta)
    write_json(assets / "world_meta.json", meta)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pack_tiles import read_json, world_xz, add_accessor, write_glb

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    frame = read_json(root / "src/prep/corridor/contract.json")["frame"]
    apply(args.assets, root / "osm", lambda p: world_xz(p, frame), add_accessor, write_glb)
