"""Repair disconnected approach extensions on the northern corridors."""

from collections import defaultdict
import numpy as np
import xml.etree.ElementTree as ET
import footbridge_review as bridge
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from roadside_fixtures import read_glb
from route_grade import ground_at

MARKER = "northBridgeApproaches"
NETWORKS = (
    (("3_-9",), ("1074307262", "73102281")),
    (("3_-7",), ("472037293",)),
    (("4_-16",), ("472034174",)),
)
# Broken upper and lower halves of shafts cut by the road-clearance pass.
FRAGMENTS = {
    "-11_7": (-6501.48, 4620.41, 0.4),
    "-21_8": (-13365.52, 5298.82, 0.4),
    "-4_4": (-1928.34, 3155.435, 0.76),
    "1_-7": (1221.48, -4206.51, 0.4),
}
PLAN = [0, 2]


def fragments(path, offset, point, add_accessor, write_glb):
    doc, data = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return 0
    data = bytearray(data)
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    delta = 0
    for part in doc["meshes"][node["mesh"]]["primitives"]:
        if doc["materials"][part["material"]]["name"] != "road.separator":
            continue
        v, ind = mesh_arrays(doc, data, part, scale, origin)
        f = v[ind]
        drop = np.linalg.norm(f[:, :, PLAN] + offset - point[:2], axis=2).max(axis=1) < point[2]
        if drop.any() and not drop.all():
            append_geometry(doc, data, part, f[~drop].reshape(-1, 8), origin, scale, add_accessor)
            delta -= int(drop.sum())
    if delta:
        doc.setdefault("extras", {})[MARKER] = {"delta": delta}
        write_glb(path, doc, compact_views(doc, data))
    return delta


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    networks = [(tiles, ids) for tiles, ids in NETWORKS if tiles[0] in indexed]
    nodes, ways = bridge.survey(osm_dir, project, networks)
    builder = bridge.source_module("build_candelaria_tiles")
    profile = bridge.source_module("network_elevation").WayProfile
    result = {}
    for t, point in FRAGMENTS.items():
        if t not in indexed:
            continue
        spec = indexed[t]
        offset = np.array(list(map(int, t.split("_")))) * size
        delta = fragments(output / spec["mesh"], offset, point, add_accessor, write_glb)
        spec["triangles"] += delta
        result[t] = dict(delta=delta, draws=0)
    for (tile,), ids in networks:
        spec = indexed[tile]
        path = output / spec["mesh"]
        offset = np.array(list(map(int, tile.split("_")))) * size
        surface = bridge.Surface(path, tile, size)

        def height(p):
            return ground_at(packets, size, step, *p)

        old, new = defaultdict(list), defaultdict(list)
        ends = []
        for wid in ids:
            refs, meta = ways[wid]
            p = np.array([nodes[n] for n in refs])
            ends_at_start = wid in ("472034174", "472037293")
            a, b = p[:2] if ends_at_start else p[-1:-3:-1]
            outward = (a - b) / np.linalg.norm(a - b)
            ends.append((a, outward))
            # Only the extraneous tail at an internal junction is removed.
            cells = defaultdict(builder.MeshBuilder)
            top = 5.6 + builder.stable_hash("bj_fb_" + wid) * 0.03
            builder.add_sloped_bridge_ramp(
                cells, a - offset, a + outward * 14 - offset, 1.65, top, 0.34, footbridge=True
            )
            for name, rows in bridge.faces(cells).items():
                old[name].append(rows)
                if name == "station.steel":
                    old["road.separator"].append(rows)
            if wid == "73102281":
                # The west landing has a short connector to the first
                # sidewalk junction. Follow the surveyed footway instead of
                # projecting the crossing tangent across the slip lane.
                root = ET.parse(osm_dir / f"candelaria_{tile}.osm")
                refs2 = [n.get("ref") for n in root.find("way[@id='804343391']").findall("nd")]
                if refs2[-1] != refs[-1]:
                    raise ValueError("Check the Calle 92 sidewalk connector")
                n = root.find(f"node[@id='{refs2[-2]}']")
                foot = np.asarray(project((float(n.get("lon")), float(n.get("lat")))))
                if any(surface.road.nearest(x, 2.0)[0] < 1.4 for x in np.linspace(a, foot, 15)):
                    raise ValueError("Calle 92 approach meets the roadway")
                low = max(surface.walk.heights(foot)) + 0.01
                high = height(a) + top - 0.17
                cells = defaultdict(builder.MeshBuilder)
                stations = np.linspace([a[0], high, a[1]], [foot[0], low, foot[1]], 5)
                bridge.stepped_span(builder, cells, stations, 0.96, offset)
                for name, rows in bridge.faces(cells).items():
                    new[name].append(rows)
                continue
            if wid == "472034174":
                continue
            for name, rows in bridge.original(builder, [wid], nodes, ways, offset).items():
                old[name].append(rows)
            # Replace the full mapped return or staircase, not the
            # elevated crossing to which it connects.
            distance, walk = surface.walk.nearest(a, 1.3)
            if 0.0 < distance < 1.1:
                a = walk + 0.18 * (walk - a) / distance
                p[0 if ends_at_start else -1] = a
            low = max(surface.walk.heights(a), default=height(a) + 0.17) + 0.01
            # Keep short handrail panels even on long, straight OSM spans.
            p = np.array(
                [
                    r
                    for u, v in zip(p, p[1:])
                    for r in np.linspace(u, v, int(np.ceil(np.linalg.norm(v - u) / 2.2)) + 1)[:-1]
                ]
                + [p[-1]]
            )
            s = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
            highpoint = p[-1] if ends_at_start else p[0]
            high = height(highpoint) + 5.45
            levels = np.interp(s, [0, s[-1]], [low, high] if ends_at_start else [high, low])
            xyz = np.column_stack([p[:, 0], levels, p[:, 1]])
            fit = profile(tuple(s), tuple(map(tuple, xyz)), ("footbridge",))
            for name, rows in bridge.geometry(
                builder, [wid], nodes, {wid: ways[wid]}, {wid: fit}, offset, height, lambda p: surface
            ).items():
                new[name].append(rows)
        delta, draws = bridge.update(
            path,
            offset,
            old,
            new,
            {"north": {"ways": ids}},
            height,
            add_accessor,
            write_glb,
            ends,
            marker=MARKER,
        )
        spec["triangles"] += delta
        spec["draws"] += draws
        spec["peakCellTriangles"] += max(delta, 0)
        result[tile] = dict(delta=delta, draws=draws)
    return result
