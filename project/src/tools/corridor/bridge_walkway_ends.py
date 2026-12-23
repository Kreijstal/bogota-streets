"""Return elevated paths to surveyed sidewalks without changing the stacked spans.

Each entry names an OSM way, its connected end and the length of the existing
approach. A zero run indicates a deck-level junction, with no descent at all.
"""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
import shapely as sh
import footbridge_review as walk
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import PLAN, unit
from roadside_fixtures import read_glb, read_surfaces, SurfaceIndex
from route_grade import ground_at

MARKER = "surveyedWalkwayEnds"
RETURNS = {
    "-3_3": [("612852872", 0, 51.7)],
    "-4_5": [("36767545", 0, 28.6)],
    "-8_7": [("553686594", 0, 35.1), ("553686605", 0, 0.0)],
    "-10_7": [("1016662407", -1, 36.0)],
    "-21_8": [("553975508", 0, 0.0), ("553975509", 0, 0.0)],
}
STAIRS = (
    "1017943548",
    "1038930220",
    "500282190",
    "500282191",
    "500282192",
    "500282193",
    "500282194",
    "500282196",
    "500282197",
    "630376244",
)
NETWORKS = {"1_-7": STAIRS, "3_-8": ("539433346",)}
TILES = sorted([*RETURNS, *NETWORKS])
CANAL_STAIRS = ("553686600", "1017903796")


def network(builder, path, tile, group, nodes, ways, base, ground, add_accessor, write_glb):
    layer = walk.Surface(path, tile, 640)
    path_nodes = nodes.copy()
    # The east curb of the little service drive clips the lower flight.
    # Centre it on the sidewalk where it joins footway 502486892.
    if tile == "1_-7":
        ref = ways["500282191"][0][-1]
        path_nodes[ref] = nodes[ref] + [0.85, -0.35]
    else:
        ref = ways["539433346"][0][-1]
        path_nodes[ref] = nodes[ref] + [0.55, 0.0]
    profile = walk.source_module("network_elevation").WayProfile
    fit, report = walk.profiles(group, path_nodes, ways, ground, lambda p: layer, profile)
    ends = []
    for wid in group:
        refs = ways[wid][0]
        for a, b in ((refs[0], refs[1]), (refs[-1], refs[-2])):
            ends.append((nodes[a], unit(nodes[a] - nodes[b])))
    old = walk.original(builder, group, nodes, ways, base)
    new = walk.geometry(builder, group, path_nodes, ways, fit, base, ground, lambda p: layer)
    return walk.update(
        path,
        base,
        {k: [v] for k, v in old.items()},
        {k: [v] for k, v in new.items()},
        {group[0]: dict(report, ways=group)},
        ground,
        add_accessor,
        write_glb,
        ends,
        marker=MARKER,
    )


def canal_steps(builder, deck, nodes, ways, base, ground):
    # OSM puts the stairs on a short level spur at the upper landing.
    # The canal elevation correction had raised the bottom by almost 10 m.
    a, b = [nodes[r] for r in ways[CANAL_STAIRS[0]][0]]
    c = nodes[ways[CANAL_STAIRS[1]][0][-1]]
    high = max(deck.heights(a))
    low = ground(c) + 0.175
    cells = defaultdict(builder.MeshBuilder)
    start = np.array([a[0], high, a[1]])
    turn = np.array([b[0], high, b[1]])
    end = np.array([c[0], low, c[1]])
    builder.add_profiled_walk_span(cells, [start, turn], 1.05, {}, *base, lambda x, z: True)
    walk.stepped_span(builder, cells, np.linspace(turn, end, 6), 1.05, base)
    return walk.original(builder, CANAL_STAIRS, nodes, ways, base), walk.faces(cells)


def repair(builder, path, entries, nodes, ways, base, ground, add_accessor, write_glb):
    # The station branches on the canal have elevated approaches. Their
    # vertical coordinates were raised after clipping. Identify only the
    # original panels of the artificial tails, using their plan vertices.
    cells = defaultdict(builder.MeshBuilder)
    ends = []
    reshape = []
    deck = SurfaceIndex()
    read_surfaces(path, [base[0], 0.0, base[1]], {"bridge.footdeck": deck})
    deck.finalize()
    for wid, end, run in entries:
        refs = ways[wid][0][:: 1 if end == 0 else -1]
        p, q = nodes[refs[0]], nodes[refs[1]]
        outward = unit(p - q)
        ends.append((p, outward))
        top = 5.6 + builder.stable_hash("bj_fb_" + wid) * 0.03
        builder.add_sloped_bridge_ramp(
            cells, p - base, p - base + 14 * outward, 1.65, top, 0.34, footbridge=True
        )
        if run:
            source = walk.original(builder, [wid], nodes, ways, base)
            line = sh.LineString([nodes[r] for r in refs])
            high = max(deck.heights(p))
            shift = high - (ground(p) + 0.185)
            reshape.append((wid, source, line, run, shift))
    old = walk.faces(cells)
    old["road.separator"] = old["station.steel"]
    canal = any(wid == "553686594" for wid, _, _ in entries)
    remove, add = canal_steps(builder, deck, nodes, ways, base, ground) if canal else ({}, {})
    doc, raw = read_glb(path)
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    payload = bytearray(raw)
    delta = 0
    before = len(parts)
    for part in list(parts):
        m = doc["materials"][part["material"]]["name"]
        if m not in old and not any(m in s for _, s, *_ in reshape):
            continue
        v, ind = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[ind]
        drop = np.zeros(len(faces), bool)
        edited = False
        if m in old:
            drop = walk.matches(faces, old[m], base, ground)
            if m == "road.separator":
                drop |= walk.clipped_soffits(faces, ends, base, ground)
            # Identify the same ramp after the canal underpass raised its top.
            if canal:
                targets = old[m][:, :, PLAN].reshape(-1, 2)
                close = cKDTree(targets).query(faces[:, :, PLAN].reshape(-1, 2))[0].reshape(-1, 3)
                for j in np.flatnonzero(close.max(axis=1) < 0.025):
                    p = faces[j, :, :3]
                    for point, direction in ends:
                        along = (p[:, PLAN] + base - point) @ direction
                        if along.min() > -0.03 and along.max() > 0.25 and along.max() < 14.03:
                            drop[j] = True
        if m in remove:
            target = remove[m][:, :, PLAN].reshape(-1, 2)
            distance = cKDTree(target).query(faces[:, :, PLAN].reshape(-1, 2))[0]
            drop |= distance.reshape(-1, 3).max(axis=1) < 0.024
        for wid, source, line, run, shift in reshape:
            if m not in source:
                continue
            hit = walk.matches(faces, source[m], base, ground) & ~drop
            if wid == "553686594":
                near = cKDTree(source[m][:, :, PLAN].reshape(-1, 2)).query(
                    faces[:, :, PLAN].reshape(-1, 2)
                )[0]
                hit |= (near.reshape(-1, 3).max(axis=1) < 0.018) & ~drop
            ids = np.flatnonzero(hit)
            if not len(ids):
                continue
            tri = faces[ids].copy()
            coords = tri[:, :, PLAN] + base
            s = sh.line_locate_point(line, sh.points(coords))
            use = s.min(axis=1) < run
            ids, tri, coords, s = ids[use], tri[use], coords[use], s[use]
            if not len(ids):
                continue
            # Lower the fascia, deck and rails together. Fixed shaft feet
            # stay planted. At the top joint the displacement goes to zero.
            fraction = np.maximum(0.0, 1.0 - s / run)
            dy = shift * fraction
            if wid == "553686594":
                # First 16m of this ramp was lifted over the canal together
                # with the main span. Interpolate the actual deck rise.
                distances = np.linspace(0.0, run, 32)
                levels = []
                for d in distances:
                    p = np.array(line.interpolate(d).coords[0])
                    levels.append(max(deck.heights(p), default=ground(p) + 5.45) - ground(p))
                dy = np.maximum(0.0, np.interp(s, distances, levels) - (0.185 + 5.25 * (1 - fraction)))
                normal = unit(np.subtract(line.coords[1], line.coords[0]))[::-1] * [1, -1]
                width = (coords - line.coords[0]) @ normal
                dy -= 0.092 * width * fraction
            h = np.array([ground(p) for p in coords.reshape(-1, 2)]).reshape(-1, 3)
            tri[:, :, 1] -= np.where(tri[:, :, 1] > h + 0.35, dy, 0.0)
            if wid == "612852872":
                # Fit between the widened asphalt edge and the concrete
                # retaining wall. Ease back to full width at the next node.
                axis = unit(np.subtract(line.coords[1], line.coords[0]))
                n = axis[::-1] * [1, -1]
                width = (coords - line.coords[0]) @ n
                blend = np.clip((run - s) / 14.0, 0.0, 1.0)
                tri[:, :, PLAN] += ((0.82 - width * 0.55) * blend)[:, :, None] * n
            a, b, c = tri[:, :, :3].transpose(1, 0, 2)
            norm = np.cross(b - a, c - a)
            norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1e-10)
            tri[:, :, 3:6] = norm[:, None, :]
            faces[ids] = tri
            edited = True
        if not (edited or drop.any()):
            continue
        delta -= int(drop.sum())
        if drop.all():
            parts.remove(part)
        else:
            append_geometry(doc, payload, part, faces[~drop].reshape(-1, 8), origin, scale, add_accessor)
    materials = {m["name"]: i for i, m in enumerate(doc["materials"])}
    for name, tris in add.items():
        part = {"material": materials[name], "mode": 4}
        append_geometry(doc, payload, part, tris.reshape(-1, 8), origin, scale, add_accessor)
        parts.append(part)
        delta += len(tris)
    doc.setdefault("extras", {})[MARKER] = entries
    write_glb(path, doc, compact_views(doc, payload))
    return delta, len(parts) - before


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    groups = [
        ([t], NETWORKS[t] if t in NETWORKS else [row[0] for row in RETURNS[t]])
        for t in TILES
        if t in indexed
    ]
    if "-8_7" in indexed:
        next(ids for ts, ids in groups if ts == ["-8_7"]).extend(CANAL_STAIRS)
    nodes, ways = walk.survey(osm_dir, project, groups)
    builder = walk.source_module("build_candelaria_tiles")
    result = {}
    for (tile,), keys in groups:
        spec = indexed[tile]
        path = output / spec["mesh"]
        if MARKER in read_glb(path)[0].get("extras", {}):
            continue
        base = np.array(list(map(int, tile.split("_")))) * size

        def ground(p):
            return ground_at(packets, size, step, *np.clip(p, base + 0.01, base + size - 0.01))

        args = nodes, ways, base, ground, add_accessor, write_glb
        if tile in NETWORKS:
            delta, draws = network(builder, path, tile, keys, *args)
        else:
            delta, draws = repair(builder, path, RETURNS[tile], *args)
        spec["triangles"] += delta
        spec["peakCellTriangles"] += max(delta, 0)
        spec["draws"] += draws
        result[tile] = (delta, draws)
    return result
