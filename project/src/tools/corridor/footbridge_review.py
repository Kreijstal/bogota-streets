"""Fit affected pedestrian networks between their mapped sidewalk junctions.

The original extrusions extended descending decks beyond OSM bridge nodes.
Recreate their source vertices for attribution. Refit connected ways together
so an internal junction never receives a separate ramp out into traffic.
"""

from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path
import importlib.util
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from footbridge_landings import ROAD, WALK
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import tags
from roadside_fixtures import read_glb, read_surfaces, SurfaceIndex
from route_grade import ground_at

MARKER = "mappedPedestrianApproaches"
# Connected components reviewed against the packed road and water meshes.
NETWORKS = (
    (("-1_1", "-1_2"), ("188700588",)),
    (("-6_6",), ("692637467",)),
    (("-18_6", "-19_6", "-19_7"), ("1017598706", "252420776", "430125581", "430126149")),
    (("-1_-1", "0_-1"), ("1409555124",)),
    (("-4_5",), ("36767544", "497790929", "74533478")),
    (("0_-6", "1_-6"), ("1018324233", "188692613", "188694132")),
    (("-23_8",), ("1409634685", "1530390123", "1530390124", "553975518")),
    (("-18_6",), ("1012176855", "252419481", "378421683", "430126146", "430126147", "430126148")),
    (("0_-5",), ("1018324234", "1018324235", "188694312")),
    (("0_0",), ("1018298379",)),
    (("0_-2",), ("42829532", "553406166", "553412176")),
    (("4_-11",), ("1012545841", "472034672", "472034673", "472034674", "472034675")),
    (("3_-7", "3_-8"), ("1015931938", "1015931939", "1016247996", "553919108", "553919113")),
    (("-16_6", "-16_7"), ("1012186724", "1016636995", "553901257", "553901258")),
    (("4_-14",), ("472034297", "472034298", "940629392")),
    (("-6_6",), ("1017903797", "1029376415", "47009071", "74533475")),
    (("-2_3",), ("1589933198", "188700750", "553430803", "553430805")),
    (("-7_7",), ("692619349",)),
    (("0_-5",), ("188694651",)),
    (("-12_7",), ("1016658312", "1016658313", "80396708")),
    (("-11_7",), ("1016652815", "66473049")),
    (("-3_4",), ("1016641266", "553449359", "74533479", "74533486")),
    (("4_-15",), ("1026535181", "472034177", "73060319")),
    (("2_-7",), ("1018328707", "65150483")),
    (("4_-12",), ("1012545852", "472034490", "472034491", "472034492", "472034493")),
    (("-9_7",), ("1017868447", "553686603", "553686606", "553686613", "704427238", "803848532")),
    (("0_-4",), ("1009697236", "1009697237", "58377352")),
    (("-4_5",), ("497792151",)),
    (("0_-4",), ("1009697235", "1019077265", "1019077266", "314789218", "58378094")),
    (("-2_3",), ("1589933200", "1589933202", "612843483", "612843485", "612843488")),
    (("3_-8",), ("1015965005", "1015965006", "1016256024", "1019084741", "472036702")),
    (("3_-9",), ("804350102",)),
    (("-6_6",), ("692637463",)),
    (("-1_2",), ("1054887359", "188700587", "553430765")),
    (("5_-17",), ("472033191",)),
    (("-2_3",), ("1589875712", "1589933204", "1589933206", "612843476", "612843481")),
    (("0_-5",), ("837258668",)),
)
TILES = sorted({t for tiles, _ in NETWORKS for t in tiles})
PLAN = [0, 2]


def source_module(name):
    folder = Path(__file__).resolve().parents[2] / "prep/corridor"
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def survey(osm_dir, project, networks):
    ids = {w for _, group in networks for w in group}
    ways, nodes = {}, {}
    for tile in sorted({t for tiles, _ in networks for t in tiles}):
        root = ET.parse(osm_dir / f"candelaria_{tile}.osm")
        for way in root.findall("way"):
            key = way.get("id")
            if key in ids:
                meta = tags(way)
                if meta.get("bridge") not in ("yes", "viaduct", "boardwalk"):
                    raise ValueError(f"Check revised footbridge {key}")
                ways[key] = [nd.get("ref") for nd in way.findall("nd")], meta
        for n in root.findall("node"):
            nodes[n.get("id")] = (float(n.get("lon")), float(n.get("lat")))
    return {n: np.asarray(project(nodes[n])) for w in ids for n in ways[w][0]}, ways


class Surface:
    def __init__(self, path, tile, size):
        self.road, self.walk, self.water, self.deck, self.bank = (SurfaceIndex() for _ in range(5))
        x, z = (int(n) * size for n in tile.split("_"))
        read_surfaces(
            path,
            np.array([x, 0.0, z]),
            {
                **dict.fromkeys(ROAD | {"road.busway.pavers"}, self.road),
                **dict.fromkeys(WALK, self.walk),
                "water.channel": self.water,
                "bridge.deck": self.deck,
                "ground.pavement": self.bank,
                "ground.grass": self.bank,
            },
        )
        for idx in (self.road, self.walk, self.water, self.deck, self.bank):
            idx.finalize()


def profiles(group, nodes, ways, height, surface, profile_type):
    """Propagate height limits along paths, sharing actual OSM nodes at forks."""
    edges, paths, samples = defaultdict(list), {}, {}
    for wid in group:
        refs, meta = ways[wid]
        seq = [refs[0]]
        for k, (a, b) in enumerate(zip(refs, refs[1:])):
            p, q = nodes[a], nodes[b]
            length = np.linalg.norm(q - p)
            n = math.ceil(length / 1.6)
            for i in range(1, n + 1):
                key = f"{wid}-{k}-{i}" if i < n else b
                samples[seq[-1]] = p + (q - p) * ((i - 1) / n)
                for u, v in ((seq[-1], key), (key, seq[-1])):
                    edges[u].append((v, length / n, meta["highway"] == "steps"))
                seq.append(key)
        paths[wid] = seq
        samples[refs[-1]] = nodes[refs[-1]]

    targets, limits, landings = {}, {}, {}
    for key, p in samples.items():
        ground = height(p)
        layer = surface(p)
        targets[key] = ground + (7.5 if "704427238" in group else 5.48)
        # This cycleway continues over a road into an unbuilt tile.
        if len(edges[key]) == 1 and key != "9853923908":
            inside = p + 0.08 * (samples[edges[key][0][0]] - p)
            path = [*layer.walk.heights(p), *layer.walk.heights(inside)]
            targets[key] = max(path, default=max(layer.bank.heights(p), default=ground)) + 0.014
            landings[key] = p
        gap, near = layer.road.nearest(p, 1.15)
        if gap < 1.05:
            limits[key] = ground + 4.98
        for deck_y in layer.deck.heights(p):
            if deck_y < ground + 6.0:
                limits[key] = max(limits.get(key, -math.inf), deck_y + 4.98)

    if not limits:
        # Bank-to-bank footbridges need clearance over the canal walls only.
        for key, p in samples.items():
            if key not in landings:
                targets[key] = height(p) + 0.53
    for grade in (0.08, 0.095, 0.105, 0.115, 0.125, 0.14, 0.155, 0.16):
        levels = dict(targets)
        queue = []
        for key, y in levels.items():
            heappush(queue, (y, key))
        while queue:
            y, u = heappop(queue)
            if y > levels[u]:
                continue
            for v, length, steps in edges[u]:
                bound = y + length * (0.50 if steps else grade)
                if bound < levels[v]:
                    levels[v] = bound
                    heappush(queue, (bound, v))
        if all(levels[k] >= limit - 0.01 for k, limit in limits.items()):
            break
    else:
        raise ValueError(f"Insufficient approach run for {group}")
    result = {}
    for wid, seq in paths.items():
        pts = [(samples[k][0], levels[k], samples[k][1]) for k in seq]
        s = np.r_[0.0, np.linalg.norm(np.diff(np.asarray(pts)[:, PLAN], axis=0), axis=1).cumsum()]
        result[wid] = profile_type(tuple(s), tuple(pts), ("footbridge",))
    return result, dict(grade=grade, landings=[p.round(3).tolist() for p in landings.values()])


def faces(cells):
    by_name = defaultdict(list)
    for cell in cells.values():
        for name, (pos, normal, uv, indices) in cell.buckets.items():
            vertices = np.column_stack(
                (np.reshape(pos, (-1, 3)), np.reshape(normal, (-1, 3)), np.reshape(uv, (-1, 2)))
            )
            by_name[name].append(vertices[np.reshape(indices, (-1, 3))])
    return {name: np.concatenate(rows) for name, rows in by_name.items()}


def original(builder, ids, nodes, ways, offset):
    cells = defaultdict(builder.MeshBuilder)
    for wid in ids:
        line = [nodes[n] - offset for n in ways[wid][0]]
        # Way 472033191 starts at a junction with 472033190 on an
        # elevated turn. Only its extra descending stub enters this tile.
        if wid != "472033191":
            builder.add_bridge_structure(cells, line, True, 1.65, 5.6, f"fb_{wid}", True, True)
        top = 5.6 + builder.stable_hash("bj_fb_" + wid) * 0.03
        for a, b in ((line[0], line[1]), (line[-1], line[-2])):
            axis = (a - b) / np.linalg.norm(a - b)
            if wid == "612843476":
                # Four equal panels on the shortened, seven-metre east ramp.
                mid = (top + 0.34) / 2
                builder.add_sloped_bridge_ramp(cells, a, a + axis * 3.5, 1.65, top, mid, footbridge=True)
                builder.add_sloped_bridge_ramp(
                    cells, a + axis * 3.5, a + axis * 7.0, 1.65, mid, 0.34, footbridge=True
                )
            for distance in (14.0,) if wid == "472033191" else (10.08, 7.0):
                builder.add_sloped_bridge_ramp(
                    cells, a, a + axis * distance, 1.65, top, 0.34, footbridge=True
                )
    old = faces(cells)
    # Earlier packs used concrete rather than steel on the ramp soffits.
    if "station.steel" in old:
        old["road.separator"] = np.concatenate(
            [old.get("road.separator", old["station.steel"][:0]), old["station.steel"]]
        )
    return old


def matches(faces, targets, offset, height):
    # Compare every corner in plan and elevation. The original source was
    # centimetre-quantized and the game ground grid is sampled at 16 m.
    points = faces[:, :, :3]
    target = targets[:, :, :3].reshape(-1, 3)
    tree = cKDTree(target[:, PLAN])
    close = tree.query(points[:, :, PLAN].reshape(-1, 2))[0].reshape(-1, 3)
    match = close.max(axis=1) < 0.092
    ids = np.flatnonzero(match)
    if len(ids):
        unique, inv = np.unique(points[ids].reshape(-1, 3), axis=0, return_inverse=True)
        relative = unique.copy()
        relative[:, 1] -= [height(p[PLAN] + offset) - 0.17 for p in unique]
        scale = np.array([1.0, 0.18, 1.0])
        dist = cKDTree(target * scale).query(relative * scale)[0]
        match[ids] = dist[inv].reshape(-1, 3).max(axis=1) < 0.105
    return match


def stepped_span(builder, cells, piece, width, offset):
    """Flat treads on OSM steps, continuous diagonal handrails at their sides."""
    for p, q in zip(piece, piece[1:]):
        if p[1] > q[1]:
            p, q = q, p
        p, q = np.array(p), np.array(q)
        p[PLAN] -= offset
        q[PLAN] -= offset
        d = q - p
        edge = np.array([-d[2], 0.0, d[0]]) * (width / np.linalg.norm(d[PLAN]))
        count = max(1, math.ceil(abs(d[1]) / 0.17))
        for a, b in zip(np.linspace(p, q, count + 1), np.linspace(p, q, count + 1)[1:]):
            middle = b.copy()
            middle[1] = a[1]
            builder.add_walk_slab(cells, [a + edge, middle + edge, middle - edge, a - edge])
            if abs(d[1]) > 0.01:
                builder.add_clipped_bridge_face(
                    cells, "station.steel", [middle + edge, b + edge, b - edge, middle - edge], two_sided=True
                )
        for side in (-edge, edge):
            builder.add_walk_edge(cells, p + side, q + side)


def geometry(builder, ids, nodes, ways, profiles, offset, height, surface):
    cells = defaultdict(builder.MeshBuilder)
    widths = {w: min(1.05, builder.walk_bridge_half_width(nodes, *ways[w])) for w in ids}
    cuts, platforms, mouths = builder.walk_landing_plan(nodes, ways, profiles, widths)
    for center, corners in platforms:
        builder.add_walk_landing(cells, center, corners, *offset)
    for wid, profile in profiles.items():
        for piece in builder.bridge_profile_pieces(profile, cuts[wid]):
            if ways[wid][1]["highway"] == "steps":
                stepped_span(builder, cells, piece, widths[wid], offset)
            else:
                builder.add_profiled_walk_span(
                    cells, piece, widths[wid], mouths[wid], *offset, lambda x, z: True
                )
        # Distribute bearings along the mapped walk, shifting away from
        # carriageways, river channels, and lower runs of the same access.
        for station in np.arange(6.0, profile.stations[-1] - 3.0, 13.0):
            for shift in (0.0, -1.5, 1.5, -3.0, 3.0, -4.5, 4.5):
                s = station + shift
                if s < 0.9 or s > profile.stations[-1] - 0.9:
                    continue
                x, y, z = profile.point_at(s)
                p = np.array([x, z])
                layer = surface(p)
                floor = height(p)
                if y < floor + 0.95 or layer.road.nearest(p, 1.0)[0] < 0.85:
                    continue
                if layer.water.nearest(p, 1.0)[0] < 0.9 or layer.deck.nearest(p, 1.0)[0] < 0.9:
                    continue
                if any(
                    np.linalg.norm(np.asarray(q)[PLAN] - p) < 1.7 and q[1] < y - 0.8
                    for other in profiles.values()
                    for q in other.points
                ):
                    continue
                ux, _, uz = profile.point_at(s + 0.5)
                a, b = p - offset
                builder.add_cylinder_clipped(
                    cells, "road.separator", a, b, 0.26, floor - 0.28, y - 0.53, segments=10
                )
                builder.add_box_clipped(
                    cells,
                    "road.curb",
                    a,
                    b,
                    widths[wid] * 0.84,
                    0.33,
                    y - 0.59,
                    y - 0.36,
                    yaw=math.atan2(ux - x, uz - z),
                )
                break
    return faces(cells)


def clipped_soffits(current, ends, offset, height):
    # The road-clearance pass can split sloped concrete undersides into
    # fragments. Accept only faces lying on a former ramp plane.
    points = current[:, :, :3]
    discard = np.zeros(len(points), dtype=bool)
    for endpoint, direction in ends:
        rel = points[:, :, PLAN] - (endpoint - offset)
        x = rel @ direction
        cross = rel @ (direction[::-1] * [1.0, -1.0])
        ids = np.flatnonzero(
            (x.min(axis=1) > -0.06) & (x.max(axis=1) < 14.06) & (abs(cross).max(axis=1) < 1.71)
        )
        for i in ids:
            y = points[i, :, 1] - [height(p[PLAN] + offset) for p in points[i]]
            if any(max(abs(y - (5.265 - 5.275 * x[i] / length))) < 0.16 for length in (14.0, 10.08, 7.0)):
                discard[i] = True
    return discard


def update(path, offset, old, new, info, height, add_accessor, write_glb, ends, *, marker=MARKER):
    doc, raw = read_glb(path)
    if marker in doc.get("extras", {}):
        return 0, 0
    data = bytearray(raw)
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    materials = {m["name"]: i for i, m in enumerate(doc["materials"])}
    draws = len(parts)
    delta = 0
    for part in list(parts):
        name = doc["materials"][part["material"]]["name"]
        if name not in old:
            continue
        v, ids = mesh_arrays(doc, raw, part, scale, origin)
        current = v[ids]
        mask = matches(current, np.concatenate(old[name]), offset, height)
        if name == "road.separator":
            mask |= clipped_soffits(current, ends, offset, height)
            # This support was split by a cell boundary during clearance
            # clipping. Its crown no longer meets the rebuilt footway.
            if "497792151" in info:
                distance = np.linalg.norm(current[:, :, PLAN] + offset - [-2078.70, 3319.76], axis=2)
                mask |= distance.max(axis=1) < 0.44
            # Detached octagonal support at the western ramp of way 704427238.
            if any("704427238" in group["ways"] for group in info.values()):
                distance = np.linalg.norm(current[:, :, PLAN] + offset - [-5438.94, 4771.80], axis=2)
                mask |= distance.max(axis=1) < 0.43
        if not mask.any():
            continue
        delta -= int(mask.sum())
        if mask.all():
            parts.remove(part)
        else:
            append_geometry(doc, data, part, current[~mask].reshape(-1, 8), origin, scale, add_accessor)
    for name, additions in new.items():
        vertices = np.concatenate(additions)
        if not len(vertices):
            continue
        part = {"material": materials[name], "mode": 4, "extras": {marker: True}}
        append_geometry(doc, data, part, vertices.reshape(-1, 8), origin, scale, add_accessor)
        parts.append(part)
        delta += len(vertices)
    doc.setdefault("extras", {})[marker] = info
    write_glb(path, doc, compact_views(doc, data))
    return delta, len(parts) - draws


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    networks = [(ts, ids) for ts, ids in NETWORKS if all(t in indexed for t in ts)]
    builder = source_module("build_candelaria_tiles")
    profile_type = source_module("network_elevation").WayProfile
    nodes, ways = survey(osm_dir, project, networks)
    layers = {}

    def surface(point):
        x, z = (np.asarray(point) // size).astype(int)
        tile = f"{x}_{z}"
        if tile not in layers:
            layers[tile] = Surface(output / indexed[tile]["mesh"], tile, size)
        return layers[tile]

    def height(point):
        return ground_at(packets, size, step, *point)

    bundles = {}
    for tiles, group in networks:
        # These two traces follow a curb edge. Center each return over the
        # packed walkway before fitting the grade. Preserve the source
        # coordinates separately for exact retirement of the original mesh.
        path = nodes.copy()
        if "704427238" in group:
            for ref in ways["704427238"][0]:
                path[ref] = nodes[ref] + (0.0, 1.4)
        if "1009697236" in group:
            for ref in ways["1009697236"][0][1:]:
                path[ref] = nodes[ref] + (1.25, 0.0)
        if "1589933200" in group:
            for ref in ("5800345766", "14453947551", "5800345769"):
                path[ref] = nodes[ref] + (0.4, -0.48)
        if "1589875712" in group:
            # Stop short of the widened carriageway at the sidewalk edge.
            path["9373804727"] = nodes["9373804727"] + (-6.3, -5.7)
        if "837258668" in group:
            for ref in ways["837258668"][0][:4]:
                path[ref] = nodes[ref] + (1.2, -1.7)
        if "804350102" in group:
            # End at the eastern tile seam, preserving the surveyed bearing.
            a, b, c = ways["804350102"][0][:3]
            direction = nodes[b] - nodes[c]
            for ref, x in ((a, 4 * size - 0.01), (b, 4 * size - 1.6)):
                # Move clear of the parallel vehicle deck widened in the pack.
                path[ref] = nodes[c] + direction * ((x - nodes[c][0]) / direction[0]) + (0.0, 1.9)
        # 692637463 lies entirely outside the playable boundary. The only
        # geometry within the boundary was the spurious approach extension.
        if group[0] in ("692637463", "472033191"):
            fit, report = {}, dict(landings=[])
        else:
            fit, report = profiles(group, path, ways, height, surface, profile_type)
        for tile in tiles:
            offset = np.asarray(list(map(int, tile.split("_")))) * size
            old, new, info = bundles.setdefault(tile, (defaultdict(list), defaultdict(list), {}))
            info[group[0]] = dict(report, ways=group)
            for name, mesh in original(builder, group, nodes, ways, offset).items():
                old[name].append(mesh)
            if not fit:
                continue
            for name, mesh in geometry(builder, group, path, ways, fit, offset, height, surface).items():
                new[name].append(mesh)
    total = added = 0
    for tile, (old, new, info) in bundles.items():
        spec = indexed[tile]
        offset = np.asarray(list(map(int, tile.split("_")))) * size
        ends = []
        for network in info.values():
            for wid in network["ways"]:
                refs = ways[wid][0]
                for a, b in ((refs[0], refs[1]), (refs[-1], refs[-2])):
                    direction = nodes[a] - nodes[b]
                    ends.append((nodes[a], direction / np.linalg.norm(direction)))

        def tile_height(point):
            # Quantized edge coordinates can land on the unloaded side of a seam.
            level = height(point)
            return (
                level if level is not None else height(np.clip(point, offset + 0.001, offset + size - 0.001))
            )

        delta, draws = update(
            output / spec["mesh"], offset, old, new, info, tile_height, add_accessor, write_glb, ends
        )
        spec["triangles"] += delta
        spec["draws"] += draws
        spec["peakCellTriangles"] += max(delta, 0)
        total += delta
        added += draws
    return total, added
