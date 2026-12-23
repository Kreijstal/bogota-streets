"""Remove speculative ramps at surveyed station-bridge junctions."""

from collections import defaultdict

import numpy as np

import footbridge_review as walk

MARKER = "stationBridgeJunctions"
NETWORKS = (
    (("-3_3",), ("553449352",)),
    (("0_2",), ("224503681", "532774636")),
    (("-1_0",), ("188699759", "371313251")),
)
TILES = sorted({t for tiles, _ in NETWORKS for t in tiles})


def align(nodes, group):
    # The road widths in the game expand past the survey axes. Centre
    # the east ramp over the free walking strip, and ease the return at
    # El Dorado outward to preserve clearance above the trunk lanes.
    path = nodes.copy()
    if "371313251" in group:
        for ref in ("1993206831", "983032492"):
            path[ref] = nodes[ref] + (1.65, 0.18)
    if "224503681" in group:
        for ref in ("2333226407", "2333226411"):
            path[ref] = nodes[ref] + (3.0, -4.0)
    return path


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    networks = [(ts, ids) for ts, ids in NETWORKS if all(t in indexed for t in ts)]
    builder = walk.source_module("build_candelaria_tiles")
    profile_type = walk.source_module("network_elevation").WayProfile
    nodes, ways = walk.survey(osm_dir, project, networks)
    layers = {}

    def surface(point):
        x, z = (np.asarray(point) // size).astype(int)
        tile = f"{x}_{z}"
        if tile not in layers:
            layers[tile] = walk.Surface(output / indexed[tile]["mesh"], tile, size)
        return layers[tile]

    def height(point):
        return walk.ground_at(packets, size, step, *point)

    bundles = {}
    for tiles, group in networks:
        if group == ("553449352",):
            # The first step is a connection to cycleway 553449345 at
            # deck level. Only remove the automatic 14 m continuation
            # beyond that junction, retaining the actual stair's geometry.
            tile = tiles[0]
            offset = np.asarray(list(map(int, tile.split("_")))) * size
            refs, meta = ways[group[0]]
            if refs[0] != "5342336264" or meta["highway"] != "steps":
                raise ValueError("Check surveyed cycleway connection")
            a, b = [nodes[r] - offset for r in refs]
            cells = defaultdict(builder.MeshBuilder)
            top = 5.6 + builder.stable_hash("bj_fb_" + group[0]) * 0.03
            builder.add_sloped_bridge_ramp(
                cells, a, a + 14 * (a - b) / np.linalg.norm(a - b), 1.65, top, 0.34, footbridge=True
            )
            old = {name: [mesh] for name, mesh in walk.faces(cells).items()}
            old["road.separator"] = old["station.steel"]
            bundles[tile] = old, {}, {group[0]: dict(ways=group, landings=[])}
            continue
        path = align(nodes, group)
        fit, report = walk.profiles(group, path, ways, height, surface, profile_type)
        for tile in tiles:
            offset = np.asarray(list(map(int, tile.split("_")))) * size
            old, new, info = bundles.setdefault(tile, (defaultdict(list), defaultdict(list), {}))
            info[group[0]] = dict(report, ways=group)
            for name, mesh in walk.original(builder, group, nodes, ways, offset).items():
                old[name].append(mesh)
            for name, mesh in walk.geometry(builder, group, path, ways, fit, offset, height, surface).items():
                new[name].append(mesh)
    total = added = 0
    for tile, (old, new, info) in bundles.items():
        spec = indexed[tile]
        offset = np.asarray(list(map(int, tile.split("_")))) * size
        ends = []
        for network in info.values():
            for wid in network["ways"]:
                refs = ways[wid][0]
                pairs = [(refs[0], refs[1])]
                if wid != "553449352":
                    pairs.append((refs[-1], refs[-2]))
                for a, b in pairs:
                    direction = nodes[a] - nodes[b]
                    ends.append((nodes[a], direction / np.linalg.norm(direction)))
        delta, draws = walk.update(
            output / spec["mesh"],
            offset,
            old,
            new,
            info,
            height,
            add_accessor,
            write_glb,
            ends,
            marker=MARKER,
        )
        spec["triangles"] += delta
        spec["draws"] += draws
        spec["peakCellTriangles"] += max(delta, 0)
        total += delta
        added += draws
    return total, added
