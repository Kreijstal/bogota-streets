"""Fit the two Carrera 13 sidewalk bridges to their measured verge strips.

At both ends of these OSM ways the old 14 m straight-on ramps overshot
crosswalks and put the railings in traffic. Use the actual upper walkway
axes and continue along existing sidewalk surfaces to recover the grade.
"""

import numpy as np
from shapely import LineString
from shapely.ops import substring

import footbridge_review as walk
import carrera13_fork as fork
from nqs_tunnels import surveyed_paths
from regulatory_signage import unit
from route_grade import ground_at

TILE = "1_4"
EAST = "1081853124"
WEST = "814406192"
MARKER = "carrera13Walkways"


def pt(line, s):
    return np.asarray(line.interpolate(s).coords[0])


def paths(ways):
    # North access from the two surveyed continuations. South of the
    # crossing, follow the centre of the game's 3 m east sidewalk, parallel
    # to the one-way Calle 26 slip, and the mapped west sidewalk after the
    # crossing of Calle 26's inbound link.
    slip = ways["24517018"]
    east = list(substring(ways["814406952"], 33.0, 0.0).coords) + list(ways[EAST].coords)[1:]
    for s in np.linspace(14.0, 44.0, 16):
        direction = unit(pt(slip, s + 2) - pt(slip, s - 2))
        east.append(pt(slip, s) + 5.12 * direction[::-1] * [1, -1])
    west = list(substring(ways["814406196"], 2.4, ways["814406196"].length).coords)
    west += list(ways[WEST].coords)[-2::-1]
    west += list(ways["814406191"].coords)[-2::-1]
    west += list(substring(ways["814406190"], 114.0, 135.2).coords)
    return {EAST: LineString(east), WEST: LineString(west)}


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if TILE not in indexed:
        return {}
    spec = indexed[TILE]
    path = output / spec["mesh"]
    if MARKER in walk.read_glb(path)[0].get("extras", {}):
        return {}
    links = fork.SURVEY | {EAST, WEST, "814406952", "814406196", "814406191", "814406190", "24517018"}
    ways = surveyed_paths(osm_dir / f"candelaria_{TILE}.osm", links, project)
    if ways.keys() != links:
        raise ValueError("Check Carrera 13 connecting paths")
    group = [WEST, EAST]
    nodes, roads = walk.survey(osm_dir, project, [([TILE], group)])
    builder = walk.source_module("build_candelaria_tiles")
    profile = walk.source_module("network_elevation").WayProfile
    layer = walk.Surface(path, TILE, size)
    offset = np.array([1.0, 4.0]) * size

    def ground(p):
        return ground_at(packets, size, step, *p)

    source = walk.original(builder, group, nodes, roads, offset)
    fit = {}
    ends = []
    landings = []
    for wid, ribbon in paths(ways).items():
        refs = roads[wid][0]
        for a, b in ((refs[0], refs[1]), (refs[-1], refs[-2])):
            ends.append((nodes[a], unit(nodes[a] - nodes[b])))
        p = np.asarray(ribbon.segmentize(1.3).coords)
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        level = np.array([ground(q) for q in p])
        y = level + 5.52
        for i in [0, -1]:
            pavement = layer.walk.heights(p[i])
            if not len(pavement):
                raise ValueError(f"No paved approach at {p[i]}")
            y[i] = max(pavement) + 0.015
            landings.append(p[i].round(3).tolist())
        # The west returns end before the street and service drive.
        # The east ramps have more run along the verge.
        for indices, limit in (
            (range(1, len(y)), 0.15 if wid == WEST else 0.10),
            (range(len(y) - 2, -1, -1), 0.145 if wid == WEST else 0.115),
        ):
            step_dir = indices.step
            for i in indices:
                j = i - step_dir
                y[i] = min(y[i], y[j] + limit * abs(d[i] - d[j]))
        xyz = np.column_stack([p[:, 0], y, p[:, 1]])
        if wid == WEST:
            xyz = xyz[::-1]
            d = d[-1] - d[::-1]
        fit[wid] = profile(tuple(d), tuple(map(tuple, xyz)), ("footbridge",))
    new = walk.geometry(builder, group, nodes, roads, fit, offset, ground, lambda p: layer)
    delta, draws = walk.update(
        path,
        offset,
        {k: [v] for k, v in source.items()},
        {k: [v] for k, v in new.items()},
        {EAST: dict(ways=group, landings=landings)},
        ground,
        add_accessor,
        write_glb,
        ends,
        marker=MARKER,
    )
    spec["triangles"] += delta
    spec["peakCellTriangles"] += max(delta, 0)
    spec["draws"] += draws
    fork.build(path, packets[TILE], spec, ways, offset, ground, layer.road, add_accessor, write_glb)
    return {TILE: (delta, draws)}
