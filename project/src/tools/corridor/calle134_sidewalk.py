"""Calle 134 over Autopista Norte. Fit the south walkway to the packed road
parapet and connect its mapped stairway to the crossing cycleway below.
"""

from collections import defaultdict
import math
import xml.etree.ElementTree as ET

import numpy as np

import footbridge_review as walk
from regulatory_signage import tags

TILE = "4_-15"
ROAD, BRIDGE, STAIR = "181376559", "804330311", "1012849245"
WEST, EAST = "804330312", "804330313"
MARKER = "calle134Sidewalk"


def survey(osm_dir, project):
    root = ET.parse(osm_dir / f"candelaria_{TILE}.osm")
    ways = {
        w.get("id"): ([n.get("ref") for n in w.findall("nd")], tags(w))
        for w in root.findall("way")
        if w.get("id") in (ROAD, BRIDGE, STAIR, WEST, EAST)
    }
    nodes = {r for refs, _ in ways.values() for r in refs}
    points = {
        n.get("id"): np.asarray(project((float(n.get("lon")), float(n.get("lat")))))
        for n in root.findall("node")
        if n.get("id") in nodes
    }
    path = ways[BRIDGE][0]
    if (
        path[0] != ways[EAST][0][0]
        or path[-1] != ways[WEST][0][0]
        or path[1] != ways[STAIR][0][-1]
        or ways[STAIR][1]["highway"] != "steps"
    ):
        raise ValueError("Check revised Calle 134 walkway connections")
    return points, ways


def build(builder, ways, nodes, offset, surface, ground):
    cells = defaultdict(builder.MeshBuilder)
    a, b = [nodes[n] for n in ways[ROAD][0]]
    axis = (b - a) / np.linalg.norm(b - a)
    across = axis[::-1] * [-1, 1]
    yaw = math.atan2(*axis)

    def plan(s, lateral):
        return a + s * axis + lateral * across

    def trace(way):
        return [((nodes[n] - a) @ axis, (nodes[n] - a) @ across) for n in ways[way][0]]

    def landing(q):
        return max(surface.walk.heights(q)) + 0.014

    def local(q, y):
        return q[0] - offset[0], y, q[1] - offset[1]

    # The three-lane deck is wider than the OSM centreline-to-sidewalk
    # spacing. Derive the outer edge directly from its packed triangles.
    edge = max(d for d in np.arange(3.0, 8.0, 0.02) if len(surface.deck.heights(plan(80.0, d))))
    half = 1.0
    lateral = edge + half + 0.05
    west = trace(WEST)[:4][::-1]
    east = trace(EAST)
    stair_base, _, (joint, _) = trace(STAIR)
    left, right = joint - half, joint + half
    west[0] = west[0][0], west[0][1] + 0.32
    east[1] = east[1][0], east[1][1] + 1.0
    east[2] = east[2][0], east[2][1] + 0.6
    east[3] = east[3][0] - 0.32, east[3][1] + 0.49
    route = [*west, *trace(BRIDGE)[1:-1][::-1], *east]
    coords = [(s, max(lateral, d)) for s, d in route]
    stations, sides = zip(*coords)
    start, end = stations[0], stations[-1]

    def at(s):
        return plan(s, np.interp(s, stations, sides))

    def deck(s):
        return max(surface.deck.heights(plan(s, edge - 0.25))) + 0.16

    apex = deck(joint)
    levels = [(start, landing(at(start))), (18.0, deck(18.0))]
    levels.extend((s, deck(s)) for s in np.arange(22.0, left - 1.0, 4.0))
    levels.extend([(left, apex), (right, apex), (end, landing(at(end)))])

    def top(s):
        return np.interp(s, *zip(*levels))

    samples = sorted({*stations, *[s for s, y in levels]})
    sections = [
        x
        for s, t in zip(samples, samples[1:])
        for x in np.linspace(s, t, math.ceil((t - s) / 2.25), endpoint=False)
    ] + [end]
    path = [at(s) for s in sections]
    outer = builder.offset_polyline(path, half)
    inner = builder.offset_polyline(path, -half)
    rows = [(local(i, top(s)), local(o, top(s))) for i, o, s in zip(inner, outer, sections)]

    # Confirm the complete width clears both the turning lane at grade
    # and the edge of the raised roadway, including the curved returns.
    for row in rows:
        for x, y, z in row:
            q = offset + (x, z)
            if len(surface.deck.heights(q)) or any(y - h < 5.0 for h in surface.road.heights(q)):
                raise ValueError("Calle 134 walkway overlaps the packed road")

    def post(p):
        x, y, z = p
        builder.add_box_clipped(cells, "station.steel", x, z, 0.031, 0.031, y, y + 1.01, yaw=yaw)

    # The stair mouth must be open in the outer railing.
    for s, t, (i, o), (j, p) in zip(sections, sections[1:], rows, rows[1:]):
        builder.add_walk_slab(cells, [o, p, j, i])
        builder.add_walk_edge(cells, i, j)
        if s < left or t > right:
            builder.add_walk_edge(cells, o, p)
        post(i)
        post(o)
    for vertex in rows[-1]:
        post(vertex)

    # Rectangular turning platform and a single flight of level treads.
    def step_point(s, d):
        return local(plan(s, lateral + d), apex)

    corners = [step_point(left, 1.0), step_point(left, 3.0), step_point(right, 3.0), step_point(right, 1.0)]
    builder.add_walk_slab(cells, corners)
    for i in (1, 2):
        builder.add_walk_edge(cells, corners[i], corners[i + 1])
        post(corners[i])
    foot = plan(stair_base[0], lateral + 2.0)
    lower = landing(foot)

    def point(x):
        q = plan(x, lateral + 2.0)
        return q[0], np.interp(x, [stair_base[0], left], [lower, apex]), q[1]

    flights = np.linspace(stair_base[0], left, 7)
    for s, t in zip(flights, flights[1:]):
        walk.stepped_span(builder, cells, [point(s), point(t)], half, offset)
        for side in (1.0, 3.0):
            post(local(plan(s, lateral + side), point(s)[1]))

    # Cast-in cantilever ribs bear on the existing girder. The descending
    # returns have their own small bearings entirely outside the roadway.
    for s in np.arange(20.0, left, 5.0):
        x, z = plan(s, lateral - 0.25) - offset
        y = top(s)
        builder.add_box_clipped(cells, "road.separator", x, z, 1.21, 0.19, y - 0.76, y - 0.34, yaw=yaw)
    for s in (-19.0, -6.0, 8.0, 135.0, 148.0, 158.0):
        q = at(s)
        if surface.road.nearest(q, 1.0)[0] < 0.8:
            continue
        x, z = q - offset
        y = top(s)
        builder.add_cylinder_clipped(
            cells, "road.separator", x, z, 0.26, ground(q) - 0.24, y - 0.53, segments=10
        )
        builder.add_box_clipped(cells, "road.curb", x, z, 0.86, 0.32, y - 0.59, y - 0.36, yaw=yaw)
    meta = {"ways": list(ways), "landings": [q.tolist() for q in (at(start), at(end), foot)]}
    # The generated streetlight formerly occupied the middle of the
    # curved landing. Move its base to the outer edge of the same sidewalk.
    fixture = plan(east[1][0] + 2.35, 9.67)
    return walk.faces(cells), meta, local(fixture, max(surface.walk.heights(fixture)))


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if TILE not in indexed:
        return 0, 0
    spec = indexed[TILE]
    path = output / spec["mesh"]
    if MARKER in walk.read_glb(path)[0].get("extras", {}):
        return 0, 0
    offset = np.array([int(n) * size for n in TILE.split("_")])
    builder = walk.source_module("build_candelaria_tiles")
    nodes, ways = survey(osm_dir, project)
    surface = walk.Surface(path, TILE, size)

    def ground(q):
        return walk.ground_at(packets, size, step, *q)

    old = walk.original(builder, (BRIDGE, STAIR), nodes, ways, offset)
    new, meta, fixture = build(builder, ways, nodes, offset, surface, ground)
    ends = []
    for wid in (BRIDGE, STAIR):
        refs = ways[wid][0]
        for a, b in ((refs[0], refs[1]), (refs[-1], refs[-2])):
            direction = nodes[a] - nodes[b]
            ends.append((nodes[a], direction / np.linalg.norm(direction)))
    delta, draws = walk.update(
        path,
        offset,
        {k: [v] for k, v in old.items()},
        {k: [v] for k, v in new.items()},
        {BRIDGE: meta},
        ground,
        add_accessor,
        write_glb,
        ends,
        marker=MARKER,
    )
    for item in packets[TILE]["placements"]:
        if item["id"] == "pole-4_-15-42" and item["asset"] == "utility.pole":
            item["localPosition"] = [round(float(n), 3) for n in fixture]
    spec["triangles"] += delta
    spec["draws"] += draws
    spec["peakCellTriangles"] += max(delta, 0)
    return delta, draws
