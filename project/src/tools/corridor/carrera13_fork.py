"""Fit the diverging south end of the Carrera 13 bridge over Calle 26.

The OSM bridge ends at a fork. Continuing its tangent for 28 m used to
leave the three-lane ramp squarely on the sidewalk between its exits.
"""

from copy import deepcopy
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from shapely import LineString
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import Paint, WHITE, PLAN, unit
from roadside_fixtures import read_glb
from road_bridge_review import ASPHALT
from nqs_calle26 import xyz, smooth, pt, SLAB, CURB

UPPER = "834758697"
MERGE = "155510427"
THROUGH = ("908690523", "908690522", "1157220599")
EXIT = "24517018"
SURVEY = {UPPER, MERGE, *THROUGH, EXIT}
MARKER = "carrera13Fork"


def across(v):
    return unit(v)[::-1] * [1, -1]


def build(path, packet, spec, ways, base, ground, road, add_accessor, write_glb):
    doc, raw = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    palette = {m["name"]: i for i, m in enumerate(doc["materials"])}
    payload = bytearray(raw)
    a, q = np.asarray(ways[UPPER].coords)
    tangent = unit(q - a)
    side = across(tangent)
    delta = 0
    joint = []
    for part in list(parts):
        name = doc["materials"][part["material"]]["name"]
        if name not in ("bridge.deck", CURB, SLAB, WHITE, "road.marking"):
            continue
        v, ind = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[ind]
        rel = faces[:, :, PLAN] + base - q
        s, u = rel @ tangent, rel @ side
        mask = (s.min(axis=1) > -0.06) & (s.max(axis=1) < 28.06) & (abs(u).max(axis=1) < 5.62)
        # No centre dashes on the single ground lane at the pinch point.
        if name in (WHITE, "road.marking"):
            center = faces[:, :, :3].mean(axis=1) + xyz(base, 0.0)
            mask = (
                (center[:, 0] > 854.0)
                & (center[:, 0] < 867.0)
                & (center[:, 2] > 2653.0)
                & (center[:, 2] < 2676.0)
            )
            for i in np.flatnonzero(mask):
                p = center[i, PLAN]
                mask[i] = abs(center[i, 1] - ground(p)) < 0.2
        for i in np.flatnonzero(mask):
            if name in (WHITE, "road.marking"):
                continue
            if name == "bridge.deck":
                joint.extend(faces[i, abs(s[i]) < 0.03, :3] + xyz(base, 0.0))
                continue
            h = np.array([y - ground([x, z]) for x, y, z in faces[i, :, :3] + xyz(base, 0)])
            edge = np.max(abs(abs(u[i]) - 5.55)) < 0.38 and h.max() > 0.25
            soffit = name == SLAB and np.max(abs(h - 5.84 * (1 - s[i] / 28) + 0.34)) < 0.12
            mask[i] = edge or soffit
        if not mask.any():
            continue
        delta -= int(mask.sum())
        if mask.all():
            parts.remove(part)
        else:
            append_geometry(doc, payload, part, faces[~mask].reshape(-1, 8), origin, scale, add_accessor)
    if len(joint) != 3:
        raise ValueError("Check Carrera 13 fork abutment")
    west, east = np.unique(joint, axis=0)
    split = west + (east - west) * 2 / 3
    paint = Paint()
    lanes = {l["id"].split("-way-")[1].split("-")[0]: l for l in packet["lanes"] if "-way-" in l["id"]}

    def level(p):
        return min(road.heights(p), key=lambda h: abs(h - ground(p)), default=ground(p)) + 0.015

    def track(lane, points):
        line = (np.array(points) - xyz(base, 0.0)).round(4).tolist()
        lane["localCenterline"] = line
        lane.pop("trafficCenterline", None)

    # Each branch starts on exactly the same inclined edge as the last
    # bridge triangle. Return the west lane to the incoming link at grade.
    main = LineString([p for k in THROUGH for p in ways[k].coords])

    def branch(axis, start, end, run, through):
        high = (start + end) / 2
        n = across(pt(axis, run + 0.5) - pt(axis, run - 0.5))
        toe = pt(axis, run) + n * (1.70 if through else 0)
        final = n[::-1] * [-1, 1]
        curve = CubicHermiteSpline([0.0, run], [high[PLAN], toe], [tangent, final])
        slope = curve.derivative()
        half = 3.55 if through else 2.03

        def at(s, r, lift=0.0):
            f = s / run
            width = across(slope(s)) * half
            p = curve(s) + r * ((end - start)[PLAN] * 0.5 * (1 - f) + width * f)
            # Leave one full ground lane beside the wall at the merge.
            p[0] += (1.92 if through else 1.29) * smooth(s, 0, 13) * (1 - smooth(s, 14, run - 4))
            y = (high[1] + r * (end[1] - start[1]) * 0.5) * (1 - f) + level(toe + n * half * r) * f
            return xyz(p, y + lift)

        slices = np.r_[np.arange(0.0, run, 1.0), run]
        for x, y in zip(slices, slices[1:]):
            paint.quad(ASPHALT, at(x, -1), at(y, -1), at(y, 1), at(x, 1))
            for sign in (-1, 1):
                p1, p2 = (at(x, sign), at(y, sign))[::sign]
                b1, b2 = [xyz(p[PLAN], ground(p[PLAN]) - 0.19) for p in (p1, p2)]
                paint.quad(SLAB, p1, b1, b2, p2)
                paint.quad(SLAB, p2, b2, b1, p1)
                # The two inner edges share the same point at the division.
                start_height = 4 if (sign > 0) == through else 0

                def lip(s, inset, height):
                    fade = min(1.0, (run - s) / 3.0, max(0.0, (s - start_height + 2) / 2.0))
                    return at(s, sign * (1 - inset / half), height * fade)

                profile = [(0, 0), (0, 0.88), (0.16, 0.88), (0.17, 0.37), (0.32, 0.13), (0.32, 0)]
                for (u, h), (v, k) in zip(profile, profile[1:]):
                    paint.quad(CURB, *[lip(x, u, h), lip(y, u, h), lip(y, v, k), lip(x, v, k)][::-sign])
            for r in [-1 + 0.44 / half, 1 - 0.44 / half] + ([0] if through and x % 9 < 3 else []):
                w = 0.075 / half
                paint.quad(
                    WHITE,
                    at(x, r - w, 0.023),
                    at(y, r - w, 0.023),
                    at(y, r + w, 0.023),
                    at(x, r + w, 0.023),
                )
        return at

    cut = ways[THROUGH[0]].length
    link = cut + ways[THROUGH[1]].length
    run = link + 6
    exit_run = 45
    straight = branch(main, west, split, run, True)
    spur = branch(ways[EXIT], split, east, exit_run, False)

    def surface_point(p):
        return xyz(p, level(p) + 0.025)

    def lane_end(axis, s):
        return [surface_point(pt(axis, v)) for v in np.arange(s + 1, axis.length - 1, 2)]

    def center(s):
        return straight(s, 0.5 - 0.98 * smooth(s, run - 22, run), 0.03)

    # Enter the dedicated exit lane over the last 28 m of bridge.
    bridge = lanes[UPPER]
    outer = deepcopy(bridge)
    outer["id"] += "-parallel1"
    packet["lanes"].append(outer)
    approach = np.array(bridge["localCenterline"][0]) + xyz(base, 0.0)
    for lane, ramp, wid in [(bridge, center, THROUGH[0]), (outer, lambda s: spur(s, 0, 0.03), EXIT)]:
        points = []
        for s in np.linspace(0, ways[UPPER].length, 36):
            p = pt(ways[UPPER], s)
            goal = ramp(0)
            f = smooth(s, 12.0, ways[UPPER].length)
            shift = (goal[PLAN] - q) * f
            points.append(xyz(p + shift, ground(p + shift) + 5.875))
        points[0] = approach
        points[-1] = goal
        track(lane, points)
        lane["nextInTile"] = [lanes[wid]["id"]]
    for lane in packet["lanes"]:
        if bridge["id"] in lane["nextInTile"]:
            lane["nextInTile"].append(outer["id"])
    exit_end = np.array(lanes[EXIT]["localCenterline"][-1]) + xyz(base, 0.0)
    track(
        lanes[EXIT],
        [spur(s, 0, 0.03) for s in range(exit_run + 1)] + lane_end(ways[EXIT], exit_run) + [exit_end],
    )
    join = run + 20.0
    after = deepcopy(lanes[THROUGH[-1]])
    after["id"] += "-continuation"
    packet["lanes"].append(after)
    last = np.array(after["localCenterline"][-1]) + xyz(base, 0.0)
    at_grade = [surface_point(pt(main, s)) for s in np.arange(run + 1.0, join + 0.1, 1.0)]
    track(after, [at_grade[-1]] + lane_end(main, join) + [last])
    lanes[THROUGH[-1]]["nextInTile"] = [after["id"]]
    for k, x, y in zip(THROUGH, [0, cut, link], [cut, link, run]):
        track(
            lanes[k],
            [center(s) for s in np.r_[np.arange(x, y, 1.0), y]] + (at_grade if k == THROUGH[-1] else []),
        )
    # The incoming lane stays at ground level alongside the retaining wall.
    # Preserve its original OSM connections at the tile boundary and complete
    # the merge only after passing the foot of the wall.
    incoming = lanes[MERGE]
    lower = np.array(incoming["localCenterline"]) + xyz(base, 0.0)
    onramp = LineString(lower[:, PLAN])
    # Fit the bend through the paved part of 155510427 before its OSM
    # centreline meets the main line. That node is under the bridge.
    merge = [lower[0]]
    for s in np.arange(1.0, onramp.length - 16.0, 1.0):
        merge.append(surface_point(pt(onramp, s)))
    last = merge[-1][PLAN]
    joint = pt(main, cut + 7.0) - 3.49 * across(pt(main, cut + 8.0) - pt(main, cut + 6.0))
    bend = CubicHermiteSpline([last[1], 2660.5, joint[1]], [last[0], 862.84, joint[0]], [0.32, 0.0, -0.655])
    for z in np.arange(last[1] + 1, joint[1] - 0.37, 1.0):
        merge.append(surface_point(np.array([bend(z), z])))
    for s in np.arange(cut + 7.0, join - 0.01, 1.0):
        p = pt(main, s)
        n = across(pt(main, s + 0.5) - pt(main, s - 0.5))
        merge.append(surface_point(p - 3.49 * n * (1 - smooth(s, run, join))))
    merge.append(at_grade[-1])
    merge[1][1] = (merge[0][1] + merge[2][1]) / 2
    track(incoming, merge)
    incoming["nextInTile"] = lanes[THROUGH[-1]]["nextInTile"].copy()
    for name, tris in paint.parts.items():
        vertices = np.concatenate(tris)
        if name in (CURB, SLAB):
            vertical = abs(vertices[:, 4]) < 0.7
            subset = vertices[vertical]
            vertices[vertical, 6] = subset[:, 0] * subset[:, 5] - subset[:, 2] * subset[:, 3]
            vertices[vertical, 7] = subset[:, 1]
        vertices[:, PLAN] -= base
        part = {"material": palette[name], "mode": 4}
        append_geometry(doc, payload, part, vertices, origin, scale, add_accessor)
        parts.append(part)
        delta += len(tris)
    spec["triangles"] += delta
    spec["peakCellTriangles"] += max(delta, 0)
    spec["draws"] = len(parts)
    doc.setdefault("extras", {})[MARKER] = sorted(SURVEY)
    write_glb(path, doc, compact_views(doc, payload))
