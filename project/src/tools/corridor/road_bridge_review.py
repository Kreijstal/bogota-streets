"""Refit short OSM water crossings and reconnect traffic to the actual roadway."""

from collections import defaultdict
from copy import deepcopy
import xml.etree.ElementTree as ET

import numpy as np

from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import COLORS, WHITE, YELLOW, linear
from roadside_fixtures import read_glb, read_surfaces, SurfaceIndex
from route_grade import ground_at

XZ = [0, 2]
# Existing asphalt underneath these bridges runs continuously across the
# channel. The generic 6 m road-over-road profile extended beyond both banks,
# sometimes into houses. Use just the mapped water span for the new deck.
WATER = {
    "-13_6": ("413955065", "413955066"),
    "-4_4": ("522652898", "1058585401"),
    "-22_8": ("631624706", "631624709"),
    "0_-6": ("527148985", "815068703", "42830997", "529568944"),
    "0_0": ("835203506",),
    "-6_6": ("449873994",),
    "-7_7": ("661082402",),
}
# These OSM sidewalk bridges use the same abutments as the adjoining roads.
WALKS = {
    "522652898": "817434147",
    "1058585401": "523789489",
    "527148985": "1056701171",
    "815068703": "1051315353",
    "835203506": "1084719772",
}
ASPHALT = "bridge.deck.asphalt"


def register_material(doc, palette, name, surface):
    if name in palette:
        return
    material = deepcopy(doc["materials"][palette[surface]])
    material["name"] = name
    if name in (WHITE, YELLOW):
        material["pbrMetallicRoughness"]["baseColorFactor"] = [*linear(COLORS[name]), 1.0]
    palette[name] = len(doc["materials"])
    doc["materials"].append(material)


def origin(tile, size):
    x, z = map(int, tile.split("_"))
    return np.array([x * size, 0.0, z * size])


def lanes_for(packet, way):
    return [l for l in packet["lanes"] if f"-way-{way}-" in l["id"] and l["kind"] == "traffic-lane"]


def old_ribbon(points, center, run=28):
    """Distance to the former deck and two straight 28 m retaining ramps."""
    axis = np.diff(center, axis=0)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    trace = np.vstack((center[0] - run * axis[0], center, center[-1] + run * axis[-1]))
    spans = np.diff(trace, axis=0)
    diff = points[:, None] - trace[:-1]
    t = np.clip(np.sum(diff * spans, axis=2) / np.sum(spans**2, axis=1), 0, 1)
    return np.linalg.norm(diff - t[:, :, None] * spans, axis=2).min(axis=1)


def road_spans(tile, packet, osm_dir, base, water, project):
    root = ET.parse(osm_dir / f"candelaria_{tile}.osm")
    nodes = {n.get("id"): n for n in root.findall("node")}
    result = {}
    walks = {}
    for way in root.findall("way"):
        wid = way.get("id")
        if wid in WALKS.values():
            trace = [nodes[r.get("ref")] for r in way.findall("nd")]
            walks[wid] = (
                np.asarray([project((float(n.get("lon")), float(n.get("lat")))) for n in trace]) - base[XZ]
            )
        if wid not in WATER[tile]:
            continue
        tags = {tag.get("k"): tag.get("v") for tag in way.findall("tag")}
        if tags.get("bridge") != "yes" or tags.get("lanes") != "2":
            continue
        path = np.asarray(lanes_for(packet, wid)[0]["localCenterline"])[:, XZ]
        survey = [nodes[r.get("ref")] for r in way.findall("nd")]
        ends = (
            np.array([project((float(n.get("lon")), float(n.get("lat")))) for n in (survey[0], survey[-1])])
            - base[XZ]
        )
        if np.max(np.linalg.norm(path[[0, -1]] - ends, axis=1)) > 0.1:
            raise ValueError(f"OSM and traffic no longer coincide on {wid}")
        if not any(
            len(water.heights(point)) for a, b in zip(path, path[1:]) for point in np.linspace(a, b, 13)
        ):
            continue
        result[wid] = path, tags.get("oneway") == "yes", tags.get("highway") != "residential"
    return result, walks


def canal(tile, path, packets, size, step, osm_dir, project, add_accessor, write_glb):
    doc, data = read_glb(path)
    if doc.get("extras", {}).get("waterRoadSpans"):
        return {}
    base = origin(tile, size)
    water, road = SurfaceIndex(), SurfaceIndex()
    read_surfaces(path, [0, 0, 0], {"water.channel": water, "road.asphalt": road, "road.trunk": road})
    water.finalize()
    road.finalize()
    packet = packets[tile]
    spans, walks = road_spans(tile, packet, osm_dir, base, water, project)
    if not spans:
        return {}

    def ground(point):
        return ground_at(packets, size, step, *(point + base[XZ]))

    node = doc["nodes"][0]
    offset, scale = np.asarray(node["translation"]), np.asarray(node["scale"])
    parts = doc["meshes"][node["mesh"]]["primitives"]
    palette = {m["name"]: i for i, m in enumerate(doc["materials"])}
    payload = bytearray(data)
    removed = 0
    for part in parts[:]:
        name = doc["materials"][part["material"]]["name"]
        if name not in (
            "road.curb",
            "road.separator",
            "bridge.deck",
            "road.marking",
            "road.paint.white",
            "bridge.footdeck",
            "station.steel",
            "station.yellow",
        ):
            continue
        vertices, idx = mesh_arrays(doc, data, part, scale, offset)
        faces = vertices[idx]
        centers = faces.mean(axis=1)[:, XZ]
        mask = np.zeros(len(idx), dtype=bool)
        for center, _, elevated in spans.values():
            if not elevated:
                continue
            near = np.flatnonzero((abs(centers - center.mean(axis=0)) < 75).all(axis=1))
            candidates = near[old_ribbon(centers[near], center) < 4.2]
            for j in candidates:
                h = [y - ground(np.array([x, z])) for x, y, z in faces[j, :, :3]]
                # The raised road, parapets, hammerheads, backing walls and
                # underside are batched alongside unrelated ground-level curbs.
                if name == "bridge.deck" or (
                    0.40 < max(h) < 7.1 and (name == "road.separator" or max(h) > 0.84)
                ):
                    mask[j] = True
        for center in walks.values():
            near = np.flatnonzero((abs(centers - center.mean(axis=0)) < 45).all(axis=1))
            candidates = near[old_ribbon(centers[near], center, 14) < 1.9]
            for j in candidates:
                h = [y - ground(np.array([x, z])) for x, y, z in faces[j, :, :3]]
                if name in ("station.steel", "station.yellow", "bridge.footdeck") or (
                    name in ("road.curb", "road.separator") and 0.4 < max(h) < 7.1
                ):
                    mask[j] = True
        if not mask.any():
            continue
        removed += int(mask.sum())
        if mask.all():
            parts.remove(part)
        else:
            append_geometry(doc, payload, part, faces[~mask].reshape(-1, 8), offset, scale, add_accessor)

    groups = defaultdict(list)

    def quad(key, points, up=None):
        for order in ([0, 1, 2], [0, 2, 3]):
            xyz = np.asarray(points)[order]
            n = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            n /= np.linalg.norm(n)
            if up is not None and up * n[1] < 0:
                xyz, n = xyz[::-1], -n
            uv = xyz[:, XZ] if up is not None else xyz[:, [np.argmax(abs(n[XZ])[::-1]) * 2, 1]]
            groups[key].append(np.column_stack((xyz, np.tile(n, (3, 1)), uv)))

    for wid, (center, one_way, _) in spans.items():
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
        run = lengths[-1]
        # A shallow camber between the measured pavement elevations. Even
        # on the shortest spans, the added longitudinal grade is below 4%.
        rise = min(0.48, run * 0.012)
        landing = []
        for point in center[[0, -1]]:
            y = ground(point)
            options = road.heights(point)
            landing.append(min(options, key=lambda a: abs(a - y), default=y))
        axis = np.diff(center, axis=0) / np.diff(lengths)[:, None]
        axis = np.vstack((axis[0], axis[1:] + axis[:-1], axis[-1]))
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        sides = axis[:, ::-1] * [-1, 1]
        width = 3.40 if tile == "-4_4" else 3.68

        def at(s, across=0.0, lift=0.0):
            x, z = [np.interp(s, lengths, row) for row in (center + across * sides).T]
            y = np.interp(s, [0, run], landing) + 0.022 + rise * np.sin(np.pi * s / run)
            return np.array([x, y + lift, z])

        stations = np.unique(np.r_[lengths, np.linspace(0, run, int(np.ceil(run / 2)) + 1)])
        for a, b in zip(stations, stations[1:]):
            if b - a < 1e-5:
                continue
            deck = np.array([at(a, -width), at(b, -width), at(b, width), at(a, width)])
            quad(ASPHALT, deck, 1)
            quad("road.separator", deck - [0, 0.60, 0], -1)
            for sign in (-1, 1):
                edge = sign * width
                # Fascia and concrete barrier, tapered towards the upper cap.
                profile = [
                    (edge, -0.60),
                    (edge, 0.89),
                    (edge - 0.17 * sign, 0.89),
                    (edge - 0.17 * sign, 0.39),
                    (edge - 0.33 * sign, 0.12),
                    (edge - 0.33 * sign, 0.0),
                ]
                for n, ((r, h), (q, k)) in enumerate(zip(profile, profile[1:])):
                    band = [at(a, r, h), at(b, r, h), at(b, q, k), at(a, q, k)]
                    quad("road.separator" if n == 0 else "road.curb", band[::sign], 1 if n == 1 else None)
                r = edge - 0.52 * sign
                quad(
                    "road.paint.white",
                    [
                        at(a, r - 0.06, 0.017),
                        at(b, r - 0.06, 0.017),
                        at(b, r + 0.06, 0.017),
                        at(a, r + 0.06, 0.017),
                    ],
                    1,
                )
            if not one_way or (a + b) / 2 % 6 < 3:
                quad(
                    "road.paint.white" if one_way else "road.paint.yellow",
                    [at(a, -0.06, 0.018), at(b, -0.06, 0.018), at(b, 0.06, 0.018), at(a, 0.06, 0.018)],
                    1,
                )
        if wid in WALKS:
            # Follow the road deck and fit the outside handrail to the
            # surveyed sidewalk's outer edge. No ramp beyond the junction.
            walk = walks[WALKS[wid]]
            delta = (walk.mean(axis=0) - center.mean(axis=0)) @ sides[0]
            sign = np.sign(delta)
            inner = width * sign
            outer = sign * max(width + 1.35, abs(delta) + 1.55)

            def walk_point(s, r, h):
                return at(s, r, 0.17 + h)

            for a, b in zip(stations, stations[1:]):
                if b - a < 1e-5:
                    continue
                slab = np.array(
                    [
                        walk_point(a, inner, 0),
                        walk_point(b, inner, 0),
                        walk_point(b, outer, 0),
                        walk_point(a, outer, 0),
                    ]
                )
                quad("bridge.footdeck", slab, 1)
                quad("station.steel", slab - [0, 0.44, 0], -1)
                quad(
                    "road.curb",
                    [slab[2], slab[3], slab[3] - [0, 0.44, 0], slab[2] - [0, 0.44, 0]][:: int(sign)],
                )

            # Steel bands taper along the cross braces. Give posts and rail
            # four closed faces so their width reads from either approach.
            def beam(first, last, radius, material):
                tangent = (last - first) / np.linalg.norm(last - first)
                lateral = np.r_[sides[0, 0], 0, sides[0, 1]] * radius
                up = np.cross(tangent, lateral)
                for c, d in ((lateral, up), (up, -lateral), (-lateral, -up), (-up, lateral)):
                    quad(material, [first + c + d, last + c + d, last + c - d, first + c - d])

            bays = np.linspace(0, run, int(np.ceil(run / 2.1)) + 1)
            for a in bays:
                beam(walk_point(a, outer, 0), walk_point(a, outer, 1.08), 0.045, "station.steel")
            for a, b in zip(bays, bays[1:]):
                beam(walk_point(a, outer, 1.08), walk_point(b, outer, 1.08), 0.055, "station.yellow")
                for first, last in ((0.17, 0.87), (0.87, 0.17)):
                    beam(walk_point(a, outer, first), walk_point(b, outer, last), 0.022, "station.steel")
        for lane in lanes_for(packet, wid):
            xyz = [np.round(at(s, 0, 0.045), 4).tolist() for s in stations]
            lane["localCenterline"] = xyz[::-1] if "-rev-" in lane["id"] else xyz
            if one_way:
                lane["trafficCenterline"] = [np.round(at(s, 1.5, 0.045), 4).tolist() for s in stations]
        connect_span(packet, wid, road)
    for name, faces in groups.items():
        register_material(doc, palette, name, "road.asphalt")
        part = {"material": palette[name], "mode": 4}
        append_geometry(doc, payload, part, np.concatenate(faces), offset, scale, add_accessor)
        parts.append(part)
    doc.setdefault("extras", {})["waterRoadSpans"] = list(spans)
    write_glb(path, doc, compact_views(doc, payload))
    return dict(ways=list(spans), faces=sum(map(len, groups.values())) - removed, draws=len(parts))


def connect_span(packet, wid, road):
    """Match both ends of a measured track without snapping sideways at the bank."""
    bridge = lanes_for(packet, wid)
    for lane in packet["lanes"]:
        if lane["kind"] != "traffic-lane" or lane in bridge:
            continue
        for other in bridge:
            for before, after in ((lane, other), (other, lane)):
                a, b = before["localCenterline"][-1], after["localCenterline"][0]
                if np.linalg.norm(np.subtract(a, b)) >= 0.32:
                    continue
                if after["id"] not in before["nextInTile"]:
                    before["nextInTile"].append(after["id"])
                if not other.get("trafficCenterline") or lane.get("trafficCenterline"):
                    continue
                # Both polylines start at the common endpoint. If there is a
                # nearby tile seam, complete the taper on the deck itself.
                direction = 1 if after is lane else -1
                path = np.asarray(lane["localCenterline"])[::direction]
                span = np.asarray(other["trafficCenterline"])[::-direction]
                knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, XZ], axis=0), axis=1))]
                taper = min(knots[-1], 16.0)
                if taper < 0.01:
                    continue
                probes = np.unique(np.r_[knots, np.linspace(0, taper, 9)])
                trace = np.column_stack([np.interp(probes, knots, col) for col in path.T])
                shift = span[0] - path[0]
                blend = np.minimum(1, probes / taper)
                weight = 1 - blend**2 * (3 - 2 * blend)
                scale = min(1.0, taper / 10.0)
                # Never place the approach off the surveyed pavement.
                while scale > 0.05:
                    candidate = trace + shift * scale * weight[:, None]
                    if all(
                        any(abs(h - y) < 0.32 for h in road.heights([x, z]))
                        for x, y, z in candidate[(probes > 0) & (probes < taper)]
                    ):
                        break
                    scale *= 0.5
                lane["trafficCenterline"] = (
                    (trace + shift * scale * weight[:, None])[::direction].round(4).tolist()
                )
                station = np.r_[0, np.cumsum(np.linalg.norm(np.diff(span[:, XZ], axis=0), axis=1))]
                blend = np.minimum(1, station / 9.0)
                span -= shift * (1 - scale) * (1 - blend**2 * (3 - 2 * blend))[:, None]
                other["trafficCenterline"] = span[::-direction].round(4).tolist()


def through_ramps(output, indexed, packets, size, step, osm_dir):
    """Reconnect matching one-way OSM lanes only where continuous raised mesh exists.

    The lane packer used ground level for untagged ways even when a ramp
    physically overlaps them. It then omitted their nextInTile link due to
    the large difference in Y. Reject forks, turns and unverified shoulders.
    """
    for tile, spec in indexed.items():
        if tile == "-1_1":
            continue
        lanes = [
            l
            for l in packets[tile]["lanes"]
            if l["kind"] == "traffic-lane" and not l.get("underground") and len(l["localCenterline"]) >= 2
        ]
        by_point = defaultdict(list)
        for l in lanes:
            for i in (0, -1):
                x, y, z = l["localCenterline"][i]
                by_point[(x, z, i)].append(l)
        candidates = []
        base = origin(tile, size)
        for key, sources in by_point.items():
            x, z, i = key
            dests = by_point.get((x, z, -1 - i), ())
            if len(sources) != 1 or len(dests) != 1:
                continue
            bridge, approach = sources[0], dests[0]
            if approach.get("trafficCenterline") or bridge.get("trafficCenterline"):
                continue
            edge = bridge["localCenterline"][i]
            start = approach["localCenterline"][-1 - i]
            if not 5.7 < edge[1] - start[1] < 6.1:
                continue
            if not (x > 30 and z > 30 and x < size - 30 and z < size - 30):
                continue
            if -300 < x + base[0] < 260 and -840 < z + base[2] < 820:
                continue
            candidates.append((bridge, approach, i))
        if not candidates:
            continue
        ways = {}
        restricted = set()
        root = ET.parse(osm_dir / f"candelaria_{tile}.osm")
        for way in root.findall("way"):
            tags = {u.get("k"): u.get("v") for u in way.findall("tag")}
            if tags.get("oneway") == "yes":
                ways[way.get("id")] = ([u.get("ref") for u in way.findall("nd")], tags)
        for r in root.findall("relation"):
            if any(u.get("v", "").startswith("restriction") for u in r.findall("tag")):
                restricted.update(u.get("ref") for u in r.findall("member") if u.get("type") == "way")
        deck = SurfaceIndex()
        read_surfaces(output / spec["mesh"], [0, 0, 0], {"bridge.deck": deck})
        deck.finalize()
        for bridge, approach, i in candidates:
            if approach.get("trafficCenterline"):
                continue
            wids = [l["id"].split("way-")[-1].split("-")[0] for l in (bridge, approach)]
            if not all(w in ways and w not in restricted for w in wids):
                continue
            (on, tags), (off, road) = (ways[w] for w in wids)
            if not tags.get("bridge") or road.get("bridge") or on[i] != off[-1 - i]:
                continue
            xyz = np.array(approach["localCenterline"])[:: 1 if i == -1 else -1]
            stations = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz[:, XZ], axis=0), axis=1))]
            if stations[-1] < 30:
                continue
            coords = np.unique(np.r_[stations, np.arange(30)])
            line = np.column_stack([np.interp(coords, stations, col) for col in xyz.T])
            top = bridge["localCenterline"][i][1]
            for j, s in enumerate(coords):
                if s >= 28:
                    break
                x, y, z = line[j]
                expected = y + (top - xyz[0, 1]) * (1 - s / 28)
                if s == 0:
                    line[j, 1] = top
                    continue
                tangent = (line[j + 1] - line[j - 1])[XZ]
                if not np.linalg.norm(tangent):
                    break
                side = tangent[::-1] * [1, -1] / np.linalg.norm(tangent)
                error = []
                for width in (0, -1.23, 1.23):
                    heights = deck.heights([x, z] + width * side) + 0.045
                    error.append(min(heights - expected, key=abs, default=np.inf))
                if max(map(abs, error)) > 0.36:
                    break
                line[j, 1] = expected + error[0]
            if s < 28:
                continue
            run = np.diff(coords)
            grade = abs(np.diff(line[:, 1])) / np.maximum(run, 0.001)
            if grade[coords[:-1] < 29].max() > 0.27:
                continue
            approach["trafficCenterline"] = np.round(line[:: 1 if i == -1 else -1], 4).tolist()
            before, after = (bridge, approach) if i == -1 else (approach, bridge)
            if after["id"] not in before["nextInTile"]:
                before["nextInTile"].append(after["id"])
            yield tile, approach["id"], bridge["id"], i


def clear_calle100_tree(path, add_accessor, write_glb):
    """The trunk on the westbound ramp penetrates the parapet and roadway."""
    doc, data = read_glb(path)
    if doc.get("extras", {}).get("calle100RampClear"):
        return 0
    base = origin("3_-9", 640)
    node = doc["nodes"][0]
    offset, scale = np.asarray(node["translation"]), np.asarray(node["scale"])
    payload = bytearray(data)
    removed = 0
    for part in doc["meshes"][node["mesh"]]["primitives"]:
        name = doc["materials"][part["material"]]["name"]
        if name not in ("ground.grass", "ground.dirt"):
            continue
        v, ind = mesh_arrays(doc, data, part, scale, offset)
        centers = v[ind, :3].mean(axis=1) + base
        distance = np.linalg.norm(centers[:, XZ] - [2285.71, -5556.35], axis=1)
        mask = (distance < 0.4) if name == "ground.dirt" else (distance < 6) & (centers[:, 1] > 2.5)
        if mask.any():
            removed += int(mask.sum())
            append_geometry(doc, payload, part, v[ind[~mask]].reshape(-1, 8), offset, scale, add_accessor)
    if removed:
        if removed != 260:
            raise ValueError("Recheck the Calle 100 trunk and crown before clearing the ramp")
        doc.setdefault("extras", {})["calle100RampClear"] = True
        write_glb(path, doc, compact_views(doc, payload))
    return removed


def fit_residential_lane(tile, way, path, packet):
    """Short unmarked roads across narrow channels already have a surface."""
    road = SurfaceIndex()
    read_surfaces(path, [0, 0, 0], {"road.asphalt": road, "road.trunk": road})
    road.finalize()
    count = 0
    for lane in lanes_for(packet, way):
        start, end = np.asarray(lane["localCenterline"])[[0, -1]]
        xyz = np.linspace(start, end, 7)
        for k, point in enumerate(xyz):
            heights = road.heights(point[XZ])
            if not len(heights):
                heights = road.heights(point[XZ] * 0.98 + xyz[3, XZ] * 0.02)
            if not len(heights) or not 5.7 < point[1] - max(heights) < 6.1:
                break
            point[1] = max(heights) + 0.045
        else:
            lane["localCenterline"] = xyz.round(4).tolist()
            count += 1
    if count:
        connect_span(packet, way, road)
    return count


# Clear lengths to the first surveyed junction or seam, in metres from the
# deck abutment. The tagged carriageways have no intermediate road crossings.
# The lateral limits match the two measured vertices of each deck end.
GRADE_RUN = {
    # Transversal 60, both carriageways
    "1176617733": (81.75, 3, ((354.87, 5.93, 188.79), (365.97, 6.03, 189.03))),
    "246734570": (91.0, 3, ((339.17, 5.76, 190.05), (350.27, 5.87, 189.99))),
    # Diagonal 61C
    "1180757294": (98.0, 2, ((183.32, 2.36, 354.93), (184.23, 2.48, 347.38))),
    # Carrera 13 (ground rises towards the ramp toe)
    "175957676": (41.25, 3, ((244.27, 43.25, 40.4), (254.81, 44.28, 43.9))),
}


def upper_paint(groups, xyz, stations, offsets):
    """Clip the four stripes to each measured deck triangle, preserving its plane."""

    def clip(vertices, column, bound, sign):
        out = []
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            u, v = sign * (a[column] - bound), sign * (b[column] - bound)
            if (u >= 0) != (v >= 0):
                out.append(a + u / (u - v) * (b - a))
            if v >= 0:
                out.append(b)
        return out

    for radius in (-5.05, -1.7, 1.7, 5.05):
        poly = list(np.column_stack((xyz, stations, offsets)))
        poly = clip(clip(poly, 4, radius - 0.075, 1), 4, radius + 0.075, -1)
        if not poly:
            continue
        if abs(radius) > 2:
            bands = [poly]
        else:
            bands = [
                clip(clip(poly, 3, t, 1), 3, t + 3, -1)
                for t in np.arange(9 * np.floor(stations.min() / 9), stations.max(), 9)
            ]
        for band in bands:
            for a, b in zip(band[1:], band[2:]):
                face = np.array([band[0], a, b])[:, :3]
                n = np.cross(face[1] - face[0], face[2] - face[0])
                if n[1] < 1e-8:
                    continue
                face[:, 1] += 0.019
                groups["road.paint.white"].append(
                    np.column_stack((face, np.tile(n / np.linalg.norm(n), (3, 1)), face[:, XZ]))
                )


def regrade(tile, path, packet, spec, lane, bridge, end, size, step, add_accessor, write_glb):
    """Rebuild the retaining ramp from deck edge to surveyed asphalt."""
    wid = lane["id"].split("way-")[1].split("-")[0]
    run, count, ends = GRADE_RUN[wid]
    xyz = np.asarray(lane["localCenterline"])[:: 1 if end == -1 else -1]
    center = xyz[:, XZ]
    stations = np.r_[0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
    if stations[-1] < run:
        raise ValueError(f"No longer sufficient surveyed run for {wid}")
    base = origin(tile, size)
    road = SurfaceIndex()
    read_surfaces(path, [0, 0, 0], {"road.asphalt": road, "road.trunk": road})
    road.finalize()

    def ground(q):
        return ground_at({tile: packet}, size, step, *(base[XZ] + q))

    def point(s):
        return np.array([np.interp(s, stations, row) for row in center.T])

    def lateral(s):
        tangent = point(s + 2.0) - point(s - 2.0)
        return tangent[::-1] * [1, -1] / np.linalg.norm(tangent)

    corners = np.asarray(ends)
    if np.dot(corners[1, XZ] - corners[0, XZ], lateral(0)) < 0:
        corners = corners[::-1]
    start = corners.mean(axis=0)
    half = (corners[1] - corners[0]) / 2
    width = np.linalg.norm(half[XZ])
    old_side = half[XZ] / width
    old_axis = old_side[::-1] * [-1, 1]
    if np.linalg.norm(start[XZ] - point(0)) > 0.03:
        raise ValueError(f"Deck and mapped ramp no longer coincide: {wid}")
    toe = point(run)
    high = start[1]
    low = min(road.heights(toe), key=lambda y: abs(y - ground(toe))) + 0.014
    grade = (high - low) / run
    if not 0 < grade < 0.08:
        raise ValueError(f"Insufficient length at {wid}: {grade}")
    # Preserve the measured crossfall at the deck and match the roadway
    # at the toe. Interpolate the lateral axis as the mapped road curves.
    side = lateral(run)
    crossfall = (ground(toe + side * width) - ground(toe - side * width)) / 2

    def at(s, radius=0.0, lift=0.0):
        blend = min(1.0, s / 10.0)
        x, z = point(s) + radius * (old_side * (1 - blend) + lateral(s) * blend)
        y = high - grade * s + lift + radius / width * np.interp(s, [0, run], [half[1], crossfall])
        return np.array([x, y, z])

    doc, data = read_glb(path)
    node = doc["nodes"][0]
    offset, scale = np.asarray(node["translation"]), np.asarray(node["scale"])
    parts = doc["meshes"][node["mesh"]]["primitives"]
    palette = {m["name"]: i for i, m in enumerate(doc["materials"])}
    payload = bytearray(data)
    removed = 0
    added = defaultdict(list)
    line = np.asarray(bridge["localCenterline"])[:, XZ]
    deck_length = np.linalg.norm(line[-1] - line[0])
    replaced = 0
    for part in parts[:]:
        name = doc["materials"][part["material"]]["name"]
        if name not in ("bridge.deck", "road.curb", "road.separator", "road.marking"):
            continue
        v, ind = mesh_arrays(doc, data, part, scale, offset)
        faces = v[ind]
        rel = faces[:, :, [0, 2]] - start[XZ]
        along = rel @ old_axis
        side_dist = rel @ old_side
        mask = (
            (along.min(axis=1) > -0.07)
            & (along.max(axis=1) < 28.07)
            & (abs(side_dist).max(axis=1) < width + 0.08)
        )
        if name == "bridge.deck":
            replaced += int(mask.sum())
        else:
            for j in np.flatnonzero(mask):
                # Match the two retaining walls, parapets and underside only.
                heights = np.array([y - ground(np.array([x, z])) for x, y, z in faces[j, :, :3]])
                residual = heights - 5.84 * (1 - along[j] / 28)
                wall = np.max(abs(abs(side_dist[j]) - width)) < 0.08 and heights.max() > 0.32
                soffit = name == "road.separator" and np.max(abs(residual + 0.34)) < 0.105
                mask[j] = wall or soffit
        if name == "road.marking":
            mask[:] = False
        if count == 3 and name in ("road.marking", "bridge.deck"):
            # These straight 3-lane OSM spans shipped with one stripe along
            # their center. Keep the deck triangles intact for collision.
            # Measure from the entire OSM centerline. Quantized transverse
            # edges can accumulate a decimetre of drift over a 190 m span.
            axis = (line[end] - line[-1 - end]) / deck_length
            along = rel @ axis
            side_dist = rel @ (axis[::-1] * [1, -1])
            extent = deck_length + (13.0 if tile == "-12_7" else 0.0)
            half_strip = 0.14 if name == "road.marking" else width + 0.1
            near = (
                (along.mean(axis=1) < -0.05)
                & (along.mean(axis=1) > -extent)
                & (abs(side_dist).max(axis=1) < half_strip)
            )
            for j in np.flatnonzero(near):
                if along[j].max() > 0.09 or along[j].min() < -extent - 0.24:
                    continue
                face = faces[j]
                q = face[:, :3].mean(axis=0)
                if abs(q[1] - ground(q[XZ]) - 5.85) > (2.9 if along[j].mean() < -deck_length else 0.24):
                    continue
                mask[j] = True
                if name == "bridge.deck":
                    face[:, 6:] = face[:, XZ]
                    added[ASPHALT].append(face)
                    upper_paint(added, face[:, :3], along[j], side_dist[j])
        if not mask.any():
            continue
        removed += int(mask.sum())
        if mask.all():
            parts.remove(part)
        else:
            append_geometry(doc, payload, part, faces[~mask].reshape(-1, 8), offset, scale, add_accessor)
    if replaced < 12:
        raise ValueError(f"Could not recover both sides of ramp {wid}: {replaced}")

    def quad(key, band, up=False):
        for order in ([0, 1, 2], [0, 2, 3]):
            face = np.asarray(band)[order]
            n = np.cross(face[1] - face[0], face[2] - face[0])
            n /= np.linalg.norm(n)
            if up and n[1] < 0:
                face, n = face[::-1], -n
            uv = face[:, XZ] if up else face[:, [np.argmax(abs(n[XZ])[::-1]) * 2, 1]]
            added[key].append(np.column_stack((face, np.tile(n, (3, 1)), uv)))

    # Subdivide at OSM vertices and marking boundaries so paint never bridges
    # over a bend or sinks into the surface.
    slices = np.unique(np.r_[stations[stations < run], np.arange(0, run, 1.5), run])
    for a, b in zip(slices, slices[1:]):
        if b - a < 1e-6:
            continue
        quad(ASPHALT, [at(a, -width), at(b, -width), at(b, width), at(a, width)], True)
        for sign in (-1, 1):
            edge = sign * width
            x, y = at(a, edge), at(b, edge)
            foot = [np.array([p[0], ground(p[XZ]) - 0.18, p[2]]) for p in (x, y)]
            quad("road.separator", [x, y, foot[1], foot[0]][::sign])
            # Concrete curb, inclined safety face and narrow top cap.
            profile = [
                (edge, 0),
                (edge, 0.94),
                (edge - sign * 0.16, 0.94),
                (edge - sign * 0.16, 0.38),
                (edge - sign * 0.32, 0.13),
                (edge - sign * 0.32, 0.0),
            ]
            for j, ((r, h), (q, k)) in enumerate(zip(profile, profile[1:])):
                quad("road.curb", [at(a, r, h), at(b, r, h), at(b, q, k), at(a, q, k)][::sign], j == 1)
        lines = [-width + 0.50, width - 0.50]
        if (a + b) / 2 % 9 < 3:
            lines.extend([-1.7, 1.7] if count == 3 else [0.0])
        for r in lines:
            quad(
                "road.paint.white",
                [
                    at(a, r - 0.075, 0.018),
                    at(b, r - 0.075, 0.018),
                    at(b, r + 0.075, 0.018),
                    at(a, r + 0.075, 0.018),
                ],
                True,
            )
    for name, faces in added.items():
        register_material(doc, palette, name, "road.trunk")
        part = {"material": palette[name], "mode": 4}
        append_geometry(doc, payload, part, np.concatenate(faces), offset, scale, add_accessor)
        parts.append(part)
    delta = sum(map(len, added.values())) - removed
    spec["triangles"] += delta
    spec["peakCellTriangles"] += max(delta, 0)
    spec["draws"] = len(parts)
    doc.setdefault("extras", {}).setdefault("mappedRoadRamps", []).append(wid)
    write_glb(path, doc, compact_views(doc, payload))
    track = [at(s, 0, 0.045).round(4).tolist() for s in slices]
    track.extend(xyz[stations > run].tolist())
    lane["trafficCenterline"] = track[:: 1 if end == -1 else -1]
    return dict(way=wid, grade=round(float(grade), 5), run=run, faces=delta)


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    result = {}
    if "3_-9" in indexed:
        spec = indexed["3_-9"]
        removed = clear_calle100_tree(output / spec["mesh"], add_accessor, write_glb)
        spec["triangles"] -= removed
        if removed:
            result["3_-9"] = {"faces": -removed}
    for tile, way in (("-19_7", "1218094322"), ("-23_8", "87065772")):
        if tile in indexed:
            fixed = fit_residential_lane(tile, way, output / indexed[tile]["mesh"], packets[tile])
            if fixed:
                result[tile] = {"aligned": fixed}
    for tile in WATER:
        if tile not in indexed:
            continue
        spec = indexed[tile]
        stats = canal(
            tile, output / spec["mesh"], packets, size, step, osm_dir, project, add_accessor, write_glb
        )
        if stats:
            spec["triangles"] += stats["faces"]
            spec["draws"] = stats["draws"]
            spec["peakCellTriangles"] += max(stats["faces"], 0)
            result[tile] = stats
    for tile, road, deck, end in through_ramps(output, indexed, packets, size, step, osm_dir):
        result.setdefault(tile, {}).setdefault("traffic", []).append((road, deck, end))
        wid = road.split("way-")[1].split("-")[0]
        if wid in GRADE_RUN:
            spec = indexed[tile]
            lane = next(l for l in packets[tile]["lanes"] if l["id"] == road)
            record = regrade(
                tile,
                output / spec["mesh"],
                packets[tile],
                spec,
                lane,
                next(l for l in packets[tile]["lanes"] if l["id"] == deck),
                end,
                size,
                step,
                add_accessor,
                write_glb,
            )
            result[tile].setdefault("graded", []).append(record)
    return result
