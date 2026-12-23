"""Close open ends between two existing retaining walls at a mapped ramp joint."""

import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh

from shapely.ops import substring

from bridge_lane_supports import TravelPaths
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import Paint, PLAN, tags
from roadside_fixtures import read_glb
from route_grade import ground_at
from tunnel_calle26 import cut_faces

MARKER = "rampAbutments"
CONCRETE = "road.separator"


def paths_at_grade(osm, project, offset):
    root = ET.parse(osm)
    nodes = {n.get("id"): n for n in root.findall("node")}
    # A cycleway terminating at a mapped bridge joint is already above
    # the street there. Keep the rest of that approach in the keep-out.
    raised = set()
    for way in root.findall("way"):
        info = tags(way)
        if info.get("bridge") == "yes" and info.get("highway") in {"footway", "cycleway", "path"}:
            refs = way.findall("nd")
            if refs:
                raised.update((refs[0].get("ref"), refs[-1].get("ref")))
    paths = []
    for way in root.findall("way"):
        info = tags(way)
        if info.get("highway") not in {"footway", "pedestrian", "cycleway", "steps", "path"}:
            continue
        if info.get("bridge") == "yes" or info.get("tunnel") == "yes":
            continue
        line = []
        for ref in way.findall("nd"):
            node = nodes.get(ref.get("ref"))
            if node is not None:
                line.append(project((float(node.get("lon")), float(node.get("lat")))) - offset)
        if len(line) > 1:
            path = sh.LineString(line)
            refs = way.findall("nd")
            start = 2 if refs[0].get("ref") in raised else 0
            end = path.length - (2 if refs[-1].get("ref") in raised else 0)
            if end > start:
                paths.append(substring(path, start, end))
    return sh.union_all(paths)


def corners(walls, start, forward, right):
    """Match the two vertical edges at the bridge joint, including the crossfall."""
    rel = walls[:, :, PLAN] - start[PLAN]
    along, across = rel @ forward, rel @ right
    vertical = (np.ptp(walls[:, :, 1], axis=1) > 4.4) & (np.ptp(across, axis=1) < 0.35)
    match = vertical & (abs(along).min(axis=1) < 0.07) & (np.ptp(along, axis=1) > 0.75)
    edge = walls[match][abs(along[match]) < 0.07]
    distance = (edge[:, PLAN] - start[PLAN]) @ right
    sides = []
    for sign in (-1, 1):
        half = sign * distance
        side = edge[(half > 2.4) & (half < 7.8)]
        if len(side) < 2:
            return
        top = side[side[:, 1].argmax()]
        if np.max(np.linalg.norm(side[:, PLAN] - top[PLAN], axis=1)) > 0.05:
            return
        if abs(top[1] - start[1]) > 0.7:
            return
        sides.append(top)
    if np.linalg.norm(np.mean(sides, axis=0)[PLAN] - start[PLAN]) < 0.06:
        return np.array(sides)


def concrete_face(paint, a, b, forward, foot):
    """Flared bearing seat, recessed panel joints and projecting plinth."""
    width = np.linalg.norm((b - a)[PLAN])
    normal = np.array([forward[0], 0.0, forward[1]])

    def corner(s, height, depth):
        p = a + (b - a) * (s / width) + normal * depth
        p[1] = p[1] + height if height < 0 else np.interp(s, (0, width), foot) + height - 0.32
        return p

    def panel(lo, hi, bottom, top, depth):
        # The back is embedded in the ramp, the returns meet the inset joints.
        ring = [(lo, bottom), (hi, bottom), (hi, top), (lo, top)]
        front = [corner(*p, depth) for p in ring]
        back = [corner(*p, -0.16) for p in ring]
        paint.quad(CONCRETE, *front)
        for i in range(4):
            paint.quad(CONCRETE, back[i - 1], back[i], front[i], front[i - 1])

    # The upper lip meets the existing slab without protruding through it.
    panel(0, width, 0, 0.8, 0.19)
    panel(0, width, -1.03, -0.21, 0.23)
    for start in (0, width - 0.47):
        panel(start, start + 0.47, 0.8, -1.03, 0.21)
    n = max(3, round(width / 1.65))
    positions = np.linspace(0.47, width - 0.47, n + 1)
    for lo, hi in zip(positions, positions[1:]):
        panel(lo, lo + 0.034, 0.8, -1.03, 0.014)
        panel(lo + 0.034, hi, 0.8, -1.03, 0.074)


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb, roads):
    """Only close known ramp joints clear of lower traffic and walking routes."""
    reports = {}
    for tile, report in roads.items():
        if not report.get("traffic"):
            continue
        spec = indexed[tile]
        path = output / spec["mesh"]
        doc, raw = read_glb(path)
        if MARKER in doc.get("extras", {}):
            continue
        node = doc["nodes"][0]
        origin, scale = map(np.asarray, (node["translation"], node["scale"]))
        parts = doc["meshes"][node["mesh"]]["primitives"]
        packet = packets[tile]
        lanes = {lane["id"]: lane for lane in packet["lanes"]}
        traffic = TravelPaths(packet["lanes"], measured=True)
        offset = np.array(list(map(int, tile.split("_")))) * size
        paths = paths_at_grade(osm_dir / f"candelaria_{tile}.osm", project, offset)

        def grade(x, z):
            return ground_at(packets, size, step, *(offset + [x, z]))

        paint = Paint()
        concrete = []
        for part in parts:
            if doc["materials"][part["material"]]["name"] != CONCRETE:
                continue
            v, idx = mesh_arrays(doc, raw, part, scale, origin)
            concrete.append(v[idx, :3])
        if not concrete:
            continue
        walls = np.concatenate(concrete)
        joints, patches = [], []
        for road, deck, end in report["traffic"]:
            line = np.asarray(lanes[deck]["localCenterline"])[:: 1 if end == 0 else -1]
            axis = (line[1] - line[0])[PLAN]
            if np.linalg.norm(axis) < 0.01:
                continue
            axis /= np.linalg.norm(axis)
            right = axis[::-1] * [1, -1]
            edge = corners(walls, line[0], axis, right)
            if edge is None:
                continue
            lip = edge[:, PLAN]
            feet = [grade(*q) for q in lip]
            if min(edge[:, 1] - feet) < 4.2:
                continue
            if not paths.is_empty and paths.distance(sh.LineString(lip)) < 1.2:
                continue
            if any(
                traffic.near(q, min(feet) - 0.5, max(edge[:, 1]) - 1.15, 1.95).size
                for q in np.linspace(*lip, 50)
            ):
                continue
            concrete_face(paint, *edge, axis, feet)
            joints.append(road)
            width = np.linalg.norm(lip[1] - lip[0])
            p = lip.mean(axis=0) + axis * 0.03
            lower, upper = min(feet) - 0.18, min(edge[:, 1]) - 0.4
            ident = f"abutment-{road}"
            packet["physics"].append(
                dict(
                    id="col-" + ident,
                    feature=ident,
                    kind="wall",
                    localCenter=np.round([p[0], (upper + lower) / 2, p[1]], 4).tolist(),
                    halfExtents=np.round([width / 2, (upper - lower) / 2, 0.18], 4).tolist(),
                    rotationYXZ=[0, round(float(np.arctan2(axis[0], axis[1])), 6), 0],
                )
            )
            # A second road was rendered under each raised approach. Clip
            # only the ground-level copy inside the measured shadow of the
            # deck and preserve all nearby lanes of the lower intersection.
            area = sh.Polygon(np.vstack([lip - axis, lip[::-1] + axis * 18]))
            mid = line[0][PLAN]
            near = (np.abs(traffic.start[:, PLAN] - mid) <= np.abs(traffic.plan) + 32).all(axis=1)
            protect = []
            for p, d in zip(traffic.start[near], traffic.delta[near]):
                segment = sh.LineString([p[PLAN], (p + d)[PLAN]])
                if segment.distance(area) > 5 or segment.length < 0.01:
                    continue
                f = np.clip(np.dot(mid - p[PLAN], d[PLAN]) / np.dot(d[PLAN], d[PLAN]), 0, 1)
                if (p + d * f)[1] < line[0, 1] - 2.0:
                    protect.append(segment.buffer(3.75, quad_segs=4))
            patches.append(area.difference(sh.union_all(protect)))
        if not joints:
            continue
        payload = bytearray(raw)
        delta = 0
        ground = []
        for part in parts:
            if doc["materials"][part["material"]]["name"] == "ground.pavement":
                v, idx = mesh_arrays(doc, raw, part, scale, origin)
                ground.extend(sh.polygons(v[idx][:, :, PLAN]))
        mask = sh.union_all(patches).intersection(sh.union_all(ground))
        for part in parts[:] if not mask.is_empty else ():
            name = doc["materials"][part["material"]]["name"]
            if name not in {
                "road.marking",
                "road.paint.white",
                "road.paint.yellow",
                "road.asphalt",
                "road.trunk",
            }:
                continue
            v, idx = mesh_arrays(doc, raw, part, scale, origin)
            kept = cut_faces(v[idx], mask, np.zeros(2), grade)
            if kept is None:
                continue
            delta += len(kept) - len(idx)
            if len(kept):
                append_geometry(doc, payload, part, kept.reshape(-1, 8), origin, scale, add_accessor)
            else:
                parts.remove(part)
        mat = next(m for m in doc["materials"] if m["name"] == CONCRETE)
        part = dict(material=len(doc["materials"]), mode=4, extras={MARKER: True})
        doc["materials"].append(
            dict(
                mat,
                extras={**mat.get("extras", {}), "corridorSurface": CONCRETE, MARKER: True},
                emissiveFactor=[0.38, 0.36, 0.33],
            )
        )
        verts = np.concatenate(paint.parts[CONCRETE])
        vertical = np.abs(verts[:, 4]) < 0.6
        verts[vertical, 7] = verts[vertical, 1]
        along_z = vertical & (np.abs(verts[:, 3]) > np.abs(verts[:, 5]))
        verts[along_z, 6] = verts[along_z, 2]
        append_geometry(doc, payload, part, verts, origin, scale, add_accessor)
        parts.append(part)
        delta += len(verts) // 3
        spec["triangles"] += delta
        spec["peakCellTriangles"] += max(delta, 0)
        spec["draws"] = len(parts)
        reports[tile] = doc.setdefault("extras", {})[MARKER] = joints
        write_glb(path, doc, compact_views(doc, payload))
    return reports
