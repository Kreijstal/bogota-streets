"""Refit the existing vehicular bridge bents to the packed road and DEM.

Concrete soffit ribbons exported with the winding of the road top disappear
when seen from below. Restore their underside without introducing a second
driving surface. A clipped pier is never extended into a traffic lane.
"""

from collections import defaultdict
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np

import shapely as sh

from bridge_lane_supports import TravelPaths, PLAN, PAVEMENT
from calle92_supports import pieces
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry

from regulatory_signage import Paint, tags
from roadside_fixtures import SurfaceIndex, read_glb, read_surfaces
from route_grade import ground_at

MARKER = "vehicularBridgeReview"
DECKS = {"bridge.deck", "bridge.deck.asphalt", "bridge.deck.busway"}
# Other passes own the CAD interchange and shallow water crossings.
SKIP = {"-1_1", "-13_6"}
SHALLOW = {
    "-4_4": ((-2318.0, 3145.0, 60.0),),
    "-22_8": ((-13650.0, 5138.0, 55.0), (-13680.0, 5230.0, 50.0)),
}
FORBIDDEN = {
    *PAVEMENT,
    "water.channel",
    "road.cycleway",
    "station.floor",
    "station.glass",
    "bridge.footdeck",
    "ground.brickPavers",
}


def alignment(osm, project, offset):
    """Return OSM bridge segments in the same frame as the packed tile."""
    if not osm.is_file():
        return None
    root = ET.parse(osm)
    nodes = {n.get("id"): n for n in root.findall("node")}
    rows = []
    for way in root.findall("way"):
        info = tags(way)
        if info.get("bridge", "no") in ("no", "0") or info.get("highway", "").removesuffix("_link") not in {
            "trunk",
            "service",
            "busway",
            "primary",
            "secondary",
            "tertiary",
            "motorway",
            "living_street",
            "residential",
            "unclassified",
        }:
            continue
        coords = []
        for ref in way.findall("nd"):
            n = nodes.get(ref.get("ref"))
            if n is not None:
                coords.append(project((float(n.get("lon")), float(n.get("lat")))))
        points = np.asarray(coords)
        for a, b in zip(points, points[1:]):
            if np.linalg.norm(b - a) > 0.05:
                rows.append((a - offset, b - offset, way.get("id")))
    if not rows:
        return None
    start, end, ways = zip(*rows)
    start = np.asarray(start)
    delta = np.asarray(end) - start
    length = np.linalg.norm(delta, axis=1)
    unit = delta / length[:, None]

    def match(p):
        t = np.clip(np.sum((p - start) * unit, axis=1), 0.0, length)
        dist = np.linalg.norm(p - start - t[:, None] * unit, axis=1)
        j = dist.argmin()
        return dist[j], unit[j], ways[j]

    return match


@dataclass
class Shaft:
    part: int
    indices: np.ndarray
    point: np.ndarray
    bottom: float
    top: float
    deck: float
    ground: float
    tangent: np.ndarray
    way: str


def beam(paint, a, b, low, high, width):
    """A closed, haunched crosshead, with sloped outer shoulders."""
    axis = (b - a) / np.linalg.norm(b - a)
    lateral = axis[::-1] * [1, -1]
    d = high - low
    sections = []
    for p, y in ((a - axis * 0.22, low + 0.24 * d), (a, low), (b, low), (b + axis * 0.22, low + 0.24 * d)):
        sections.append(
            np.array(
                [
                    [q[0], h, q[1]]
                    for q, h in (
                        (p - lateral * width, y),
                        (p + lateral * width, y),
                        (p + lateral * width, high),
                        (p - lateral * width, high),
                    )
                ]
            )
        )
    for left, right in zip(sections, sections[1:]):
        for i in range(4):
            paint.quad("road.curb", left[i - 1], left[i], right[i], right[i - 1])
    paint.quad("road.curb", *sections[0][::-1])
    paint.quad("road.curb", *sections[-1])


def pier(paint, p, bottom, top):
    """Rebuild the twelve-sided pier, its flared bearing and footing as a single shell."""
    ring = np.arange(12) * np.pi / 6.0
    circle = np.column_stack((np.cos(ring), np.sin(ring)))
    sections = (
        (bottom, 0.70),
        (bottom + 0.30, 0.70),
        (bottom + 0.48, 0.61),
        (top - 0.44, 0.61),
        (top - 0.12, 0.72),
        (top, 0.72),
    )
    rings = [
        np.column_stack((p[0] + r * circle[:, 0], np.full(len(ring), y), p[1] + r * circle[:, 1]))
        for y, r in sections
    ]
    for lower, upper in zip(rings, rings[1:]):
        for i in range(len(ring)):
            paint.quad("road.separator", lower[i - 1], upper[i - 1], upper[i], lower[i])
    for i in range(1, len(ring) - 1):
        paint.triangle("road.separator", rings[0][0], rings[0][i], rings[0][i + 1])
        paint.triangle("road.separator", rings[-1][0], rings[-1][i + 1], rings[-1][i])


def repair(path, tile, packet, size, step, osm_dir, project, add_accessor, write_glb):
    from pack_tiles import DOWNTOWN_BOUNDS

    if tile in SKIP:
        return None
    doc, data = read_glb(path)
    if MARKER in doc.get("extras", {}) or not any(m["name"] in DECKS for m in doc["materials"]):
        return None
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    offset = np.array([int(n) * size for n in tile.split("_")])
    match = alignment(osm_dir / f"candelaria_{tile}.osm", project, offset)

    def accepted(p):
        x, z = p + offset
        if DOWNTOWN_BOUNDS[0] < x < DOWNTOWN_BOUNDS[1] and DOWNTOWN_BOUNDS[2] < z < DOWNTOWN_BOUNDS[3]:
            return False
        return not any((x - a) ** 2 + (z - b) ** 2 < radius**2 for a, b, radius in SHALLOW.get(tile, ()))

    def grade(p):
        return ground_at({tile: packet}, size, step, *(np.clip(p, 0.01, size - 0.01) + offset))

    deck, terrain, paved, roof, tunnel = (SurfaceIndex() for _ in range(5))
    concrete = {}
    structural = SurfaceIndex()
    bus = SurfaceIndex()
    tops = []
    for i, part in enumerate(parts):
        m = doc["materials"][part["material"]]["name"]
        if m not in FORBIDDEN | DECKS | {
            "road.separator",
            "ground.pavement",
            "tunnel.roof",
            "tunnel.floor",
            "tunnel.busway",
        }:
            continue
        v, ind = mesh_arrays(doc, data, part, scale, origin)
        tri = v[ind, :3]
        if m == "road.separator":
            concrete[i] = (v, ind)
            norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            structural.add(tri[norm[:, 1] > 0.8 * np.linalg.norm(norm, axis=1)])
        elif m in DECKS:
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            top = tri[n[:, 1] > 0.8 * np.linalg.norm(n, axis=1)]
            deck.add(top)
            tops.extend(top)
        elif m == "ground.pavement":
            terrain.add(tri)
        elif m == "tunnel.roof":
            roof.add(tri)
        elif m.startswith("tunnel."):
            tunnel.add(tri)
        else:
            paved.add(tri)
            if m == "road.busway":
                bus.add(tri)
    if not deck.bins:
        return None
    for index in (deck, terrain, paved, roof, tunnel, structural, bus):
        index.finalize()

    paint = Paint()
    supports = []
    soffits = []
    # The source puts a 0.72 m deep ribbon between the parapets, inset
    # by 35 cm on each side and visible only from above. Reconstruct the
    # soffit across the full measured deck. Leave the driving mesh alone.
    edges = {}
    for face in tops:
        center = face.mean(axis=0)
        p = center[PLAN]
        if not accepted(p) or center[1] < grade(p) + 1.55:
            continue
        if not any(0.61 < center[1] - h < 0.83 for h in structural.heights(p)):
            continue
        underside = face.copy()
        underside[:, 1] -= 0.735
        paint.triangle("road.separator", *underside[::-1])
        soffits.append(p)
        for a, b in zip(face, np.roll(face, -1, axis=0)):
            key = tuple(sorted((tuple(np.round(a, 2)), tuple(np.round(b, 2)))))
            if key in edges:
                edges[key] = None
            else:
                edges[key] = a, b, center
    for edge in edges.values():
        if edge is None:
            continue
        a, b, center = edge
        d = b[PLAN] - a[PLAN]
        if np.linalg.norm(d) < 0.12:
            continue
        n = d[::-1] * [1, -1] / np.linalg.norm(d)
        if n @ (center[PLAN] - a[PLAN]) < 0:
            n = -n
        # A small inset prevents overlap with the original vertical fascia.
        shift = np.array([n[0] * 0.026, 0.0, n[1] * 0.026])
        x, y = a + shift, b + shift
        low = [0.0, 0.735, 0.0]
        paint.quad("road.separator", x, y, y - low, x - low)
        paint.quad("road.separator", y, x, x - low, y - low)

    remove = defaultdict(list)
    for i, (v, ind) in concrete.items():
        if match is None:
            continue
        cs, lo, hi, span, inside = pieces(v, ind, ([0.45, 0.45], [size - 0.45, size - 0.45]))
        # At the NQS interchange clipping left partial cylinder shells
        # overlapping the replacement bents or the footbridge. Identify
        # only those measured fragments, never the complete piers.
        if tile == "-4_5":
            fragments = np.array([[-2075.51, 3317.515], [-1994.70, 3247.255], [-1981.235, 3229.74]])
            for k in np.flatnonzero(inside & (abs(span[:, 1] - 3.2) < 0.04)):
                p = (hi[k, PLAN] + lo[k, PLAN]) * 0.5
                if (
                    lo[k, 1] - grade(p) > 1.0
                    and np.linalg.norm(fragments - p - offset, axis=1).min() < 0.06
                ):
                    remove[i].extend(np.flatnonzero(cs == k))
        pick = inside & (span[:, 1] > 1.45) & (span[:, 1] < 13)
        pick &= ((span[:, PLAN] > 1.13) & (span[:, PLAN] < 1.64)).all(axis=1)
        for k in np.flatnonzero(pick):
            p = (hi[k, PLAN] + lo[k, PLAN]) * 0.5
            if not accepted(p):
                continue
            distance, tangent, way = match(p)
            if distance > 11.0:
                continue
            y = hi[k, 1]
            level = min(deck.heights(p), key=lambda h: abs(h - y - 1.5), default=None)
            if level is None or abs(level - y - 1.50) > 0.46:
                continue
            ids = np.flatnonzero(cs == k)
            if len(ids) < 8 or len(ids) > 180:
                continue
            supports.append(Shaft(i, ids, p, lo[k, 1], y, level, grade(p), tangent, way))

    lanes = TravelPaths(packet["lanes"])
    changed = []
    physics = packet["physics"]
    occupied = [np.array(s.point) for s in supports]
    targets = []
    for j, s in enumerate(supports):
        floor = terrain.heights(s.point)
        if not len(floor):
            continue
        # A clipped cylinder with its lower ring above the terrain is a
        # suspended fragment. Also catch non-clipped shafts in travel lanes.
        gap = s.bottom - s.ground
        blocked = lanes.near(s.point, s.ground, s.top + 0.20, 2.14, grade_tolerance=0.96).size > 0
        # Concrete bus aprons can continue below a raised lane, outside
        # the narrow strip occupied by the routed lane centreline.
        apron = any(h < s.top - 0.8 for h in bus.heights(s.point))
        if gap > 0.26 or blocked or apron:
            targets.append(j)
    # Anchor replacement piers only on existing solid ground or over a
    # covered tunnel slab. The vehicle envelope is checked separately.

    def safe(q, s):
        if not (np.all(q > 1.0) and np.all(q < size - 1.0) and accepted(q)):
            return None
        h = grade(q)
        if s.top - h < 1.6:
            return None
        if lanes.near(q, h, s.top + 0.16, 2.56, grade_tolerance=1.0).size:
            return None
        if any(np.linalg.norm(q - p) < 2.05 for p in occupied if p is not None):
            return None
        if any(np.linalg.norm(q - np.array(a["localPosition"])[PLAN]) < 1.2 for a in packet["placements"]):
            return None
        for item in physics:
            if item["kind"] not in ("building", "platform", "station", "pier"):
                continue
            half = np.asarray(item["halfExtents"])[PLAN]
            diff = q - np.array(item["localCenter"])[PLAN]
            if np.linalg.norm(diff) > np.linalg.norm(half) + 1.2:
                continue
            yaw = item.get("rotationYXZ", [0, 0, 0])[1]
            c, r = np.cos(yaw), np.sin(yaw)
            if np.all(np.abs(diff @ np.array([[c, r], [-r, c]])) < half + 1.0):
                return None
        faces = paved.nearby(q, 1.05)
        if len(faces):
            mask = (faces[:, :, 1].min(axis=1) < s.top + 0.5) & (faces[:, :, 1].max(axis=1) > h - 1.0)
            flat = faces[mask][:, :, PLAN]
            if len(flat) and sh.dwithin(sh.polygons(flat), sh.Point(q), 0.95).any():
                return None
        heights = []
        for a in np.arange(8) * np.pi / 4:
            sample = q + 0.9 * np.array([np.cos(a), np.sin(a)])
            levels = terrain.heights(sample)
            if not len(levels):
                return None
            if len(tunnel.heights(sample)) and not len(roof.heights(sample)):
                return None
            if any(y < s.top + 0.25 for y in deck.heights(sample)):
                return None
            heights.append(max(levels))
        return min(heights) - 0.06

    for j in targets:
        s = supports[j]
        p = s.point
        occupied[j] = None
        across = s.tangent[::-1] * [1, -1]
        point = None
        top = s.top
        # Keep the actual bearing location. A shoulder footing can support
        # it via a transverse crosshead where the mapped lane runs below.
        for shift in [0.0] + [
            sign * distance for distance in np.arange(1.0, 8.51, 0.5) for sign in (-1, 1)
        ]:
            q = p + shift * across
            foot = safe(q, s)
            if foot is None:
                continue
            if shift and any(
                lanes.near(pos, s.ground - 2.0, s.top + 0.25, 2.34, grade_tolerance=0.95).size
                and len(lanes.near(pos, s.top - 3.77, s.top + 0.25, 2.34, grade_tolerance=0.0))
                for pos in np.linspace(p, q, int(abs(shift) * 2) + 2)
            ):
                continue
            point = q
            break
        remove[s.part].extend(s.indices)
        parent = [
            a
            for a in physics
            if a["kind"] == "pier" and np.linalg.norm(p - np.array(a["localCenter"])[PLAN]) < 0.22
        ]
        for old in parent:
            physics.remove(old)
        record = {
            "point": p.round(3).tolist(),
            "deck": round(float(s.deck), 3),
            "way": s.way,
            "forward": s.tangent.round(6).tolist(),
        }
        if point is None:
            # Parallel mapped roadways can share a bent. Carry the original
            # bearing across to a confirmed, standing shaft at the same grade.
            # Do not add a shaft at a lane crossing or into an unknown parcel.
            record["action"] = "clear"
            nearby = sorted(
                (np.linalg.norm(q - p), k)
                for k, q in enumerate(occupied)
                if q is not None and (k not in targets or k < j)
            )
            for distance, k in nearby:
                if distance > 9.6:
                    break
                q = occupied[k]
                if distance < 1.6:
                    record["action"] = "shared"
                    break
                if abs((p - q) @ s.tangent) > max(1.7, distance * 0.36):
                    continue
                other = supports[k]
                if abs(other.top - s.top) > 0.48:
                    continue
                low = min(s.top, other.top) - 0.035
                high = min(s.deck, other.deck) - 0.715
                if any(
                    lanes.near(pos, low - 3.85, high + 0.25, 2.4, grade_tolerance=0.0).size
                    for pos in np.linspace(p, q, int(distance * 2) + 2)
                ):
                    continue
                if not all(
                    any(abs(h - s.deck) < 0.6 for h in deck.heights(pos))
                    for pos in np.linspace(p, q, 5)[[0, -1]]
                ):
                    continue
                direction = (q - p) / distance
                beam(paint, p - 0.38 * direction, q + 0.28 * direction, low, high, 0.69)
                record.update(action="connect", bearing=q.round(3).tolist())
                break
        else:
            occupied[j] = point
            if shift:
                direction = np.sign(shift) * across
                beam(
                    paint, p - 0.38 * direction, point + 0.54 * direction, s.top - 0.06, s.deck - 0.70, 0.74
                )
            pier(paint, point, foot, s.top + 0.08)
            record.update(action="reposition" if shift else "seat", footing=point.round(3).tolist())
            ident = f"viaduct-{tile}-{s.way}-{j}"
            physics.append(
                {
                    "id": "col-" + ident,
                    "kind": "pier",
                    "feature": ident,
                    "localCenter": [
                        round(float(point[0]), 3),
                        round(float((foot + s.top) / 2), 3),
                        round(float(point[1]), 3),
                    ],
                    "halfExtents": [0.64, round(float((s.top - foot) / 2), 3), 0.64],
                    "rotationYXZ": [0.0, 0.0, 0.0],
                }
            )
        changed.append(record)

    if not changed and not soffits:
        return None
    payload = bytearray(data)
    delta = 0
    draws = len(parts)
    for i, drop in remove.items():
        v, ind = concrete[i]
        keep = np.delete(ind, drop, axis=0)
        if not len(keep):
            raise ValueError(f"No remaining concrete in tile {tile}")
        append_geometry(doc, payload, parts[i], v[keep].reshape(-1, 8), origin, scale, add_accessor)
        delta -= len(drop)
    for name, rows in paint.parts.items():
        if not rows:
            continue
        mat = next(j for j, m in enumerate(doc["materials"]) if m["name"] == name)
        if name == "road.separator":
            material = dict(doc["materials"][mat], emissiveFactor=[0.058, 0.055, 0.049])
            mat = len(doc["materials"])
            doc["materials"].append(material)
        part = {"material": mat, "mode": 4, "extras": {MARKER: True}}
        verts = np.concatenate(rows)
        # Use the dominant face plane on vertical concrete. Projecting
        # onto the street would collapse these UVs to a line.
        vertical = np.abs(verts[:, 4]) < 0.6
        verts[vertical, 7] = verts[vertical, 1]
        along_z = vertical & (np.abs(verts[:, 3]) > np.abs(verts[:, 5]))
        verts[along_z, 6] = verts[along_z, 2]
        verts[:, PLAN] = np.clip(verts[:, PLAN], 0.0, size)
        append_geometry(doc, payload, part, verts, origin, scale, add_accessor)
        parts.append(part)
        delta += len(rows)
    report = {"supports": changed, "soffits": len(soffits)}
    doc.setdefault("extras", {})[MARKER] = report
    write_glb(path, doc, compact_views(doc, payload))
    report["samples"] = np.round(soffits, 2).tolist()
    report.update(delta=delta, draws=len(parts) - draws)
    return report


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    reports = {}
    for tile, spec in indexed.items():
        report = repair(
            output / spec["mesh"],
            tile,
            packets[tile],
            size,
            step,
            osm_dir,
            project,
            add_accessor,
            write_glb,
        )
        if report:
            reports[tile] = report
            spec["triangles"] += report["delta"]
            spec["draws"] += report["draws"]
            spec["peakCellTriangles"] += max(0, report["delta"])
    return reports


def clear_lane_fragments(output, indexed, packets, size, add_accessor, write_glb):
    """Retire the original disconnected mesh pieces left inside traffic.

    Some clipped shafts have just a footing and a suspended upper half. Check
    both geometry and active paths. Never remove a collider-backed support.
    """
    changes = {}
    for tile, spec in indexed.items():
        path = output / spec["mesh"]
        doc, raw = read_glb(path)
        key = "retiredLaneShafts"
        materials = [m["name"] for m in doc["materials"]]
        if key in doc.get("extras", {}) or not set(materials) & (DECKS | {"bridge.footdeck"}):
            continue
        lanes = TravelPaths(packets[tile]["lanes"])
        bodies = [np.array(b["localCenter"])[PLAN] for b in packets[tile]["physics"] if b["kind"] == "pier"]
        node = doc["nodes"][0]
        origin, scale = map(np.asarray, (node["translation"], node["scale"]))
        parts = doc["meshes"][node["mesh"]]["primitives"]
        data = bytearray(raw)
        decks, asphalt = SurfaceIndex(), SurfaceIndex()
        read_surfaces(
            path,
            np.zeros(3),
            {"bridge.deck": decks, "bridge.footdeck": decks, **dict.fromkeys(PAVEMENT, asphalt)},
        )
        decks.finalize()
        asphalt.finalize()
        batches = []
        bad = []
        for part in parts:
            name = materials[part["material"]]
            if name not in ("road.separator", "road.curb"):
                continue
            v, ind = mesh_arrays(doc, raw, part, scale, origin)
            groups, lo, hi, span, inside = pieces(v, ind, ([0.0, 0.0], [size, size]))
            centers = np.full((len(lo), 2), np.inf)
            centers[inside] = (lo[inside] + hi[inside])[:, PLAN] * 0.5
            batches.append((part, name, v, ind, groups, centers, span))
            if name != "road.separator":
                continue
            compact = inside & (span[:, 1] > 1.45) & (span[:, 1] < 13.0)
            compact &= ((span[:, PLAN] > 0.48) & (span[:, PLAN] < 1.9)).all(axis=1)
            for i in np.flatnonzero(compact):
                q = centers[i]
                if not lanes.near(q, lo[i, 1] - 0.1, hi[i, 1], 1.53, grade_tolerance=1.8).size:
                    continue
                if not any(-0.4 < h - hi[i, 1] < 2.5 for h in decks.heights(q)):
                    continue
                if not any(-0.6 < lo[i, 1] - h < 2.1 for h in asphalt.heights(q)):
                    continue
                if any(np.linalg.norm(q - c) < 0.95 for c in bodies):
                    continue
                bad.append(q)
        if not bad:
            continue
        for part, name, v, ind, groups, centers, span in batches:
            close = np.min([np.linalg.norm(centers - p, axis=1) for p in bad], axis=0) < 0.026
            if name == "road.curb":
                close &= (span[:, 1] > 0.22) & (span[:, 1] < 1.2) & (span[:, PLAN].max(axis=1) < 8.0)
            else:
                close &= (span[:, PLAN].max(axis=1) < 1.9) & (span[:, 1] < 13.0)
            drop = close[groups]
            if not drop.any():
                continue
            if drop.all():
                parts.remove(part)
            else:
                append_geometry(doc, data, part, v[ind[~drop]].reshape(-1, 8), origin, scale, add_accessor)
            spec["triangles"] -= int(drop.sum())
        spec["draws"] = len(parts)
        changes[tile] = doc.setdefault("extras", {})[key] = np.round(bad, 3).tolist()
        write_glb(path, doc, compact_views(doc, data))
    return changes
