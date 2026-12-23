"""Remove the second, painted footprint under mapped elevated roadways."""

import re
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh

from intersection_surfaces import compact_views, driven_lane_paths, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import PLAN, tags
from roadside_fixtures import read_glb
from route_grade import ground_at
from tunnel_calle26 import cut_faces

TILE = "-4_5"
MARKER = "elevatedRoadFootprints"
SURFACES = ("bridge.deck", "bridge.deck.asphalt", "bridge.deck.busway")
NQS = {"77326621", "77326622"}
BUS = {"312175153", "77326617"}
PAINT = {"road.marking", "road.paint.white", "road.paint.yellow"}


def lane_masks(packet, osm, grade, project, offset, city=False):
    """Match the elevated portions to OSM and protect the full width of lower lanes."""
    root = ET.parse(osm)
    ways = {way.get("id"): tags(way) for way in root.findall("way")}
    trunk, bus, ground = [], [], []
    nodes = {n.get("id"): n for n in root.findall("node")}
    for way in root.findall("way"):
        info = ways[way.get("id")]
        if "crossing" not in (info.get("footway"), info.get("cycleway"), info.get("highway")):
            continue
        coords = []
        for ref in way.findall("nd"):
            node = nodes.get(ref.get("ref"))
            if node is not None:
                coords.append(project((float(node.get("lon")), float(node.get("lat")))) - offset)
        if len(coords) > 1:
            ground.append(sh.LineString(coords).buffer(2.4, quad_segs=4))
    for lane in driven_lane_paths(packet["lanes"]):
        match = re.search(r"-way-(\d+)-", lane["id"])
        key = match[1] if match else None
        info = ways.get(key, {})
        coords = np.array(lane["localCenterline"])
        levels = coords[:, 1] - np.array([grade(*q) for q in coords[:, PLAN]])
        for i, (a, b) in enumerate(zip(coords, coords[1:])):
            segment = sh.LineString([a[PLAN], b[PLAN]])
            level = min(levels[i : i + 2])
            if level < 2.8:
                # A single traffic path can represent a multi-lane one-way road.
                count = info.get("lanes", "2")
                width = max(3.8, 1.8 * (int(count) if count.isdigit() else 2) + 0.6)
                ground.append(segment.buffer(width, quad_segs=4))
            elif info.get("bridge") == "yes":
                if city:
                    count = info.get("lanes", "2")
                    width = max(2.35, (int(count) if count.isdigit() else 2) * 1.8 + 0.65)
                    (bus if lane["kind"] == "bus-lane" else trunk).append(segment.buffer(width, quad_segs=4))
                elif key in NQS:
                    trunk.append(segment.buffer(8.0, quad_segs=4))
                if not city and key in BUS:
                    bus.append(segment.buffer(2.7, quad_segs=4))
    return sh.union_all(trunk), sh.union_all(bus), sh.union_all(ground)


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    results = {}
    for tile in indexed:
        results.update(
            trim(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb, tile)
        )
    return results


def trim(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb, tile):
    # The independent Caracas underpass pass edits both surface levels.
    if tile not in indexed or tile == "1_3":
        return {}
    spec = indexed[tile]
    path = output / spec["mesh"]
    doc, data = read_glb(path)
    if tile != TILE and "vehicularBridgeReview" not in doc.get("extras", {}):
        return {}
    if MARKER in doc.get("extras", {}):
        return {}
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    offset = np.array([int(n) for n in tile.split("_")]) * size

    def grade(x, z):
        return ground_at(packets, size, step, *(offset + np.clip([x, z], 0.01, size - 0.01)))

    trunk, bus, protect = lane_masks(
        packets[tile], osm_dir / f"candelaria_{tile}.osm", grade, project, offset, city=tile != TILE
    )
    if trunk.is_empty and bus.is_empty:
        return {}
    # Intersect with measured bridge tops and underlying DEM pavement. Never
    # cut a hole above a canal, a tunnel mouth or an unmodelled surface.
    layers = {"bridge.deck": [], "ground.pavement": []}
    source = {}
    for i, part in enumerate(parts):
        m = doc["materials"][part["material"]]["name"]
        if m in SURFACES:
            m = "bridge.deck"
        if m not in layers and m not in PAINT | {
            "road.asphalt",
            "road.trunk",
            "road.busway.asphalt",
            "road.busway",
            "road.separator",
        }:
            continue
        v, ind = mesh_arrays(doc, data, part, scale, origin)
        faces = v[ind]
        if m not in layers:
            source[i] = m, faces
            continue
        p = faces[:, :, :3]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        p = p[normal[:, 1] > 0.8 * np.linalg.norm(normal, axis=1)]
        if m == "bridge.deck":
            if not len(p):
                continue
            p = p[[y - grade(x, z) > 3.0 for x, y, z in p.mean(axis=1)]]
        layers[m].extend(sh.polygons(p[:, :, PLAN]))
    deck = sh.union_all(layers["bridge.deck"])
    base = sh.union_all(layers["ground.pavement"])
    # Leave an extra two centimetres at protected boundaries for the
    # position quantisation in packed meshes.
    mask = deck.intersection(base).difference(protect.buffer(0.02, quad_segs=3))
    masks = {"road.trunk": mask.intersection(trunk), "road.busway.asphalt": mask.intersection(bus)}
    masks["road.busway"] = masks["road.busway.asphalt"]
    masks["road.asphalt"] = masks["road.trunk"] if tile != TILE else sh.Polygon()
    paint = masks["road.trunk"].union(masks["road.busway.asphalt"])
    if paint.is_empty:
        return {}
    payload = bytearray(data)
    delta = 0
    discard = []
    removed = {}
    for i, (name, faces) in source.items():
        area = masks.get(name, paint)
        if area.is_empty:
            continue
        if name == "road.separator":
            if parts[i].get("extras", {}).get("vehicularBridgeReview"):
                # The flared base of a replacement pier includes a low ring.
                # Removing just that ring separates the shaft from its footing.
                continue
            # Remove only low dividers entirely inside the duplicate surface.
            # The same material is used for piers, beams and elevated edges.
            q = faces[:, :, PLAN]
            inside = sh.contains_xy(area, q[:, :, 0], q[:, :, 1]).all(axis=1)
            ids = np.flatnonzero(inside)
            if not len(ids):
                continue
            # All three vertices can lie inside a concave mask while
            # an edge crosses a protected lane. Require the whole face.
            ids = ids[sh.covers(area, sh.convex_hull(sh.polygons(q[ids])))]
            h = np.array([grade(x, z) for x, z in q[ids].reshape(-1, 2)]).reshape(-1, 3)
            rel = faces[ids, :, 1] - h
            drop = ids[((rel > -0.04) & (rel < 0.36)).all(axis=1)]
            if not len(drop):
                continue
            kept = np.delete(faces, drop, axis=0)
        else:
            kept = cut_faces(faces, area, np.zeros(2), grade)
        if kept is None:
            continue

        def footprint(rows):
            return sh.area(sh.polygons(rows[:, :, PLAN])).sum()

        removed[name] = removed.get(name, 0.0) + float(footprint(faces) - footprint(kept))
        delta += len(kept) - len(faces)
        if len(kept):
            append_geometry(doc, payload, parts[i], kept.reshape(-1, 8), origin, scale, add_accessor)
        else:
            discard.append(i)
    if not removed or sum(removed.values()) < 12.0:
        return {}
    for i in reversed(discard):
        del parts[i]
    report = {"delta": delta, "draws": -len(discard), "removedSqM": removed}
    doc.setdefault("extras", {})[MARKER] = report
    write_glb(path, doc, compact_views(doc, payload))
    spec["triangles"] += delta
    spec["peakCellTriangles"] += max(delta, 0)
    spec["draws"] -= len(discard)
    return {tile: report}
