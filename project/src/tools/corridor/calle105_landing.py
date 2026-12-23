"""Regrade the mapped Calle 105 footbridge return to its sidewalk endpoint."""

import xml.etree.ElementTree as ET
import numpy as np
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from regulatory_signage import Paint, PLAN
from roadside_fixtures import read_glb
from route_grade import ground_at

TILE = "3_-10"
MARKER = "calle105Return"


def split_hinge(faces, end, axis, hinge):
    """Split the two deck sides at a common station, keeping the turn level."""
    local = faces[:, :, PLAN] - end
    distance = local @ axis + hinge
    split = (distance.min(axis=1) < -0.001) & (distance.max(axis=1) > 0.001)
    if not split.any():
        return faces
    extra = []
    for f, levels in zip(faces[split], distance[split]):
        for sign in (-1, 1):
            ring = []
            for j in range(3):
                if levels[j] * levels[j - 1] < 0:
                    t = levels[j - 1] / (levels[j - 1] - levels[j])
                    ring.append(f[j - 1] + t * (f[j] - f[j - 1]))
                if levels[j] * sign >= 0:
                    ring.append(f[j])
            for k in range(1, len(ring) - 1):
                extra.append([ring[0], ring[k], ring[k + 1]])
    return np.concatenate([faces[~split], extra])


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if TILE not in indexed:
        return {}
    spec = indexed[TILE]
    path = output / spec["mesh"]
    doc, data = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return {}
    root = ET.parse(osm_dir / f"candelaria_{TILE}.osm")
    route = root.find("way[@id='472035314']")
    link = root.find("way[@id='545993439']")
    if route is None or link is None:
        return {}
    refs = [n.get("ref") for n in route.findall("nd")]
    if refs[0] not in {n.get("ref") for n in link.findall("nd")}:
        return {}
    offset = np.array([3, -10]) * size

    def coord(ref):
        n = root.find(f"node[@id='{ref}']")
        return project((float(n.get("lon")), float(n.get("lat")))) - offset

    end, turn = map(coord, refs[:2])
    length = np.linalg.norm(end - turn)
    axis = (end - turn) / length
    lateral = axis[::-1] * [-1, 1]
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    payload = bytearray(data)
    delta = 0
    discard = []
    paint = Paint()
    deck = "bridge.footdeck"
    concrete = "road.separator"
    steel = "station.steel"
    # Match the existing raised sidewalk. The old 14 m tail projected
    # beyond the OSM endpoint into both lanes of Avenida Carrera 45.
    grade = ground_at(packets, size, step, *(end + offset))
    landing = grade + 0.18
    deck_part = next(p for p in parts if doc["materials"][p["material"]]["name"] == deck)
    v, ind = mesh_arrays(doc, data, deck_part, scale, origin)
    q = v[ind, :3]
    centre = q.mean(axis=1)
    nearby = np.abs((centre[:, PLAN] - end) @ lateral) < 1.8
    tail = nearby & (((centre[:, PLAN] - end) @ axis) > 0) & (((centre[:, PLAN] - end) @ axis) < 14.1)
    if tail.sum() != 12:
        return {}
    drop = float(q[tail, :, 1].max() - landing)
    if not 5.0 < drop < 5.6:
        return {}
    hinge = length - 1.74
    for i, part in enumerate(parts):
        m = doc["materials"][part["material"]]["name"]
        if m not in {deck, concrete, steel, "station.yellow", "road.curb"}:
            continue
        v, ind = mesh_arrays(doc, data, part, scale, origin)
        f = v[ind].copy()
        original = len(f)
        if m in (steel, deck, "station.yellow", "road.curb"):
            plan = f[:, :, PLAN] - end
            band = (np.abs(plan @ lateral).max(axis=1) < 1.84) & (f[:, :, 1].min(axis=1) > 0.5)
            if band.any():
                f = np.concatenate([f[~band], split_hinge(f[band], end, axis, hinge)])
        rel = f[:, :, PLAN] - end
        x = rel @ axis
        side = rel @ lateral
        within = (
            (np.max(np.abs(side), axis=1) < 1.84) & (x.min(axis=1) > -length - 1.82) & (x.max(axis=1) < 14.1)
        )
        remove = within & (x.mean(axis=1) > 0.15)
        if m == "road.curb":
            remove[:] = False
        if m == concrete:
            # Remove the old pier under the new walking surface too.
            remove = within & (x.min(axis=1) > -0.46)
        use = within & ~remove & (x.mean(axis=1) < 0.15)
        if m != "bridge.footdeck":
            use &= f[:, :, 1].max(axis=1) > 0.6
        if not (use | remove).any():
            continue
        # The mitred corner is fixed. Keep the two nearby upward flights
        # level, lower the return, and keep the columns seated on the DEM.
        fraction = np.clip(1 + x[use] / hinge, 0.0, 1.0)
        lower = np.where(f[use, :, 1] > -0.2, drop * fraction, 0.0)
        f[use, :, 1] -= lower
        changed = f[use, :, :3]
        normal = np.cross(changed[:, 1] - changed[:, 0], changed[:, 2] - changed[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-10)
        normal *= np.where(np.sum(normal * f[use, 0, 3:6], axis=1) < 0, -1.0, 1.0)[:, None]
        f[use, :, 3:6] = normal[:, None, :]
        if m == deck:
            for face in changed:
                paint.triangle(concrete, *(face[::-1] - [0, 0.34, 0]))
        kept = f[~remove]
        delta += len(kept) - original
        if len(kept):
            append_geometry(doc, payload, part, kept.reshape(-1, 8), origin, scale, add_accessor)
        else:
            discard.append(i)

    # Short level threshold joining the mapped sidewalk. Leave the
    # cycleway clear and preserve the original steel lattice and railing.
    def point(t, s, h):
        p = end + axis * t + lateral * s
        return np.array([p[0], h, p[1]])

    a, b, c, e = (point(t, s, landing) for t, s in ((0, -1.65), (0, 1.65), (1.6, 1.65), (1.6, -1.65)))
    paint.quad(deck, a, b, c, e)
    for u, v in ((b, c), (c, e), (e, a)):
        paint.quad(concrete, v, u, u - [0, 0.24, 0], v - [0, 0.24, 0])
    for i in reversed(discard):
        del parts[i]
    for m, rows in paint.parts.items():
        mat = next(j for j, v in enumerate(doc["materials"]) if v["name"] == m)
        part = {"material": mat, "mode": 4, "extras": {MARKER: True}}
        append_geometry(doc, payload, part, np.concatenate(rows), origin, scale, add_accessor)
        parts.append(part)
        delta += len(rows)
    report = {"delta": delta, "draws": len(paint.parts) - len(discard), "drop": drop}
    doc.setdefault("extras", {})[MARKER] = report
    write_glb(path, doc, compact_views(doc, payload))
    spec["triangles"] += delta
    spec["draws"] += report["draws"]
    spec["peakCellTriangles"] += max(delta, 0)
    return {TILE: report}
