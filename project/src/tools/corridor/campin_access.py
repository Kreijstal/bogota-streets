"""Rejoin the El Campín station entrance to its surveyed footbridge switchback."""

from collections import defaultdict
import math
import numpy as np

import footbridge_review as walk
from footbridge_landings import add_deck, add_pier, deck_strip, xyz
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from nqs_tunnels import surveyed_paths
from regulatory_signage import Paint, unit
from roadside_fixtures import read_glb, read_surfaces, SurfaceIndex
from route_grade import ground_at
from station_grades import fit_station_grades, PLATFORM_ABOVE_GROUND

TILE = "0_-2"
RAMP, STATION, CORRIDOR = "1007143140", "1007143139", "1396475615"
MARKER = "campinPlatformAccess"
UP = np.array([0.0, 1.0, 0.0])


def fit_platform(packet, offset, corridor, ground, size, step):
    # This wagon has no street-level fare ramp. Its two ends are the
    # covered passage and the bridge entrance, with no seven-metre offset.
    start, end = np.array(corridor.coords)[[0, -1]]
    length = np.linalg.norm(end - start)
    yaw = math.atan2(*(end - start))
    item = next(k for k in packet["placements"] if k["id"] == f"station-{TILE}-w{STATION}")
    y = ground(start) + PLATFORM_ABOVE_GROUND
    item.update(localPosition=xyz(start - offset, y).round(5).tolist(), yaw=yaw)
    item["parameters"].update(len=length, endWall=False)
    sample = dict(ground=packet["ground"], placements=[item])
    fit_station_grades({TILE: sample}, size, step, (0, 0, 0, 0))
    profile = np.array(item["parameters"]["grade"])
    height = lambda s: float(y + np.interp(s, *profile.T))
    collider = next(k for k in packet["physics"] if k["feature"] == item["id"])
    collider.update(
        localCenter=xyz((start + end) * 0.5 - offset, height(length * 0.5) - 0.45).round(5).tolist(),
        halfExtents=[2.45, 0.45, length / 2],
        rotationYXZ=[0.0, yaw, 0.0],
    )
    return height(length)


def railing(paint, p, q):
    """Curb, crossed steel infill, vertical posts and two yellow tubular rails."""
    axis = unit(q - p)
    side = unit(np.cross(axis, UP))

    def tube(a, b, r, material):
        d = unit(b - a)
        n = np.cross(d, side)
        ring = [r * (math.cos(t) * side + math.sin(t) * n) for t in np.arange(6) * math.pi / 3]
        for x, y in zip(ring, ring[1:] + ring[:1]):
            paint.quad(material, a + x, a + y, b + y, b + x)

    def panel(*quad):
        paint.quad("station.steel", *quad)
        paint.quad("station.steel", *reversed(quad))

    panel(p - UP * 0.18, q - UP * 0.18, q + UP * 0.11, p + UP * 0.11)
    for a, b in [(p, q), (q, p)]:
        panel(a + UP * 0.18, b + UP * 0.78, b + UP * 0.82, a + UP * 0.22)
    tube(p, p + 1.07 * UP, 0.042, "station.steel")
    for rise, radius in ((0.86, 0.029), (1.08, 0.044)):
        tube(p + UP * rise, q + UP * rise, radius, "station.yellow")


def make_access(path, origin, top, floor, ground):
    # The return flight crosses BELOW the east-west span. Only the first
    # node is a deck-level junction. The two middle nodes form a flat turn.
    a, b, c, d, e = path
    turn = np.linalg.norm(b - a)
    back = np.linalg.norm(d - c) + np.linalg.norm(e - d)
    slope = (top - floor) / (turn + back - 4.0)
    if not 0 < slope < 0.08:
        raise ValueError("Check El Campín ramp levels")
    landing = top - slope * (turn - 2)
    paint = Paint()
    # Square both flights up against a single landing. Keep the two
    # parallel railings on opposite sides of the gap through the turn.
    half = 0.92
    axis = unit(b - a)
    cross = unit(c - b)
    pivot = 0.5 * (b + c)
    l, r = pivot - cross * (half + np.linalg.norm(c - b) / 2), pivot + cross * (
        half + np.linalg.norm(c - b) / 2
    )

    def local(p, y):
        return xyz(p - origin, y)

    def span(p, q, ya, yb):
        count = math.ceil(np.linalg.norm(q - p) / 1.9)
        ts = np.linspace(0, 1, count + 1)
        return p + (q - p) * ts[:, None], ya + (yb - ya) * ts

    first, levels = span(a + axis * 1.65, b, top, landing)
    lower = landing - (landing - floor) * np.linalg.norm(d - c) / (back - 1.6)
    ret, rl = span(c, d, landing, lower)
    tail, tl = span(d, e, lower, floor)
    for i, (points, heights) in enumerate(
        ((first, levels), (np.vstack((ret, tail[1:])), np.r_[rl, tl[1:]]))
    ):
        sections = deck_strip(points - origin, heights, np.full(len(points), half))
        if i == 0:
            # Join the inside faces of the two remaining crosswalk posts.
            # The main deck is wider than this flight. Guard the shoulders
            # between its last complete panels and the narrower ramp.
            edge = a[1] + 1.65
            for point, dx in zip(sections[0], (-1.87, 1.80)):
                point[2] = edge - origin[1]
                railing(paint, local([a[0] + dx, edge - 0.05], top), point)
            sections[-1] = [local(l, landing), local(b + cross * half, landing)]
        else:
            sections[0] = [local(r, landing), local(c - cross * half, landing)]
            # Return the two handrails to the door columns. No exposed
            # platform lip beside the narrower ramp entrance.
            for point in sections[-1]:
                across = unit(point - local(e, floor))
                railing(paint, point, local(e, floor) + across * 2.35)
        add_deck(paint, sections)
        for j, (f, g) in enumerate(zip(sections, sections[1:])):
            for p, q in zip(f, g):
                railing(paint, p, q)
            if j in (5, 11, 18, 24) and heights[j] - ground(points[j]) > 0.65:
                add_pier(paint, points[j] - origin, ground(points[j]) - 0.10, heights[j] - 0.17)
    near = np.array([local(l, landing), local(r, landing)])
    far = near + xyz(axis * 2.0, 0)
    add_deck(paint, [near, far])
    for p, q in [
        (near[0], far[0]),
        (far[0], far[1]),
        (far[1], near[1]),
        (local(b + cross * half, landing), local(c - cross * half, landing)),
    ]:
        railing(paint, p, q)
    add_pier(paint, pivot + axis - origin, ground(pivot + axis) - 0.1, landing - 0.16)
    return paint, slope


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if TILE not in packets:
        return
    spec, packet = indexed[TILE], packets[TILE]
    mesh = output / spec["mesh"]
    doc, raw = read_glb(mesh)
    if MARKER in doc.get("extras", {}):
        return
    offset = np.array([0.0, -2.0 * size])
    ground = lambda p: ground_at(packets, size, step, *p)
    corridor = surveyed_paths(osm_dir / f"candelaria_{TILE}.osm", {CORRIDOR}, project)[CORRIDOR]
    nodes, ways = walk.survey(osm_dir, project, [((TILE,), (RAMP,))])
    line = np.array([nodes[n] for n in ways[RAMP][0]])
    if np.linalg.norm(line[-1] - corridor.coords[-1]) > 0.03:
        raise ValueError("Station entrance node changed")
    floor = fit_platform(packet, offset, corridor, ground, size, step)
    deck = SurfaceIndex()
    read_surfaces(mesh, xyz(offset, 0), {"bridge.footdeck": deck})
    deck.finalize()
    top = min(deck.heights(line[0] + [0.0, 1.62]))
    new, slope = make_access(line, offset, top, floor, ground)
    builder = walk.source_module("build_candelaria_tiles")
    old = walk.original(builder, (RAMP,), nodes, ways, offset)
    cells = defaultdict(builder.MeshBuilder)
    ends = []
    for a, b in ((line[0], line[1]), (line[-1], line[-2])):
        axis = unit(a - b)
        ends.append((a, axis))
        builder.add_sloped_bridge_ramp(
            cells,
            a - offset,
            a - offset + 14 * axis,
            1.65,
            5.6 + builder.stable_hash("bj_fb_" + RAMP) * 0.03,
            0.34,
            footbridge=True,
        )
    for name, faces in walk.faces(cells).items():
        old[name] = np.concatenate([old[name], faces])
    old["road.separator"] = np.concatenate([old["road.separator"], old["station.steel"]])
    node = doc["nodes"][0]
    origin, scale = map(np.asarray, (node["translation"], node["scale"]))
    parts = doc["meshes"][node["mesh"]]["primitives"]
    materials = {m["name"]: i for i, m in enumerate(doc["materials"])}
    data = bytearray(raw)
    draws = len(parts)
    delta = 0
    for part in list(parts):
        name = doc["materials"][part["material"]]["name"]
        if name not in old:
            continue
        v, ix = mesh_arrays(doc, raw, part, scale, origin)
        faces = v[ix]
        cut = walk.matches(faces, old[name], offset, ground)
        if name == "road.separator":
            cut |= walk.clipped_soffits(faces, ends, offset, ground)
        # Open the railing only on the approach side of the main span.
        if name in ("station.steel", "station.yellow", "road.curb"):
            x, y, z = faces[:, :, :3].mean(axis=1).T
            opening = (abs(z + offset[1] + 843.84) < 0.25) & (x > 53.9) & (x < 57.55)
            cut |= opening & (y > top - 0.04)
            # Trim the solid fascia to deck height across the entrance.
            apron = (
                opening & (faces[:, :, 1].min(axis=1) < top - 0.2) & (faces[:, :, 1].max(axis=1) > top)
            )
            faces[apron, :, 1] = np.minimum(faces[apron, :, 1], top - 0.01)
        if not cut.any():
            continue
        delta -= int(cut.sum())
        if cut.all():
            parts.remove(part)
        else:
            append_geometry(doc, data, part, faces[~cut].reshape(-1, 8), origin, scale, add_accessor)
    for name, faces in new.parts.items():
        part = dict(material=materials[name], mode=4, extras={MARKER: True})
        append_geometry(doc, data, part, np.concatenate(faces), origin, scale, add_accessor)
        parts.append(part)
        delta += len(faces)
    doc.setdefault("extras", {})[MARKER] = dict(
        ways=[RAMP, CORRIDOR, STATION], top=top, floor=floor, slope=slope
    )
    write_glb(mesh, doc, compact_views(doc, data))
    spec["triangles"] += delta
    spec["draws"] += len(parts) - draws
    spec["peakCellTriangles"] += max(0, delta)
