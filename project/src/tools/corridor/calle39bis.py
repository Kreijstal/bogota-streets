"""Restore the mapped residential blocks east of the NQS at Calle 39 Bis A.

OSM provides the street network. UAECD building sections supply actual setbacks,
courtyards and floor counts where the source OSM block is only landuse=residential.
"""

from collections import defaultdict
import json

import numpy as np
import shapely as sh
from shapely.affinity import translate

from collision_footprints import compact_parts, convex_outline
from footbridge_review import source_module
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from nqs_tunnels import surveyed_paths
from regulatory_signage import Paint, PLAN, unit
from roadside_fixtures import read_glb, read_surfaces, SurfaceIndex, fit_corridor
from route_grade import ground_at
from tunnel_calle26 import cut_faces, triangles, xyz

TILE = "-1_1"
MARKER = "calle39Bis"
WALLS = ("building.house", "building.brick", "building.concrete")
ROOF = "building.roof"
STONE = "road.curb"
ORIGIN = np.array([-640.0, 640.0])


def shapes(geometry, min_area=0.06):
    for p in sh.get_parts(geometry):
        if p.geom_type == "Polygon" and p.area > min_area:
            yield sh.orient_polygons(p, exterior_cw=True)


def planar(rings):
    outline, *holes = [np.asarray(r).reshape(-1, 2) / 100 for r in rings]
    return sh.make_valid(sh.Polygon(outline, holes))


def cap(paint, shape, height, material):
    for tri in triangles(shape):
        if sh.is_ccw(sh.LinearRing(tri)):
            tri = tri[::-1]
        paint.triangle(material, *(xyz(p, height) for p in tri))


def wall(paint, material, a, b, low, high, u, base):
    d = b - a
    length = np.linalg.norm(d)
    if length < 0.005 or high <= low:
        return
    normal = np.array([-d[1], 0.0, d[0]]) / length
    points = [xyz(a, low), xyz(b, low), xyz(b, high), xyz(a, high)]
    # FAC textures have one 3.2 m row per storey. Keep their doors at the street.
    uv = [(u, base - low), (u + length, base - low), (u + length, base - high), (u, base - high)]
    vertices = np.column_stack((points, np.tile(normal, (4, 1)), uv))
    paint.parts[material].extend(vertices[[[0, 1, 2], [0, 2, 3]]])


def perimeter(paint, poly, material, low, high, base, phase=0.0):
    for ring in [poly.exterior, *poly.interiors]:
        points = np.asarray(ring.coords)
        for a, b in zip(points, points[1:]):
            wall(paint, material, a, b, low, high, phase, base)
            phase += np.linalg.norm(b - a)


def roof_detail(paint, roof, y, seed):
    # Reuse the corridor's concrete stair enclosure and ribbed black tank.
    # Require the entire base to fit the surveyed upper roof section.
    center = sh.point_on_surface(roof)
    x, z = center.x, center.y
    if roof.boundary.distance(center) < 2:
        return
    if seed % 3:
        stair = sh.orient_polygons(sh.box(x - 1.1, z - 0.97, x + 1.1, z + 0.97), exterior_cw=True)
        perimeter(paint, stair, STONE, y, y + 2.2, y)
        cap(paint, stair, y + 2.2, ROOF)
        y += 2.2
    if seed % 5:
        for bottom, top, radius in [(0, 0.1, 0.61), (0.1, 1, 0.56), (1, 1.09, 0.6), (1.09, 1.17, 0.46)]:
            drum = center.buffer(radius, quad_segs=3)
            perimeter(paint, drum, "station.floor", y + bottom, y + top, y)
            cap(paint, drum, y + top, "station.floor")


def collider(parcel, lot, floor, top):
    local = translate(parcel, -ORIGIN[0], -ORIGIN[1])
    parts = []
    for tri in triangles(local):
        piece = convex_outline([tuple(p) for p in tri.round(3)])
        if piece:
            parts.append(piece)
    x0, z0, x1, z1 = local.bounds
    return dict(
        id=f"col-{TILE}-uaecd-{lot}",
        feature=f"uaecd-{lot}",
        kind="building",
        localCenter=[(x0 + x1) / 2, (floor + top) / 2, (z0 + z1) / 2],
        halfExtents=[(x1 - x0) / 2, (top - floor) / 2, (z1 - z0) / 2],
        rotationYXZ=[0.0, 0.0, 0.0],
        footprintParts=compact_parts(parts),
    )


def build_lot(paint, lot, rows, ground, keepout):
    floors = defaultdict(list)
    for count, overhang, rings in rows:
        if not overhang:
            floors[count].append(planar(rings))
    sections = {n: sh.union_all(polys, grid_size=0.01).difference(keepout) for n, polys in floors.items()}
    site = sh.union_all(list(sections.values()), grid_size=0.01)
    site = sh.set_precision(site.simplify(0.035), 0.01)
    if not site.area:
        raise ValueError(f"No clear footprint for {lot}")
    heights = [ground(p) for p in sh.get_coordinates(site)]
    base = float(np.median(heights)) + 0.05
    bottom = min(heights) - 2.2
    seed = int(lot) * 2654435761 % 4294967296
    material = WALLS[(seed % 5) // 2] if max(floors) >= 4 else WALLS[seed % 2]
    phase = (seed % 4) * 3.2
    # Draw slabs from high to low, excluding covered parts of shared roofs.
    covered = sh.Polygon()
    for n in sorted(sections, reverse=True):
        tier = sections[n].difference(covered).simplify(0.035)
        covered = covered.union(sections[n])
        for poly in shapes(tier):
            top = base + 3.2 * n
            # A sloping sidewalk exposes the foundation at one end. Never
            # repeat the top row of the facade below an entrance.
            perimeter(paint, poly, STONE, bottom, base, base)
            perimeter(paint, poly, material, base, base + 3.2, base, phase)
            for k in range(1, n):
                low = base + k * 3.2
                perimeter(paint, poly, material, low, low + 3.2, low - 3.2, phase)
            cap(paint, poly, top, ROOF)
            if poly.area < 15:
                continue
            # A raised coping follows the entire parapet including light wells.
            ridge = poly.difference(poly.buffer(-0.14, join_style="mitre"))
            for part in shapes(ridge):
                perimeter(paint, part, STONE, top, top + 0.19, top)
                cap(paint, part, top + 0.19, STONE)
            if n == max(sections) and n >= 2 and poly.area > 55:
                roof_detail(paint, poly, top, seed)
    return collider(site, lot, bottom, base + 3.2 * max(sections) + 0.19)


def road_clearance(path):
    road = SurfaceIndex()
    read_surfaces(
        path,
        np.array([ORIGIN[0], 0.0, ORIGIN[1]]),
        dict.fromkeys(("road.trunk", "road.asphalt", "road.busway"), road),
    )
    road.finalize()
    faces = road.nearby([-62, 985], 128)[:, :, PLAN]
    union = sh.union_all(sh.polygons(faces), grid_size=0.005)
    return union.buffer(0.7, join_style="mitre").simplify(0.02)


def retire_old_shells(doc, raw, data, parts, scale, origin, add_accessor):
    # Three isolated OSM shells (531840370, 531829831, 531829832) were present
    # without physics. Replace only those walls and their pitched tile roofs.
    removed = 0
    for part in parts:
        name = doc["materials"][part["material"]]["name"]
        if name not in (*WALLS, "ground.brickPavers"):
            continue
        coords, ix = mesh_arrays(doc, raw, part, scale, origin)
        xyzs = coords[ix, :3].mean(axis=1)
        x, y, z = (xyzs + [-640.0, 0.0, 640.0]).T
        old = (x > -129) & (x < -10) & (z > 1021) & (z < 1087)
        if name == "ground.brickPavers":
            old &= y > 16.0
        if not old.any():
            continue
        indices = np.ascontiguousarray(ix[~old].ravel())
        component = doc["accessors"][part["indices"]]["componentType"]
        part["indices"] = add_accessor(doc, data, indices, component, len(indices), "SCALAR", 34963)
        removed += int(old.sum())
    return removed


def turning_circle(osm, project, ground, paint, doc, raw, data, parts, scale, origin, add_accessor):
    # OSM turning_circle 983032491 is the common end of the residential
    # street and footway. Size the unmeasured bulb to the existing two lanes.
    paths = surveyed_paths(osm, {"24350862", "553430712"}, project)
    a, b = np.array(paths["24350862"].coords)
    if not np.allclose(a, paths["553430712"].coords[-1]):
        raise ValueError("Check the Calle 39 Bis A turning circle and pedestrian connection")
    axis = unit(b - a)
    left = np.array([-axis[1], axis[0]])
    center = sh.Point(a)
    join = sh.LineString([a, a + axis * 16]).buffer(3.1, cap_style="flat")
    road = center.buffer(6.2, quad_segs=12).union(join)
    road = road.buffer(2.4).buffer(-2.4).simplify(0.015)
    curb = road.buffer(0.32)
    walk = curb.buffer(2.2)
    clip = sh.Polygon([a + axis * s + left * t for s, t in ((-10, -10), (11, -10), (11, 10), (-10, 10))])
    footprint = walk.intersection(clip)
    delta = 0
    for part in parts:
        name = doc["materials"][part["material"]]["name"]
        if name not in {"road.asphalt", "road.curb", "ground.sidewalk", "ground.grass"}:
            continue
        verts, ix = mesh_arrays(doc, raw, part, scale, origin)
        patch = cut_faces(verts[ix], footprint.buffer(0.006), ORIGIN)
        if patch is not None:
            delta += len(patch) - len(ix)
            append_geometry(doc, data, part, patch.reshape(-1, 8), origin, scale, add_accessor)
    for mat, surface, height in [
        ("road.asphalt", road, 0.024),
        (STONE, curb.difference(road), 0.198),
        ("ground.sidewalk", walk.difference(curb), 0.183),
    ]:
        for tri in triangles(surface.intersection(clip), grid=2.5):
            if sh.is_ccw(sh.LinearRing(tri)):
                tri = tri[::-1]
            paint.triangle(mat, *(xyz(p, ground(p) + height) for p in tri))
    for outline, mat in [(road, STONE), (walk, "ground.sidewalk")]:
        for path in sh.get_parts(outline.exterior.intersection(clip)):
            points = np.asarray(path.segmentize(1.5).coords)
            for p, q in zip(points, points[1:]):
                u, v = ground(p), ground(q)
                hi = 0.198 if mat == STONE else 0.183
                if mat == STONE:
                    p, q, u, v = q, p, v, u
                paint.quad(mat, xyz(p, u - 0.15), xyz(q, v - 0.15), xyz(q, v + hi), xyz(p, u + hi))
    return delta, road, walk


def vegetation(root, path, paint, packet, ground, keepout, bulb, walk):
    rows = json.loads((root / "src/prep/in/calle39bis-trees.json").read_bytes())
    crown = source_module("tree_geometry").build_tree_crown
    decks, grass, paving = SurfaceIndex(), SurfaceIndex(), SurfaceIndex()
    read_surfaces(
        path,
        np.array([-640.0, 0.0, 640.0]),
        {
            **dict.fromkeys(("bridge.deck", "bridge.footdeck", "ground.brickPavers"), decks),
            "ground.grass": grass,
            "ground.sidewalk": paving,
        },
    )
    for layer in (decks, grass, paving):
        layer.finalize()
    buildings = sh.union_all(
        [
            sh.Polygon(np.asarray(ring) + ORIGIN)
            for c in packet["physics"]
            if c["kind"] == "building"
            for ring in c.get("footprintParts", [])
        ]
    )
    poles = sh.MultiPoint(
        [
            np.array(row["localPosition"])[PLAN] + ORIGIN
            for row in packet["placements"]
            if row["asset"] == "utility.pole"
        ]
    )
    clear = sh.union_all([keepout, bulb.buffer(0.6), sh.box(-1, 865, 5, 1100)])
    planted = []
    for key, x, z, h, species in sorted(rows, key=lambda row: -row[3]):
        p = np.array([x, z])
        point = sh.Point(p)
        if h < 0.4 or x < -133 or z < 881 or z > 1084:
            continue
        clearance = min(
            buildings.distance(point),
            poles.distance(point),
            clear.distance(point),
            decks.nearest(p, 6)[0] - 0.65,
            -x,
        )
        if clearance < 0.55 or any(np.linalg.norm(p - q) < 0.9 for q in planted):
            continue
        pine = species.startswith(("Pino", "Araucaria"))
        radius = min(clearance / 1.42, 3.65, h * (0.2 if pine else 0.32) + 0.21)
        if radius < min(0.85, h * 0.14):
            continue
        turf = grass.heights(p)
        y = ground(p)
        sidewalk = paving.heights(p)
        if walk.contains(point):
            y += 0.183
        elif len(turf):
            y = max(turf)
        elif len(sidewalk):
            y = max(sidewalk)
        else:
            y -= 0.09
        stem = min(0.19, 0.035 + h * 0.012)
        if not len(turf):
            # Give pavement trees an exposed soil bed around the trunk.
            pit = point.buffer(min(0.52, clearance * 0.85, 0.25 + h * 0.04), quad_segs=3)
            perimeter(paint, pit, STONE, y - 0.14, y + 0.056, y)
            cap(paint, pit, y + 0.056, "ground.dirt")
        low = min(h * 0.29, 4.0) if h > 2.8 else h * 0.13
        trunk = y + low + 0.22 * h
        perimeter(paint, point.buffer(stem, quad_segs=2), "ground.dirt", y - 0.12, trunk, y)
        mesh = crown(
            xyz(p, y),
            xyz(p, trunk),
            [[x - radius, y + low, z - radius], [x + radius, y + h, z + radius]],
            key,
        )
        faces = np.column_stack([mesh.positions, mesh.normals, mesh.positions[:, PLAN]])[mesh.triangles]
        axis = np.argmax(abs(faces[:, :, 3:6].mean(axis=1)), axis=1)
        for side, plane in ((0, [2, 1]), (2, [0, 1])):
            faces[axis == side, :, 6:] = faces[axis == side][:, :, plane]
        paint.parts["street.canopy"].extend(faces)
        planted.append(p)
    return len(planted)


def apply(root, output, manifest, packets, project, add_accessor, write_glb):
    if TILE not in packets:
        return
    spec, packet = manifest["tiles"][TILE], packets[TILE]
    path = output / spec["mesh"]
    doc, raw = read_glb(path)
    if MARKER in doc.get("extras", {}):
        return
    lots = json.loads((root / "src/prep/in/calle39bis.json").read_bytes())
    size, step = manifest["tileSize"], manifest["groundStep"]

    def ground(p):
        return ground_at(packets, size, step, *p)

    keepout = road_clearance(path)
    paint = Paint()
    for lot, parcel in lots.items():
        packet["physics"].append(build_lot(paint, lot, parcel["sections"], ground, keepout))
    (node,) = doc["nodes"]
    scale, origin = np.asarray(node["scale"]), np.asarray(node["translation"])
    parts = doc["meshes"][node["mesh"]]["primitives"]
    data = bytearray(raw)
    removed = retire_old_shells(doc, raw, data, parts, scale, origin, add_accessor)
    delta, bulb, walk = turning_circle(
        root / f"osm/candelaria_{TILE}.osm",
        project,
        ground,
        paint,
        doc,
        raw,
        data,
        parts,
        scale,
        origin,
        add_accessor,
    )
    # Refit procedural poles on Calle 39 where two new walls touch their bases.
    fit_corridor(
        output, {TILE: packet}, size, (-280, 240, -815, 800), fixtures={"pole--1_1-7", "pole--1_1-8"}
    )
    trees = vegetation(root, path, paint, packet, ground, keepout, bulb, walk)
    materials = {m["name"]: i for i, m in enumerate(doc["materials"])}
    materials["street.canopy"] = len(doc["materials"])
    doc["materials"].append(
        {
            **doc["materials"][materials["bridge.foliage"]],
            "name": "street.canopy",
            "extras": {"corridorSurface": "bridge.foliage"},
        }
    )
    added = 0
    for name, tris in paint.parts.items():
        part = dict(mode=4, material=materials[name])
        points = np.concatenate(tris)
        points[:, PLAN] -= ORIGIN
        if not np.isfinite(points).all() or points[:, PLAN].min() < 0 or points[:, PLAN].max() > size:
            raise ValueError(f"Invalid geometry at Calle 39 Bis A in {name}")
        append_geometry(doc, data, part, points, origin, scale, add_accessor)
        parts.append(part)
        added += len(tris)
    doc.setdefault("extras", {})[MARKER] = dict(parcels=len(lots), trees=trees, removed=removed, added=added)
    write_glb(path, doc, compact_views(doc, data))
    spec["triangles"] += added - removed + delta
    spec["draws"] += len(paint.parts)
    return doc["extras"][MARKER]
