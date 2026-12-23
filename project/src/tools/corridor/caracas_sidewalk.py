"""Mapped Av. Caracas bridge sidewalk and the layer -1 Calle 26 carriageways beneath it."""

from collections import defaultdict

import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh
import footbridge_review as walk
import tunnel_calle26 as cut
from roadside_fixtures import read_glb, read_surfaces, SurfaceIndex
from route_grade import ground_at

SIDEWALKS = ["808531587", "857851104"]
UPPER = 1288172689
MARK = "caracasCrossing"
# Directed OSM chains. Each includes the surveyed run-out after layer -1
# ends, so the floor returns to road level without an abrupt step.
LOWER = (
    ((1511147889, 1538434737, 231047111, 1538434738), 3, 5.25),
    ((827170811, 1538434741, 231047094, 1538434734, 1279636329), 4, 6.45),
    ((1550699762, 1538434736, 1538434739, 532780096), 0, 2.1),
    ((1511147895, 1538434740, 1538434735), 0, 2.1),
    ((1511147887,), 0, 2.1),
    ((1279636328,), 1, 1.9),
    ((1225101988,), 2, 3.55),
)


def survey(osm_dir, project):
    data = ET.parse(osm_dir / "candelaria_1_3.osm")
    requested = {*map(int, SIDEWALKS), UPPER, 1288172687} | {wid for ids, _, _ in LOWER for wid in ids}
    nodes = {n.get("id"): n for n in data.findall("node")}
    result = {}
    for way in data.findall("way"):
        wid = int(way.get("id"))
        if wid not in requested:
            continue
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        if wid in (UPPER, *map(int, SIDEWALKS)):
            assert tags.get("bridge") == "yes"
        if wid in (231047111, 1538434741, 231047094, 1538434739, 1538434740):
            assert tags.get("layer") == "-1"
        trace = [nodes[r.get("ref")] for r in way.findall("nd")]
        result[wid] = sh.LineString([project((float(p.get("lon")), float(p.get("lat")))) for p in trace])
    return result


class Caracas(cut.Crossing):
    def __init__(self, ways, ground):
        self.name = "busCaracas"
        self.ground = ground
        self.service = {}
        self.service_road = sh.Polygon()
        a, b = np.asarray(ways[int(SIDEWALKS[0])].coords)
        self.start = a
        along = (b - a) / np.linalg.norm(b - a)
        self.normal = along[::-1] * [1, -1]

        def zone(left, right):
            return sh.Polygon(
                [
                    a + u * self.normal + v * along
                    for u, v in ((left, -90), (right, -90), (right, 120), (left, 120))
                ]
            )

        self.paths = []
        self.ids = set()
        caps = []
        span = zone(-86.0, 122.0)
        for ids, count, width in LOWER:
            self.ids.update(map(str, ids))
            trace = sh.line_merge(sh.MultiLineString([ways[i] for i in ids]), directed=True).intersection(
                span
            )
            if trace.geom_type != "LineString":
                raise ValueError(f"Interrupted roadway {ids}")
            self.paths.append((trace, count, width))
            for p in (trace.coords[0], trace.coords[-1]):
                if (
                    abs((p - a) @ self.normal) > 85
                    or np.linalg.norm(np.array(p) - np.array(ways[1279636328].coords[-1])) < 0.01
                ):
                    caps.append(sh.Point(p).buffer(width + 0.5))
        self.branch = np.array(ways[1279636328].coords[-1])
        self.shape = (
            cut.union([cut.corridor(p, w) for p, n, w in self.paths]).buffer(1.7).buffer(-1.7).simplify(0.025)
        )
        self.caps = cut.union(caps)
        self.cover = self.shape.intersection(zone(-2.2, 9.3).union(zone(26.8, 40.5)))
        self.open = self.shape.difference(self.cover)
        self.upper = cut.corridor(ways[UPPER], 3.7).intersection(self.cover)
        self.bus = cut.union([cut.corridor(p, w) for p, n, w in self.paths if not n]).intersection(self.shape)
        self.profile = None
        self.depth = 5.8
        self.bounds = self.shape.bounds

    def floor(self, p):
        d = (p - self.start) @ self.normal
        f = min(np.interp(d, [-85, -4, 42, 120], [0, 1, 1, 0]), np.linalg.norm(p - self.branch) / 58.0)
        return self.ground(*p) + 0.008 - self.depth * f


def close_bus_ramp(parts, deck, way, offset, height):
    """Reconnect the exact surviving edges of OSM 1288172687 in tile 1_3.

    The deck boundary was split at local X=80. Preserve its middle vertex
    to avoid a crack, and match the full-width edge of the first intact
    retaining ramp panel 8 m farther southwest.
    """
    top = np.array([[75.91, 38.26, 474.93], [80.0, 38.23, 476.90], [80.59, 38.26, 477.19]])
    toe = np.array([[72.44, 36.77, 482.14], [77.13, 36.72, 484.40]])
    if np.linalg.norm(top[[0, -1]].mean(axis=0)[[0, 2]] + offset - way.coords[0]) > 0.05:
        raise ValueError("Check the northbound Caracas bridge abutment")
    center = (top[0] + top[-1] + toe[0] + toe[1]) / 4
    if len(deck.heights(center[[0, 2]])):
        raise ValueError("Check the replacement panel on northbound Caracas")
    patch = defaultdict(list)

    def tri(key, a, b, c, up=None):
        p = np.array([a, b, c])
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        if up is not None and n[1] * up < 0:
            p, n = p[::-1], -n
        uv = p[:, [0, 2]] if up else p[:, [2, 1]]
        face = np.column_stack((p, np.tile(n, (3, 1)), uv))
        patch[key].append(face)
        if up is None:
            back = face[::-1].copy()
            back[:, 3:6] *= -1
            patch[key].append(back)

    def quad(key, a, b, c, d, up=None):
        tri(key, a, b, c, up)
        tri(key, a, c, d, up)

    for lower in (False, True):
        a, b, c = top - [0, 0.72 if lower else 0, 0]
        d, e = toe - [0, 0.34 if lower else 0, 0]
        m = center - [0, 0.53 if lower else 0, 0]
        for x, y in ((a, b), (b, c), (c, e), (e, d), (d, a)):
            tri("road.separator" if lower else "bridge.deck", x, y, m, -1 if lower else 1)
    side = (top[-1] - top[0]) / np.linalg.norm(top[-1] - top[0])
    for sign, a, b in ((1, top[0], toe[0]), (-1, top[-1], toe[1])):
        bottom = [np.array([p[0], height(p[[0, 2]] + offset) - 0.14, p[2]]) for p in (a, b)]
        quad("road.separator", a, b, bottom[1], bottom[0])
        rise = np.array([0, 0.92, 0])
        lip = side * 0.16 * sign
        quad("road.curb", a, b, b + rise, a + rise)
        quad("road.curb", a + lip, b + lip, b + rise + lip, a + rise + lip)
        quad("road.curb", a + rise, b + rise, b + rise + lip, a + rise + lip, 1)
    for name, rows in patch.items():
        addition = np.asarray(rows)
        if name == "bridge.deck":
            deck.add(addition[:, :, :3])
        parts[name] = np.concatenate((parts[name], addition)) if name in parts else addition


def apply(output, indexed, packets, size, step, osm_dir, project, add_accessor, write_glb):
    if "1_3" not in indexed:
        return {}
    path = output / indexed["1_3"]["mesh"]
    if MARK in read_glb(path)[0].get("extras", {}):
        return {}
    ground = lambda x, z: ground_at(packets, size, step, x, z)
    height = lambda p: ground(*p)
    ways = survey(osm_dir, project)
    group = Caracas(ways, ground)
    # Reuse the corridor cutter with a separate replay marker, preserving
    # the San Diego and Bavaria work already present in these tiles.
    report = {}
    for tile in ("0_3", "1_3", "0_2"):
        offset = np.array(tile.split("_"), float) * size
        if not group.shape.intersects(sh.box(*offset, *(offset + size))):
            continue
        spec = indexed[tile]
        path = output / spec["mesh"]
        pkt = packets[tile]
        # The bus approach also carries generated IDs along these OSM ways.
        delta, draws, boxes = cut.rebuild(
            path, tile, pkt, size, [group], add_accessor, write_glb, marker=MARK, approach="-tm-eldorado-"
        )
        spec["triangles"] += delta
        spec["draws"] += draws
        spec["peakCellTriangles"] += max(delta, 0)
        report[tile] = dict(faces=delta, draws=draws, boxes=boxes)
    tile = "1_3"
    spec = indexed[tile]
    path = output / spec["mesh"]
    offset = np.array(tile.split("_"), float) * size
    # Northbound transit already crosses on a separate elevated deck. Keep
    # its founding strip over the excavation and follow its rendered surface.
    deck = SurfaceIndex()
    read_surfaces(path, [0, 0, 0], {"bridge.deck": deck})
    builder = walk.source_module("build_candelaria_tiles")
    profile_type = walk.source_module("network_elevation").WayProfile
    nodes, network = walk.survey(osm_dir, project, [([tile], SIDEWALKS)])
    profiles, ends = {}, []
    for wid in SIDEWALKS:
        line = ways[int(wid)]
        samples = np.linspace(0, line.length, 31)
        points = []
        for s in samples:
            x, z = line.interpolate(s).coords[0]
            points.append((x, ground(x, z) + 0.185, z))
        profiles[wid] = profile_type(tuple(samples), tuple(points), ("bridge-sidewalk",))
        a, b = np.asarray(line.coords)
        axis = (b - a) / line.length
        ends.extend([(a, -axis), (b, axis)])
    source = walk.original(builder, SIDEWALKS, nodes, network, offset)
    # The east footway has older, 14 m long ramp panels.
    old = defaultdict(builder.MeshBuilder)
    for endpoint, direction in ends[-2:]:
        a = endpoint - offset
        top = 5.6 + builder.stable_hash("bj_fb_" + SIDEWALKS[1]) * 0.03
        builder.add_sloped_bridge_ramp(old, a, a + direction * 14, 1.65, top, 0.34, footbridge=True)
    for name, rows in walk.faces(old).items():
        source[name] = np.concatenate([source[name], rows])
    # Both original sidewalks have a relocated shaft and cap. Match their
    # specific stations, since the template cannot predict the adjustments.
    supports = [np.asarray(ways[int(wid)].interpolate(s).coords[0]) for wid, s in zip(SIDEWALKS, (19, 18.5))]
    doc, data = read_glb(path)
    node = doc["nodes"][0]
    for part in doc["meshes"][node["mesh"]]["primitives"]:
        name = doc["materials"][part["material"]]["name"]
        if name not in ("road.separator", "road.curb"):
            continue
        v, ind = walk.mesh_arrays(doc, data, part, np.asarray(node["scale"]), np.asarray(node["translation"]))
        faces = v[ind]
        mask = np.zeros(len(faces), dtype=bool)
        for center in supports:
            dist = np.linalg.norm(faces[:, :, [0, 2]] + offset - center, axis=2)
            mask |= (dist.max(axis=1) < 1.9) & (faces[:, :, 1].max(axis=1) > 33.5)
        former = faces[mask]
        if len(former):
            for face in former:
                for q in face:
                    q[1] -= height(q[[0, 2]] + offset) - 0.17
            source[name] = np.concatenate([source[name], former])
    updated = walk.geometry(builder, SIDEWALKS, nodes, network, profiles, offset, height, lambda p: None)
    close_bus_ramp(updated, deck, ways[1288172687], offset, height)
    deck.finalize()
    for lane in packets[tile]["lanes"]:
        if "-tm-c26-caracas-nb-" not in lane["id"]:
            continue
        points = np.asarray(lane["localCenterline"])
        track = []
        for a, b in zip(points, points[1:]):
            track.extend(np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a) / 2)), endpoint=False))
        track.append(points[-1])
        for q in track:
            if ways[1288172687].distance(sh.Point(q[[0, 2]] + offset)) > 29:
                continue
            hits = deck.heights(q[[0, 2]])
            if len(hits):
                q[1] = max(hits) + 0.04
            else:
                q[1] = height(q[[0, 2]] + offset) + 5.89 * max(
                    0.0, 1.0 - ways[1288172687].distance(sh.Point(q[[0, 2]] + offset)) / 28.0
                )
        lane["localCenterline"] = np.round(track, 4).tolist()
    faces, draws = walk.update(
        path,
        offset,
        {k: [v] for k, v in source.items()},
        {k: [v] for k, v in updated.items()},
        {wid: {"ways": [wid]} for wid in SIDEWALKS},
        height,
        add_accessor,
        write_glb,
        ends,
        marker="caracasSidewalk",
    )
    spec["triangles"] += faces
    spec["draws"] += draws
    spec["peakCellTriangles"] += max(faces, 0)
    report[tile]["sidewalk"] = faces
    return report
