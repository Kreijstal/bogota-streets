"""Plan tile ownership and validate Bogotá corridor handoffs. Python 3.9+."""
import argparse
import json
import math
import re
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT_KINDS = {"bus-lane", "traffic-lane", "sidewalk"}
GEOMETRY_ROLES = {"building", "road", "station", "bridge", "prop", "terrain"}
COLLISION_KINDS = {"ground", "separator", "building", "pier", "bridge", "footbridge", "platform", "walkway", "fixture", "barrier"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def position(point, frame):
    lon, lat = point[:2]
    lon0, lat0 = frame["datum"]
    return (
        (lon - lon0) * frame["longitudeMetersAtEquator"] * math.cos(math.radians(lat0)),
        (lat0 - lat) * frame["latitudeMetersPerDegree"],
    )


def tile_id(x, z, size):
    return f"{math.floor(x / size)}_{math.floor(z / size)}"


def tile_origin(key, size):
    if not isinstance(key, str) or not re.fullmatch(r"-?\d+_-?\d+", key):
        raise ValueError(f"invalid tile ID {key!r}")
    x, z = (int(value) * size for value in key.split("_"))
    if tile_id(x, z, size) != key:
        raise ValueError(f"noncanonical tile ID {key!r}")
    return x, z


def cut_segment(a, b, size):
    """Emit the ordered intervals inside each tile, including both endpoints."""
    ticks = {0.0, 1.0}
    for lo, hi in zip(a, b):
        if hi == lo:
            continue
        for line in range(math.floor(min(lo, hi) / size) + 1,
                          math.ceil(max(lo, hi) / size)):
            ticks.add((line * size - lo) / (hi - lo))

    def at(t):
        return tuple(start + (end - start) * t for start, end in zip(a, b))

    ticks = sorted(ticks)
    for start, end in zip(ticks, ticks[1:]):
        if end - start > 1e-10:
            yield tile_id(*at((start + end) / 2), size), at(start), at(end)


def make_plan(geojson, contract):
    tiles = {}
    crossings = []
    summaries = {}
    frame = contract["frame"]
    size = frame["tileMeters"]

    def get_tile(key):
        x, z = tile_origin(key, size)
        return tiles.setdefault(key, {
            "originXZ": [x, z], "routeMeters": {}, "referenceCrossings": [], "stations": []
        })

    for feature in geojson["features"]:
        properties = feature["properties"]
        kind = properties["kind"]
        coordinates = feature["geometry"]["coordinates"]
        if kind == "station":
            x, z = position(coordinates, frame)
            get_tile(tile_id(x, z, size))["stations"].append({
                "id": feature["id"], "name": properties["name"], "bays": properties["bays"],
                "southboundMeters": properties["southboundMeters"],
                "mapXZ": [round(x, 2), round(z, 2)],
            })
            continue
        if kind != "alignment":
            raise ValueError(f"unknown source feature kind {kind!r}")

        code = feature["id"]
        points = [position(p, frame) for p in coordinates]
        last = None
        seq = 0
        distance = 0.0
        route_tiles = {}
        for a, b in zip(points, points[1:]):
            if a == b:
                continue
            for key, start, end in cut_segment(a, b, size):
                tile = get_tile(key)
                if last is not None and key != last:
                    seq += 1
                    crossing = {
                        "id": f"{code}-{seq:03d}", "route": code,
                        "fromTile": last, "toTile": key,
                        "mapXZ": [round(v, 2) for v in start],
                        "mapMeters": round(distance, 1),
                    }
                    crossings.append(crossing)
                    for edge in (tile, get_tile(last)):
                        edge["referenceCrossings"].append(crossing["id"])
                distance += math.dist(start, end)
                route_tiles[key] = route_tiles.get(key, 0) + math.dist(start, end)
                last = key
        for key, meters in route_tiles.items():
            get_tile(key)["routeMeters"][code] = round(meters, 1)
        summaries[code] = {"mapMeters": round(distance, 1), "tiles": len(route_tiles)}

    return {
        "contractVersion": contract["version"], "name": geojson["name"],
        "note": "The crossings are alignment references. Surveyed road and path ports are supplied in tile handoffs.",
        "routes": summaries, "tiles": dict(sorted(tiles.items())),
        "routeReferenceCrossings": crossings,
    }


def vector(value, n):
    return (isinstance(value, list) and len(value) == n
            and all(type(v) in (float, int) and math.isfinite(v) for v in value))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_glb(path):
    with path.open("rb") as f:
        header = f.read(20)
        check(len(header) == 20, f"{path.name}: incomplete GLB header")
        magic, version, total, json_size, chunk_type = struct.unpack("<4sIIII", header)
        check((magic, version, chunk_type) == (b"glTF", 2, 0x4E4F534A)
              and total == path.stat().st_size and 0 < json_size <= total - 20,
              f"{path.name}: invalid GLB 2.0 container")
        return json.loads(f.read(json_size))


def draw_nodes(data):
    scenes = data.get("scenes", [])
    if not scenes:
        return
    pending = list(scenes[data.get("scene", 0)].get("nodes", []))
    seen = set()
    while pending:
        index = pending.pop()
        check(index not in seen, "GLB has a repeated node or cycle")
        seen.add(index)
        node = data["nodes"][index]
        yield node
        pending.extend(node.get("children", []))


def count_triangles(data, bounds=None):
    total = 0
    for node in draw_nodes(data):
        ext = node.get("extensions", {}).get("EXT_mesh_gpu_instancing")
        if bounds is not None:
            check(node.get("translation", [0, 0, 0]) == [0, 0, 0]
                  and node.get("rotation", [0, 0, 0, 1]) == [0, 0, 0, 1]
                  and node.get("scale", [1, 1, 1]) == [1, 1, 1]
                  and "matrix" not in node and ext is None and "skin" not in node,
                  "bake tile-local positions into vertices; declare reusable instances in placements")
        if "mesh" not in node:
            continue
        accessors = data["accessors"]
        instances = accessors[next(iter(ext["attributes"].values()))]["count"] if ext else 1
        for primitive in data["meshes"][node["mesh"]]["primitives"]:
            positions = accessors[primitive["attributes"]["POSITION"]]
            if bounds is not None:
                check("targets" not in primitive and vector(positions.get("min"), 3) and vector(positions.get("max"), 3)
                      and within(positions["min"], bounds) and within(positions["max"], bounds),
                      "mesh vertices exceed declared coverage bounds or lack static position bounds")
            count = accessors[primitive["indices"]]["count"] if "indices" in primitive else positions["count"]
            mode = primitive.get("mode", 4)
            check(bounds is None or mode in (4, 5, 6), "scenery handoffs must use triangle primitives")
            if mode == 4:
                check(count % 3 == 0, "GLB triangle list has incomplete faces")
                total += count // 3 * instances
            elif mode in (5, 6):
                total += max(0, count - 2) * instances
    return total


def verify_glb(path, material_ids, bounds):
    data = read_glb(path)
    actual = {mat.get("name") for mat in data.get("materials", [])}
    check(actual == set(material_ids), f"{path.name}: material names differ from handoff ({actual})")
    check(not data.get("images") and not data.get("textures"),
          f"{path.name}: use catalog materials; geometry handoff must omit textures")
    triangles = count_triangles(data, bounds)
    check(triangles > 0, f"{path.name}: no rendered triangles")
    return triangles


def within(point, bounds):
    x0, z0, x1, z1 = bounds
    return x0 - 1e-4 <= point[0] <= x1 + 1e-4 and z0 - 1e-4 <= point[2] <= z1 + 1e-4


def segment_covered(a, b, bounds):
    intervals = []
    for x0, z0, x1, z1 in bounds:
        start, end = 0.0, 1.0
        for axis, lower, upper in ((0, x0, x1), (2, z0, z1)):
            delta = b[axis] - a[axis]
            if delta == 0:
                if not lower <= a[axis] <= upper:
                    start, end = 1, 0
                continue
            t, u = (lower - a[axis]) / delta, (upper - a[axis]) / delta
            start, end = max(start, min(t, u)), min(end, max(t, u))
        if start <= end:
            intervals.append((start, end))
    end = 0.0
    for start, finish in sorted(intervals):
        if start > end + 1e-8:
            return False
        end = max(end, finish)
        if end >= 1.0 - 1e-8:
            return True
    return False


def parse_coverage(doc, size, cell_size):
    patches = {}
    for patch in doc["coverage"]:
        label = f"{doc['tile']}: coverage {patch['id']}"
        cell, area = patch["cell"], patch["boundsXZ"]
        check(isinstance(cell, list) and len(cell) == 2
              and all(type(i) is int and 0 <= i < size // cell_size for i in cell),
              f"{label}: invalid local render cell")
        x, z = (i * cell_size for i in cell)
        check(vector(area, 4) and x <= area[0] < area[2] <= x + cell_size
              and z <= area[1] < area[3] <= z + cell_size, f"{label}: bounds must fit the render cell")
        check(isinstance(patch["source"], str) and patch["source"].strip(), f"{label}: missing survey source")
        check(patch["id"] not in patches, f"{label}: duplicate ID")
        patches[patch["id"]] = patch
    return patches


def rectangle_covered(area, patches):
    x0, z0, x1, z1 = area
    patches = [bounds for bounds in patches
               if bounds[0] < x1 and bounds[2] > x0 and bounds[1] < z1 and bounds[3] > z0]
    cuts = {x0, x1}
    for left, _, right, _ in patches:
        cuts.update(edge for edge in (left, right) if x0 < edge < x1)
    edges = sorted(cuts)
    return all(segment_covered([(left + right) / 2, 0, z0], [(left + right) / 2, 0, z1], patches)
               for left, right in zip(edges, edges[1:]))


def collider_area(collider):
    pitch, yaw, roll = collider["rotationYXZ"]
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    sr, cr = math.sin(roll), math.cos(roll)
    # Horizontal rows of the YXZ rotation matrix, projected against the half extents.
    xx = (cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp)
    zz = (-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp)
    dx, dz = (sum(abs(axis) * half for axis, half in zip(row, collider["halfExtents"])) for row in (xx, zz))
    x, _, z = collider["localCenter"]
    return (x - dx, z - dz, x + dx, z + dz)


def verify(paths, contract, require_peers):
    tiles = set()
    objects = set()
    ports = {}
    lane_ids = set()
    size = contract["frame"]["tileMeters"]
    cell_size = contract["frame"]["renderCellMeters"]
    precision = contract["frame"]["seamPrecisionMeters"]
    inputs = []
    all_bounds = []

    for path in paths:
        doc = load(path)
        key = doc["tile"]
        x, z = tile_origin(key, size)
        check(doc["contractVersion"] == contract["version"], f"{path}: wrong contract version")
        check(key not in tiles, f"{path}: two handoffs for tile {key}")
        tiles.add(key)
        coverage = parse_coverage(doc, size, cell_size)
        inputs.append((path, doc, x, z, coverage))
        for patch in coverage.values():
            a, b, c, d = patch["boundsXZ"]
            all_bounds.append((a + x, b + z, c + x, d + z))

    for path, doc, x, z, coverage in inputs:
        key = doc["tile"]
        local_bounds = [patch["boundsXZ"] for patch in coverage.values()]

        for item in doc["placements"]:
            fid = item["id"]
            asset = contract["assets"].get(item["asset"])
            check(isinstance(fid, str) and fid and fid not in objects, f"{key}: duplicate or empty object ID {fid!r}")
            check(asset is not None, f"{fid}: unknown asset {item['asset']}")
            p = item["localPosition"]
            check(vector(p, 3) and 0 <= p[0] < size and 0 <= p[2] < size, f"{fid}: pivot outside its owner tile")
            check(any(within(p, area) for area in local_bounds), f"{fid}: placement lies in unknown coverage")
            check(isinstance(item.get("source"), str) and item["source"].strip(), f"{fid}: missing placement evidence")
            yaw = item["yaw"]
            check(type(yaw) in (int, float) and math.isfinite(yaw) and abs(yaw) <= math.pi,
                  f"{fid}: yaw must be in radians in [-pi, pi]")
            params = item.get("parameters", {})
            check(isinstance(params, dict) and set(params) <= set(asset["parameters"]),
                  f"{fid}: parameters do not match {item['asset']}")
            if item["asset"] == "signal.parametric":
                height, reach = params.get("poleHeight"), params.get("armLength")
                check(vector([height, reach], 2) and 3.2 <= height <= 9 and 1.6 <= reach <= 12
                      and params.get("lamp") in {"red", "green"}, f"{fid}: invalid signal dimensions or lamp")
            for neighbor in item.get("occupiedTiles", []):
                tile_origin(neighbor, size)
            objects.add(fid)

        for collider in doc["colliders"]:
            fid = collider["id"]
            check(isinstance(fid, str) and fid and fid not in objects, f"{key}: duplicate or empty collider ID {fid!r}")
            check(vector(collider["localCenter"], 3) and vector(collider["halfExtents"], 3)
                  and all(v > 0 for v in collider["halfExtents"])
                  and vector(collider["rotationYXZ"], 3)
                  and all(abs(v) <= math.pi for v in collider["rotationYXZ"]),
                  f"{fid}: invalid collision box")
            check(collider["kind"] in COLLISION_KINDS
                  and isinstance(collider["feature"], str) and bool(collider["feature"]),
                  f"{fid}: collision box requires a kind and a shared feature ID")
            a, b, c, d = collider_area(collider)
            if require_peers:
                check(rectangle_covered((a + x, b + z, c + x, d + z), all_bounds),
                      f"{fid}: collider footprint extends into unknown coverage")
            else:
                clipped = (max(0, a), max(0, b), min(size, c), min(size, d))
                check(clipped[0] < clipped[2] and clipped[1] < clipped[3] and rectangle_covered(clipped, local_bounds),
                      f"{fid}: collider footprint is unverified in its home tile")
            objects.add(fid)

        files = set()
        for geo in doc["geometry"]:
            name = geo["file"]
            check(geo["role"] in GEOMETRY_ROLES and isinstance(geo["source"], str) and geo["source"].strip(),
                  f"{key}: geometry requires a known role and source")
            check(Path(name).name == name and name.endswith(".glb"), f"{key}: expected a sibling .glb filename")
            check(name not in files, f"{key}: geometry file {name} has two owners")
            files.add(name)
            patch = coverage.get(geo["coverage"])
            check(patch is not None, f"{name}: geometry requires a verified coverage patch")
            materials = geo["materials"]
            check(isinstance(materials, list) and all(m in contract["materials"] for m in materials),
                  f"{key}: unknown geometry material")
            verify_glb(path.parent / name, materials, patch["boundsXZ"])

        tile_ports = {}
        for port in doc["ports"]:
            pid = port["id"]
            peer = port["peer"]
            px, pz = tile_origin(peer, size)
            check(peer != key and max(abs(px - x), abs(pz - z)) == size, f"{pid}: peer must be a neighboring tile")
            p = port["world"]
            check(vector(p, 3) and all(abs(round(v / precision) - v / precision) < 1e-6 for v in p),
                  f"{pid}: expected a world point at centimetre precision")
            check(max(x, px) <= p[0] <= min(x, px) + size and max(z, pz) <= p[2] <= min(z, pz) + size,
                  f"{pid}: point is off the shared boundary")
            tangent = port["tangent"]
            check(vector(tangent, 3) and math.isclose(math.hypot(*tangent), 1.0, abs_tol=.001),
                  f"{pid}: tangent must be a normalized 3D vector")
            width = port["width"]
            check(port["kind"] in PORT_KINDS and port["material"] in contract["materials"]
                  and type(width) in (int, float) and math.isfinite(width) and width > 0,
                  f"{pid}: invalid kind, material, or width")
            check(isinstance(port["feature"], str) and bool(port["feature"]), f"{pid}: missing shared feature ID")
            pair = ports.setdefault(pid, {})
            check(key not in pair, f"{pid}: duplicate port in {key}")
            pair[key] = port
            tile_ports[pid] = port

        used_ports = set()
        tile_lanes = {item["id"]: item for item in doc["lanes"]}
        check(len(tile_lanes) == len(doc["lanes"]), f"{key}: duplicate lane ID")
        check(not (set(tile_lanes) & lane_ids), f"{key}: lane IDs must be unique across tiles")
        lane_ids.update(tile_lanes)
        for fid, lane in tile_lanes.items():
            line = lane["localCenterline"]
            check(lane["kind"] in PORT_KINDS and isinstance(line, list) and len(line) >= 2
                  and all(vector(p, 3) and 0 <= p[0] <= size and 0 <= p[2] <= size for p in line)
                  and all(a != b for a, b in zip(line, line[1:])), f"{fid}: invalid tile-local lane centreline")
            check(all(segment_covered(a, b, local_bounds) for a, b in zip(line, line[1:])),
                  f"{fid}: lane crosses unknown coverage")
            next_ids = lane["nextInTile"]
            check(isinstance(next_ids, list) and all(following in tile_lanes for following in next_ids),
                  f"{fid}: nextInTile must reference lanes in the same handoff")
            ends = lane["ports"]
            check(isinstance(ends, list) and len(ends) == 2, f"{fid}: expected start and end port references")
            for i, pid in enumerate(ends):
                if pid is None:
                    continue
                port = tile_ports.get(pid)
                check(port is not None and pid not in used_ports and port["kind"] == lane["kind"],
                      f"{fid}: port {pid!r} is missing, reused or of a different kind")
                local = line[0 if i == 0 else -1]
                world = [x + local[0], local[1], z + local[2]]
                check(all(abs(a - b) <= precision / 2 + 1e-8 for a, b in zip(world, port["world"])),
                      f"{fid}: lane endpoint misses port {pid}")
                a, b = line[:2] if i == 0 else line[-2:]
                check(sum((v - u) * t for u, v, t in zip(a, b, port["tangent"])) > 0,
                      f"{fid}: lane direction disagrees with port {pid}")
                used_ports.add(pid)
        check(used_ports == set(tile_ports), f"{key}: every port must connect to a lane endpoint")
        for fid, lane in tile_lanes.items():
            for following in lane["nextInTile"]:
                check(math.dist(lane["localCenterline"][-1], tile_lanes[following]["localCenterline"][0]) <= precision,
                      f"{fid}: junction endpoint does not meet {following}")

        for stop in doc["boarding"]:
            fid = stop["id"]
            check(isinstance(fid, str) and fid and fid not in objects, f"{key}: duplicate or empty boarding ID")
            lane = tile_lanes.get(stop["lane"])
            check(lane is not None and lane["kind"] == "bus-lane", f"{fid}: boarding requires a local bus lane")
            check(isinstance(stop["station"], str) and bool(stop["station"])
                  and vector(stop["vehiclePosition"], 3) and vector(stop["doorPosition"], 3)
                  and type(stop["yaw"]) in (int, float) and abs(stop["yaw"]) <= math.pi,
                  f"{fid}: invalid station ID or boarding pose")
            check(all(any(within(stop[role], area) for area in local_bounds)
                      for role in ("vehiclePosition", "doorPosition")), f"{fid}: boarding pose lies in unknown coverage")
            objects.add(fid)

    pending = []
    for pid, pair in ports.items():
        check(len(pair) <= 2, f"{pid}: more than two tiles claim port")
        for key, port in pair.items():
            peer = port["peer"]
            if peer not in pair:
                check(peer not in tiles and not require_peers, f"{pid}: {peer} is missing the matching port")
                pending.append(f"{pid} ({key} → {peer})")
                continue
            own = {k: v for k, v in port.items() if k != "peer"}
            other = {k: v for k, v in pair[peer].items() if k != "peer"}
            check(pair[peer]["peer"] == key and own == other, f"{pid}: boundary records disagree ({key}, {peer})")
    return len(tiles), len(ports) - len(pending), pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("geojson", type=Path)
    plan.add_argument("output", type=Path)
    validate = commands.add_parser("verify")
    validate.add_argument("handoffs", type=Path, nargs="+")
    validate.add_argument("--require-peers", action="store_true")
    audit = commands.add_parser("audit", help="measure compiled GLBs with one complete render cell per file")
    audit.add_argument("tier", choices=("t0", "t1", "t2"))
    audit.add_argument("cells", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        contract = load(HERE / "contract.json")
        if args.command == "plan":
            output = make_plan(load(args.geojson), contract)
            args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{len(output['tiles'])} tiles, {len(output['routeReferenceCrossings'])} reference crossings")
        elif args.command == "audit":
            cap = contract["triangleBudget"][args.tier]
            cells = set()
            over = []
            for path in args.cells:
                tile_origin(path.stem, contract["frame"]["renderCellMeters"])
                check(path.stem not in cells, f"{path.stem}: audit expects one GLB per render cell")
                cells.add(path.stem)
                count = count_triangles(read_glb(path))
                if count > cap:
                    over.append(f"{path.stem}: {count:,} triangles exceeds {cap:,}")
            check(not over, "\n".join(over))
            print(f"{len(cells)} {args.tier.upper()} cells passed the {cap:,} triangle budget")
        else:
            count, joined, pending = verify(args.handoffs, contract, args.require_peers)
            print(f"{count} tile handoffs passed, {joined} matched ports, {len(pending)} awaiting peers")
            for entry in pending:
                print(entry)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        parser.exit(1, f"corridor: {error}\n")


if __name__ == "__main__":
    main()
