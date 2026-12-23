"""Pack the surveyed Bogotá handoffs into streamed game tiles."""
from argparse import ArgumentParser
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache, partial
import gzip
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

import busway_joins
import plaza_hoja
import nqs_tunnels
import tunnel_calle26
import tunnel_busways
import footbridge_review
import road_bridge_review
import viaduct_review
import viaduct_paving
import nqs_calle26
import calle39bis
import eldorado_approach
import street_location
import campin_access
import carrera33
import calle105_landing
import calle134_sidewalk
import north_bridge_landings
import transit_walkways
import caracas_sidewalk
import carrera13_sidewalks
import bridge_walkway_ends
import bridge_abutments
from albina_footbridges import TILE as ALBINA_TILE, repair_albina_footbridges
from crown_normals import smooth_crowns
from busway_seams import close_santander_seam, TILE as SANTANDER_TILE
from busway_surfaces import apply_busway_surfaces
from busway_layout import apply_busway_layout
from cad_footbridge import TILES as CAD_BRIDGE_TILES, repair_cad_footbridge
from calle150_footbridge import TILE as CALLE150_TILE, repair_calle150_footbridge
from footbridge_landings import TILE as CASTELLANA_TILE, repair_castellana_landings
from collision_footprints import SurveyedCollision
from intersection_surfaces import trim_bus_lane_intrusions, trim_crossings, trim_driven_route, trim_landscaping, trim_route_clearance
from route_grade import tracked_routes, route_lanes
from route_surface import footprint_sections, fix_route_gaps
from route_piers import shift_piers
from deck_surfaces import orient_road_surfaces
from deck_seams import stitch_ramp_edges
from overpass_clearance import fit_santander_footbridge
from shared_busway import weld_shared_pavement
from intersection_surfaces import clear_paved_travel_lanes, trim_calle92_junctions, trim_ramp_merge, trim_shared_lane_edges
from bridge_interchange_layouts import apply_interchange_layouts
from bridge_lane_supports import clear_bridge_supports
from intersection_surfaces import clear_carriageway_overlays, clear_embedded_dividers, clear_travel_dividers
from lane_finish import finish_lanes
from intersection_zones import intersection_zones
from junction_paint import clear_junction_paint, tile_junctions
from roadside_fixtures import fit_corridor
from station_grades import fit_station_grades
from san_mateo_clearance import open_san_mateo, TILE as SAN_MATEO_TILE
from clean_mesh import clean_tile_mesh
from road_markings import finish_road_markings
from regulatory_signage import apply_signage
from directional_lane_paint import apply_lane_paint
from stop_symbols import apply_stop_markings
from turn_arrows import apply_arrows
from surveyed_road_paint import apply_road_paint
from surveyed_lane_clearance import apply_lane_clearance
from sidewalk_paving import apply_paving, bake_maps
from mapped_barriers import apply_barriers, install_texture as install_barrier_texture
from pavement_layers import merge_carriageway_pavement, merge_deck_pavement, resolve_pavement_layers
from bridge_approach import repair_bridge_approach, TILE as SEVEN_AUGUST_TILE
from calle92_supports import fit_supports, TILE as CALLE_92_TILE
from calle127_approaches import repair_calle127_west, TILE as CALLE_127_TILE
from basin_landscape import build_landscape, FILENAME as LANDSCAPE
from terrain_relief import fit_terrain
from photographed_paving import apply_photographed_paving


DOWNTOWN_BOUNDS = (-280, 240, -815, 800)
GRADE_TRANSITION = 200
GROUND_STEP = 16
CHECKPOINT_VERSION = 2  # Ground fallback sections now honor the mapped crossing level.
MIN_CORRIDOR_TILES = 72


def load_elevation(src, root):
    """Reuse the survey builder's DEM interpolation."""
    spec = importlib.util.spec_from_file_location("survey", src / "build_candelaria_tiles.py")
    survey = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(survey)
    dem = survey.DEMSampler(root / "osm/dem_bogota.json")
    if not dem.enabled:
        raise ValueError("the updated corridor requires dem_bogota.json")
    return dem.elev


def seam_adjustment(elevation, x, z):
    min_x, max_x, min_z, max_z = DOWNTOWN_BOUNDS
    distance = math.hypot(max(min_x - x, x - max_x, 0), max(min_z - z, z - max_z, 0))
    blend = min(1, distance / GRADE_TRANSITION)
    return elevation(x, z) * (blend * blend * (3 - 2 * blend) - 1)


def adjust_height(point, x, z, elevation):
    point[1] = round(point[1] + seam_adjustment(elevation, x + point[0], z + point[2]), 2)


def adjust_mesh(positions, normals, start, x, z, elevation):
    min_x, max_x, min_z, max_z = DOWNTOWN_BOUNDS
    for i in range(start, len(positions), 3):
        wx, wz = x + positions[i], z + positions[i + 2]
        if not (min_x - GRADE_TRANSITION < wx < max_x + GRADE_TRANSITION
                and min_z - GRADE_TRANSITION < wz < max_z + GRADE_TRANSITION):
            continue
        adjustment = seam_adjustment(elevation, wx, wz)
        positions[i + 1] += adjustment
        dx = (seam_adjustment(elevation, wx + .25, wz) - seam_adjustment(elevation, wx - .25, wz)) * 2
        dz = (seam_adjustment(elevation, wx, wz + .25) - seam_adjustment(elevation, wx, wz - .25)) * 2
        nx, ny, nz = normals[i:i + 3]
        nx, nz = nx - dx * ny, nz - dz * ny
        length = math.hypot(nx, ny, nz)
        if length:
            normals[i:i + 3] = array("f", (nx / length, ny / length, nz / length))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")


def read_glb(path):
    data = path.read_bytes()
    magic, version, total, json_size, chunk_type = struct.unpack_from("<4sIIII", data)
    if (magic, version, total, chunk_type) != (b"glTF", 2, len(data), 0x4E4F534A):
        raise ValueError(f"{path}: invalid GLB header")
    end = 20 + json_size
    bin_size, bin_type = struct.unpack_from("<I4s", data, end)
    if bin_type != b"BIN\0" or end + 8 + bin_size != len(data):
        raise ValueError(f"{path}: invalid binary chunk")
    return json.loads(data[20:end]), memoryview(data)[end + 8:]


def write_glb(path, doc, binary, *, compress=True):
    binary.extend(b"\0" * (-len(binary) % 4))
    doc["buffers"] = [{"byteLength": len(binary)}]
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    header = struct.pack("<4sIIII", b"glTF", 2, 28 + len(encoded) + len(binary), len(encoded), 0x4E4F534A)
    with path.open("wb") as file:
        output = gzip.GzipFile(filename="", mode="wb", fileobj=file,
                               compresslevel=6, mtime=0) if compress else nullcontext(file)
        with output as stream:
            stream.write(header)
            stream.write(encoded)
            stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
            stream.write(binary)


def read_array(doc, binary, index):
    access = doc["accessors"][index]
    code, size = {5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}[access["componentType"]]
    arity = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[access["type"]]
    view = doc["bufferViews"][access["bufferView"]]
    if view.get("byteStride", size * arity) != size * arity or view["buffer"] != 0:
        raise ValueError("unexpected interleaved or external source mesh")
    start = view.get("byteOffset", 0) + access.get("byteOffset", 0)
    out = array(code)
    out.frombytes(binary[start:start + size * arity * access["count"]])
    if len(out) != arity * access["count"]:
        raise ValueError("truncated geometry buffer")
    return out


def add_accessor(doc, binary, data, component, length, kind, target, limits=None, *,
                 byte_stride=None, normalized=False):
    binary.extend(b"\0" * (-len(binary) % 4))
    view = len(doc["bufferViews"])
    byte_length = data.nbytes if isinstance(data, np.ndarray) else len(data) * data.itemsize
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": byte_length, "target": target})
    if byte_stride:
        doc["bufferViews"][-1]["byteStride"] = byte_stride
    index = len(doc["accessors"])
    item = {"bufferView": view, "componentType": component, "count": length, "type": kind}
    if limits:
        item["min"], item["max"] = limits
    if normalized:
        item["normalized"] = True
    doc["accessors"].append(item)
    binary.extend(data.tobytes())
    return index


def weld_vertices(positions, normals, uv, indices):
    """Share equal vertices within a material while retaining UV and normal seams."""
    count = len(positions) // 3
    data = np.column_stack((
        np.frombuffer(positions, dtype=np.float32).reshape(count, 3),
        np.frombuffer(normals, dtype=np.float32).reshape(count, 3),
        np.frombuffer(uv, dtype=np.float32).reshape(count, 2),
    ))
    data[data == 0] = 0  # Canonicalize signed zero for the byte comparison.
    rows = data.view(np.dtype((np.void, data.strides[0]))).ravel()
    _, first, remap = np.unique(rows, return_index=True, return_inverse=True)
    representatives = data[first]
    mapped = remap[np.frombuffer(indices, dtype=np.uint32)]
    index_type = np.uint16 if len(first) <= 65536 else np.uint32
    return (
        np.ascontiguousarray(representatives[:, :3]).ravel(),
        np.ascontiguousarray(representatives[:, 3:6]).ravel(),
        np.ascontiguousarray(representatives[:, 6:]).ravel(),
        mapped.astype(index_type),
    )


def pack_mesh(source, handoff, output, budget, x, z, elevation, joins):
    tile = handoff["tile"]
    bounds = {row["id"]: row for row in handoff["coverage"]}
    groups = {}
    counts = Counter()
    masks = list(busway_joins.clipping_masks(joins))
    for entry in handoff["geometry"]:
        group = bounds[entry["coverage"]]
        min_x, min_z, max_x, max_z = group["boundsXZ"]
        road_masks = [mask for mask in masks if entry["role"] == "road"
                      and min(p[0] for p in mask) < max_x and max(p[0] for p in mask) > min_x
                      and min(p[1] for p in mask) < max_z and max(p[1] for p in mask) > min_z]
        name = entry["file"]
        doc, binary = read_glb(source / name)
        for obj in doc["nodes"]:
            if set(obj) - {"mesh", "name"}:
                raise ValueError(f"{tile}/{name}: expected baked tile-local vertices")
            if "mesh" not in obj:
                continue
            for part in doc["meshes"][obj["mesh"]]["primitives"]:
                if part.get("mode", 4) != 4:
                    raise ValueError(f"{tile}/{name}: expected triangles")
                material = doc["materials"][part["material"]]
                key = json.dumps(material, sort_keys=True)
                positions, normals, uv, indices = groups.setdefault(
                    key, (array("f"), array("f"), array("f"), array("I"))
                )
                offset = len(positions) // 3
                xyz, nrm, tex = (read_array(doc, binary, part["attributes"][attribute])
                                 for attribute in ("POSITION", "NORMAL", "TEXCOORD_0"))
                current = read_array(doc, binary, part["indices"])
                if len(current) % 3 or (current and max(current) >= len(xyz) // 3):
                    raise ValueError(f"{tile}/{name}: invalid triangle indices")
                if road_masks:
                    old_index_count = len(indices)
                    for face in busway_joins.clip_road(xyz, nrm, tex, current, road_masks):
                        for point in face:
                            indices.append(len(positions) // 3)
                            positions.extend(point[:3])
                            normals.extend(point[3:6])
                            uv.extend(point[6:])
                    counts[tuple(group["cell"])] += (len(indices) - old_index_count) // 3
                else:
                    positions.extend(xyz)
                    normals.extend(nrm)
                    uv.extend(tex)
                    counts[tuple(group["cell"])] += len(current) // 3
                    indices.extend(offset + index for index in current)
                adjust_mesh(positions, normals, offset * 3, x, z, elevation)

    if joins:
        material_groups = {json.loads(key)["name"]: geometry for key, geometry in groups.items()}
        busway_joins.add_join_meshes(joins, material_groups["road.busway"], material_groups["road.separator"], counts)
    groups = {key: geometry for key, geometry in groups.items() if geometry[3]}

    peak = max(counts.values(), default=0)
    if peak > budget:
        raise ValueError(f"{tile}: {peak} triangles in one cell exceeds the gameplay cap of {budget}")
    mesh = {"name": tile, "primitives": []}
    position_step = .01
    origin = np.floor(np.min([
        np.frombuffer(positions, dtype=np.float32).reshape(-1, 3).min(axis=0)
        for positions, _, _, _ in groups.values()
    ], axis=0)).astype(float)
    doc = {
        "asset": {"version": "2.0", "generator": "Bogotá corridor game packer"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "nodes": [{"mesh": 0, "name": tile, "translation": origin.tolist(), "scale": [position_step] * 3}],
        "meshes": [mesh],
        "materials": [], "bufferViews": [], "accessors": [],
    }
    binary = bytearray()
    for key, (positions, normals, uv, indices) in groups.items():
        positions, normals, uv, indices = weld_vertices(positions, normals, uv, indices)
        count = len(positions) // 3
        if json.loads(key)['name'] in ('ground.grass', 'tree.leaves'):
            smooth_crowns(positions.reshape(-1, 3), np.asarray(indices).reshape(-1, 3), normals.reshape(-1, 3))
        grid = np.rint((positions.reshape(-1, 3) - origin) / position_step)
        if grid.min() < 0 or grid.max() > 65535:
            raise ValueError(f"{tile}: position outside centimetre grid")
        limits = [grid.min(axis=0).astype(int).tolist(), grid.max(axis=0).astype(int).tolist()]
        xyz_data = np.zeros((count, 4), dtype=np.uint16)
        xyz_data[:, :3] = grid
        normal_data = np.zeros((count, 4), dtype=np.int8)
        normal_data[:, :3] = np.rint(np.clip(normals.reshape(-1, 3), -1, 1) * 127).astype(np.int8)
        xyz = add_accessor(doc, binary, xyz_data, 5123, count, "VEC3", 34962, limits, byte_stride=8)
        nrm = add_accessor(doc, binary, normal_data, 5120, count, "VEC3", 34962, byte_stride=4, normalized=True)
        tex = add_accessor(doc, binary, uv, 5126, count, "VEC2", 34962)
        idx = add_accessor(doc, binary, indices, 5123 if indices.itemsize == 2 else 5125, len(indices), "SCALAR", 34963)
        mesh["primitives"].append({
            "attributes": {"POSITION": xyz, "NORMAL": nrm, "TEXCOORD_0": tex},
            "indices": idx, "material": len(doc["materials"]), "mode": 4,
        })
        doc["materials"].append(json.loads(key))
    duplicates, collapsed = clean_tile_mesh(doc, binary)
    write_glb(output, doc, binary)
    triangles = sum(len(geometry[3]) // 3 for geometry in groups.values()) - duplicates - collapsed
    return triangles, peak, len(mesh["primitives"])


def world_xz(point, frame):
    lon, lat = point[:2]
    lon0, lat0 = frame["datum"]
    return [
        round((lon - lon0) * frame["longitudeMetersAtEquator"] * math.cos(math.radians(lat0)), 2),
        round((lat0 - lat) * frame["latitudeMetersPerDegree"], 2),
    ]


def tile_origin(tile, size):
    return tuple(int(part) * size for part in tile.split("_"))


def sample_route(points, spacing=4):
    samples = [points[0]]
    for a, b in zip(points, points[1:]):
        steps = math.ceil(math.dist(a, b) / spacing)
        for i in range(1, steps + 1):
            samples.append([round(u + (v - u) * i / steps, 2) for u, v in zip(a, b)])
    return samples


def project(point, start, end):
    dx, dz = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dz)
    if length <= .001:
        return None
    t = max(0, min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dz) / length**2))
    return [start[0] + t * dx, start[1] + t * dz], [dx / length, dz / length]


def stops_for(route, stops):
    segments = []
    progress = 0
    for a, b in zip(route, route[1:]):
        segments.append((progress, a, b))
        progress += math.dist(a, b)
    selected = {}
    for stop in stops:
        aligned = []
        for distance, a, b in segments:
            hit = project(stop["veh"], a, b)
            if not hit:
                continue
            point, fwd = hit
            gap = math.dist(point, stop["veh"])
            if gap < 25 and sum(a * b for a, b in zip(stop["dir"], fwd)) > .65:
                aligned.append((gap, distance + math.dist(a, point)))
        if not aligned:
            continue
        gap, chainage = min(aligned)
        name = stop["name"]
        rank = (gap, chainage)
        if name not in selected or rank < selected[name][0]:
            selected[name] = (rank, stop)
    return [stop for _, stop in sorted(selected.values(), key=lambda item: item[0][1])]


def run_tile_pass(executor, task, *inputs):
    # Each worker reads and writes only its own mesh. The caller collects all
    # results in tile order before using any of the cross-tile data again.
    return executor.map(task, *inputs) if executor else map(task, *inputs)


def paint_tile(tile, path, packet, *, operation, size, step, root, frame):
    faces, draws, _ = operation(path, packet, tile, size, step, root / f'osm/candelaria_{tile}.osm',
                                lambda p: world_xz(p, frame), add_accessor, write_glb)
    return faces, draws


def apply_city_paint(output, indexed, packets, size, step, root, frame, executor=None):
    """Fit dividers first, then reserve the stop markings before placing arrows."""
    def run(operation):
        task = partial(paint_tile, operation=operation, size=size, step=step, root=root, frame=frame)
        paths = (output / spec['mesh'] for spec in indexed.values())
        work = run_tile_pass(executor, task, indexed, paths, (packets[t] for t in indexed))
        for spec, (faces, _) in zip(indexed.values(), work):
            spec['peakCellTriangles'] += max(0, faces)

    run(apply_lane_paint)
    apply_stop_markings(output, indexed, packets, size, step, root / 'osm',
                        lambda p: world_xz(p, frame), DOWNTOWN_BOUNDS, add_accessor, write_glb)
    run(apply_arrows)
    # Earlier repairs can remove entire draw calls. Count the finished GLB
    # primitives directly, reading only the JSON chunk of each compressed tile.
    for spec in indexed.values():
        with gzip.open(output / spec['mesh'], 'rb') as stream:
            length = struct.unpack_from('<I', stream.read(20), 12)[0]
            doc = json.loads(stream.read(length))
        parts = doc['meshes'][doc['nodes'][0]['mesh']]['primitives']
        spec['draws'] = len(parts)
        spec['triangles'] = sum(doc['accessors'][p['indices']]['count'] // 3 for p in parts)


def trim_tile_junctions(path, centers, lanes, *, size):
    _, junction_faces, junction_draws = trim_crossings(path, centers, lanes, size, add_accessor, write_glb)
    _, roadside_faces, roadside_draws = trim_landscaping(path, lanes, size, add_accessor, write_glb)
    _, lane_faces, lane_draws = trim_bus_lane_intrusions(path, lanes, size, add_accessor, write_glb)
    return junction_faces + roadside_faces + lane_faces, junction_draws + roadside_draws + lane_draws


def orient_tile_decks(path, *, size):
    _, soffits, soffit_draws = orient_road_surfaces(path, add_accessor, write_glb)
    _, seams, seam_draws = stitch_ramp_edges(path, add_accessor, write_glb)
    fit_santander_footbridge(path, size, add_accessor, write_glb)
    return soffits + seams, soffit_draws + seam_draws


def finish_tile_route(tile, path, packet, lanes, deck_lanes, gaps, shared, *, size):
    added, fill_draws = fix_route_gaps(path, gaps, size, add_accessor, write_glb)
    _, delta, route_draws = trim_driven_route(path, lanes, size, add_accessor, write_glb)
    if tile != CALLE_92_TILE:
        shift_piers(path, deck_lanes, packet['lanes'], write_glb)
    _, cleared, clearance_draws = trim_route_clearance(path, deck_lanes, size, add_accessor, write_glb)
    _, finished, finish_draws = finish_lanes(path, deck_lanes, size, add_accessor, write_glb)
    _, widened, edge_draws = trim_shared_lane_edges(path, lanes, size, add_accessor, write_glb)
    _, ramp, ramp_draws = trim_ramp_merge(path, size, add_accessor, write_glb)
    surfacing, surface_draws = fix_route_gaps(path, shared, size, add_accessor, write_glb, repair='lane')
    _, welded, weld_draws = weld_shared_pavement(path, size, add_accessor, write_glb)
    travel_lanes = deck_lanes + packet['lanes']
    _, cleared_travel, travel_draws = clear_paved_travel_lanes(path, travel_lanes, size, add_accessor, write_glb)
    _, resolved_pavement, resolved_draws = resolve_pavement_layers(path, add_accessor, write_glb)
    joined, join_draws = (close_santander_seam(path, size, add_accessor, write_glb)
                          if tile == SANTANDER_TILE else (0, 0))
    finish_road_markings(path, write_glb)
    lower_junction, lower_draws = 0, 0
    physics = None
    if tile == CALLE_92_TILE:
        _, lower_junction, lower_draws = trim_calle92_junctions(path, packet['lanes'], size, add_accessor, write_glb)
        fit_supports(path, packet, size, GROUND_STEP, add_accessor, write_glb, driven=deck_lanes)
        physics = packet['physics']
    faces = (added + delta + cleared + finished + widened + ramp + surfacing + welded
             + cleared_travel + resolved_pavement + joined + lower_junction)
    draws = (fill_draws + route_draws + clearance_draws + finish_draws + edge_draws
             + ramp_draws + surface_draws + weld_draws + travel_draws + resolved_draws + join_draws)
    return faces, draws, physics


@lru_cache(maxsize=1)
def tile_elevation(src, root):
    return load_elevation(src, root)


def finish_tile_pavement(path, packet, junctions, *, size, src, root):
    _, pavement_faces, pavement_draws = merge_carriageway_pavement(path, add_accessor, write_glb)
    _, overlay_faces, overlay_draws = clear_carriageway_overlays(path, size, add_accessor, write_glb)
    _, deck_faces, deck_draws = merge_deck_pavement(path, add_accessor, write_glb)
    _, divider_faces, divider_draws = clear_travel_dividers(path, packet['lanes'], size, add_accessor, write_glb)
    _, support_faces = clear_bridge_supports(path, packet, size, GROUND_STEP,
                                             add_accessor, write_glb, core=DOWNTOWN_BOUNDS)
    elevation = tile_elevation(src, root)
    terrain_faces, terrain_draws = fit_terrain(
        path, packet, GROUND_STEP, lambda x, z: elevation(x, z) + seam_adjustment(elevation, x, z),
        add_accessor, write_glb, core=DOWNTOWN_BOUNDS)
    _, paint_faces, paint_draws = clear_junction_paint(path, junctions, add_accessor, write_glb)
    faces = terrain_faces + pavement_faces + overlay_faces + deck_faces + divider_faces + paint_faces + support_faces
    draws = terrain_draws + pavement_draws + overlay_draws + deck_draws + divider_draws + paint_draws
    return faces, draws, packet['physics']


def clear_tile_dividers(path, *, size):
    _, faces, draws = clear_embedded_dividers(path, size, add_accessor, write_glb)
    return faces, draws


def fit_tile_busway_surfaces(tile, path, packet, *, size, root, frame):
    return apply_busway_surfaces(path, packet, tile, size, root / f'osm/candelaria_{tile}.osm',
                                 partial(world_xz, frame=frame), add_accessor, write_glb)


def write_checkpoint(destination, output, state):
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(output, destination / "corridor")
    write_json(destination / "packing.json", state)


def restore_checkpoint(source, output):
    state = read_json(source / "packing.json")
    if state.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported pack checkpoint format at {source}")
    shutil.copytree(source / "corridor", output)
    return state


def require_corridor_tiles(tiles, size, south, north):
    if len(tiles) < MIN_CORRIDOR_TILES:
        raise ValueError(f"expected at least {MIN_CORRIDOR_TILES} connector tiles, found {len(tiles)}")
    route_tiles = {f"{math.floor(x / size)}_{math.floor(z / size)}" for x, z in (*south, *north)}
    required = route_tiles | {SAN_MATEO_TILE, SEVEN_AUGUST_TILE}
    missing = sorted(required.difference(tiles))
    if missing:
        raise ValueError("missing route tiles: " + ", ".join(missing))


def build(args, *, executor=None, checkpoint=None, resume=None):
    src = args.input / "src/prep/corridor"
    if resume:
        state = restore_checkpoint(resume, args.output)
        print(f"Resuming final survey edits from {resume}.")
        finish_pack(args, state, load_elevation(src, args.input), executor)
        return
    contract = read_json(src / "contract.json")
    frame = contract["frame"]
    size = frame["tileMeters"]
    survey = read_json(args.input / "src/prep/in/mazuren-san-mateo.geojson")
    directions = {feature["id"]: [world_xz(p, frame) for p in feature["geometry"]["coordinates"]]
                  for feature in survey["features"] if feature["geometry"]["type"] == "LineString"}
    south = sample_route(directions["G46"])
    north = sample_route(directions["B46"])
    legacy = read_json(args.legacy_meta)
    elevation = load_elevation(src, args.input)
    output = args.output
    handoffs = {p.parent.name: read_json(p) for p in sorted((src / "tiles").glob("*/handoff.json"))}
    require_corridor_tiles(handoffs, size, south, north)
    output.mkdir(parents=True, exist_ok=True)
    collision = SurveyedCollision(args.input, frame, handoffs, DOWNTOWN_BOUNDS)
    indexed = {}
    packets = {}
    boarding = []
    peak_cell = 0
    triangles = 0
    lowest_ground = legacy["groundY"]
    ports = {tile: {p["id"]: p for p in doc["ports"]} for tile, doc in handoffs.items()}
    paired_ports = 0
    for tile, handoff in handoffs.items():
        if handoff["tile"] != tile or handoff["contractVersion"] != contract["version"]:
            raise ValueError(f"{tile}: handoff identity/contract mismatch")
        mesh_path = output / f"{tile}.glb.gz"
        x, z = tile_origin(tile, size)
        joins = busway_joins.profiles(tile, x, z,
            lambda gx, gz: elevation(gx, gz) + seam_adjustment(elevation, gx, gz))
        count, largest, draws = pack_mesh(src / "tiles" / tile, handoff, mesh_path,
                                         contract["triangleBudget"]["t0"], x, z, elevation, joins)
        triangles += count
        peak_cell = max(peak_cell, largest)
        ground = [[round(legacy["groundY"] + elevation(x + gx, z + gz)
                         + seam_adjustment(elevation, x + gx, z + gz), 3)
                   for gz in range(0, size + 1, GROUND_STEP)]
                  for gx in range(0, size + 1, GROUND_STEP)]
        lowest_ground = min(lowest_ground, *(min(column) for column in ground))
        physics = [collider for collider in handoff["colliders"] if collider["kind"] != "ground"]
        for collider in physics:
            adjust_height(collider["localCenter"], x, z, elevation)
        collision.apply(tile, physics)
        physics.extend(busway_joins.curb_colliders(joins, tile))
        for placement in handoff["placements"]:
            adjust_height(placement["localPosition"], x, z, elevation)
        for lane in handoff["lanes"]:
            for point in lane["localCenterline"]:
                adjust_height(point, x, z, elevation)
        station_names = {p["id"]: p["parameters"]["name"] for p in handoff["placements"]
                         if p["asset"] == "station.standard"}
        for stop in handoff["boarding"]:
            adjust_height(stop["vehiclePosition"], x, z, elevation)
            adjust_height(stop["doorPosition"], x, z, elevation)
            vx, _, vz = stop["vehiclePosition"]
            dx, _, dz = stop["doorPosition"]
            world = [round(x + vx, 2), round(z + vz, 2)]
            if -280 < world[0] < 240 and -815 < world[1] < 800:
                continue
            name = station_names.get(stop["station"])
            if name:
                yaw = stop["yaw"]
                boarding.append({"name": name, "short": name, "veh": world,
                                 "door": [round(x + dx, 2), round(z + dz, 2)],
                                 "dir": [math.sin(yaw), math.cos(yaw)], "yaw": yaw})
        connected = {}
        for port in handoff["ports"]:
            peer = ports.get(port["peer"], {}).get(port["id"])
            if peer and peer["peer"] == tile and all(peer.get(k) == v for k, v in port.items() if k != "peer"):
                point = list(port["world"])
                adjust_height(point, 0, 0, elevation)
                connected[port["id"]] = {**port, "world": point}
        paired_ports += len(connected)
        packets[tile] = {
            "physics": physics,
            "ground": ground,
            "lanes": [{**lane, "ports": [port if port in connected else None for port in lane["ports"]]}
                      for lane in handoff["lanes"]],
            "boarding": handoff["boarding"],
            "placements": handoff["placements"],
            "ports": list(connected.values()),
        }
        indexed[tile] = {"mesh": mesh_path.name, "data": f"{tile}.json",
                         "triangles": count, "draws": draws, "peakCellTriangles": largest}
    paths = {tile: output / spec['mesh'] for tile, spec in indexed.items()}
    print(f"Packed {len(indexed)} tiles. Trimming junctions and bus lanes.")
    zones = intersection_zones(packets, size)
    cuts = run_tile_pass(executor, partial(trim_tile_junctions, size=size), paths.values(),
                         (zones.get(tile, ()) for tile in indexed), (packets[tile]['lanes'] for tile in indexed))
    for spec, (faces, draws) in zip(indexed.values(), cuts):
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    fit_station_grades(packets, size, GROUND_STEP, DOWNTOWN_BOUNDS)
    changed_triangles = open_san_mateo(output / f"{SAN_MATEO_TILE}.glb.gz",
                                       packets[SAN_MATEO_TILE], add_accessor, write_glb)
    indexed[SAN_MATEO_TILE]["triangles"] += changed_triangles
    triangles_added, draws_added = repair_bridge_approach(output / f"{SEVEN_AUGUST_TILE}.glb.gz",
        packets, size, GROUND_STEP, add_accessor, write_glb)
    indexed[SEVEN_AUGUST_TILE]["triangles"] += triangles_added
    indexed[SEVEN_AUGUST_TILE]["draws"] += draws_added
    print("Orienting bridge decks and sampling route elevations.")
    deck_work = run_tile_pass(executor, partial(orient_tile_decks, size=size), paths.values())
    for spec, (faces, draws) in zip(indexed.values(), deck_work):
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    tracks = tracked_routes(output, packets, size, GROUND_STEP, (south, north),
                            DOWNTOWN_BOUNDS, legacy['groundY'])
    driven = route_lanes(tracks, packets, size)
    with_decks = route_lanes(tracks, packets, size, include_decks=True)
    gaps = footprint_sections(tracks, packets, size, osm=args.input / 'osm')
    shared = footprint_sections(tracks, packets, size, shared_pavement=True)
    print("Fitting traffic clearance and pavement along the sampled route.")
    route_work = run_tile_pass(
        executor, partial(finish_tile_route, size=size), indexed, paths.values(), packets.values(),
        (driven.get(tile, []) for tile in indexed), (with_decks.get(tile, []) for tile in indexed),
        (gaps.get(tile, []) for tile in indexed), (shared.get(tile, []) for tile in indexed))
    for tile, (faces, draws, physics) in zip(indexed, route_work):
        spec = indexed[tile]
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
        if physics is not None:
            packets[tile]['physics'] = physics
    if CALLE_127_TILE in indexed:
        spec = indexed[CALLE_127_TILE]
        faces, draws = repair_calle127_west(
            output / spec['mesh'], packets[CALLE_127_TILE], size, GROUND_STEP,
            args.input / f'osm/candelaria_{CALLE_127_TILE}.osm',
            lambda point: world_xz(point, frame), add_accessor, write_glb)
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    fit_corridor(output, packets, size, DOWNTOWN_BOUNDS)
    signage_path = src / 'signage-survey.json'
    signage = read_json(signage_path) if signage_path.exists() else {}
    for tile, survey in signage.items():
        spec = indexed[tile]
        osm = args.input / f'osm/candelaria_{tile}.osm'
        faces, draws, _ = apply_signage(
            output / spec['mesh'], packets[tile], tile, size, GROUND_STEP,
            osm, survey,
            lambda p: world_xz(p, frame), add_accessor, write_glb)
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    paving_path = src / 'paving-survey.json'
    if paving_path.exists():
        for tile, survey in read_json(paving_path).items():
            spec = indexed[tile]
            faces, draws = apply_paving(output / spec['mesh'], tile, size,
                                       args.input / f'osm/candelaria_{tile}.osm', survey,
                                       lambda p: world_xz(p, frame), add_accessor, write_glb)
            spec['triangles'] += faces
            spec['draws'] += draws
            triangles += faces
        bake_maps(output / 'textures')
    barrier_path = src / 'barrier-survey.json'
    if barrier_path.exists():
        for tile, survey in read_json(barrier_path).items():
            spec = indexed[tile]
            faces, draws, _ = apply_barriers(output / spec['mesh'], packets[tile], tile, size, GROUND_STEP,
                                             args.input / f'osm/candelaria_{tile}.osm', survey,
                                             lambda p: world_xz(p, frame), add_accessor, write_glb)
            spec['triangles'] += faces
            spec['draws'] += draws
            triangles += faces
        install_barrier_texture(args.input, output)
    clearance_path = src / 'lane-clearance-survey.json'
    if clearance_path.exists():
        for tile, survey in read_json(clearance_path).items():
            spec = indexed[tile]
            faces, draws, _ = apply_lane_clearance(
                output / spec['mesh'], packets[tile], tile, size, GROUND_STEP,
                args.input / f'osm/candelaria_{tile}.osm', survey,
                lambda p: world_xz(p, frame), add_accessor, write_glb)
            spec['triangles'] += faces
            spec['draws'] += draws
            triangles += faces
    print("Fitting terrain, pavement, bridge supports and junction paint.")
    # Junction samples read neighboring ground and lanes. Tile finishing
    # changes mesh geometry and the tile's physics, leaving those inputs fixed.
    project = partial(world_xz, frame=frame)
    locations = (tile_junctions(args.input / f'osm/candelaria_{tile}.osm', project, packets, tile, size, GROUND_STEP)
                 for tile in indexed)
    pavement = run_tile_pass(executor, partial(finish_tile_pavement, size=size, src=src, root=args.input),
                             paths.values(), packets.values(), locations)
    for tile, (faces, draws, physics) in zip(indexed, pavement):
        spec = indexed[tile]
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
        packets[tile]['physics'] = physics
    for tile, survey in signage.items():
        if 'longitudinal' not in survey:
            continue
        spec = indexed[tile]
        faces, draws, _ = apply_road_paint(
            output / spec['mesh'], packets[tile], tile, size, GROUND_STEP,
            args.input / f'osm/candelaria_{tile}.osm', survey['longitudinal'],
            lambda p: world_xz(p, frame), add_accessor, write_glb)
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    photographed = src / 'kartaview-survey.json'
    if photographed.exists():
        for tile, survey in read_json(photographed).items():
            spec = indexed[tile]
            faces, draws = apply_photographed_paving(
                output / spec['mesh'], packets[tile], tile, size, GROUND_STEP,
                args.input / f'osm/candelaria_{tile}.osm', survey,
                lambda p: world_xz(p, frame), add_accessor, write_glb)
            spec['triangles'] += faces
            spec['draws'] += draws
            triangles += faces
        bake_maps(output / 'textures', 'running-bond', 'clay')
        bake_maps(output / 'textures', 'grid', 'clay', 'A20')

    state = {
        "version": CHECKPOINT_VERSION,
        "frame": frame,
        "triangles": triangles,
        "peakCellTriangles": peak_cell,
        "pairedPorts": paired_ports,
        "packets": packets,
        "manifest": {
            "tileSize": size,
            "groundStep": GROUND_STEP,
            "lowestGround": lowest_ground,
            "landscape": LANDSCAPE,
            "tiles": indexed,
            "route": south,
            "reverseRoute": north,
            "stops": stops_for(south, boarding + legacy["stops"]),
            "reverseStops": stops_for(north, boarding + legacy["stops"]),
            "prefabs": {},
            "normalStart": [*legacy["spawn"]["pos"], legacy["spawn"]["yaw"]],
        },
    }
    if checkpoint:
        write_checkpoint(checkpoint, output, state)
        print(f"Saved the completed geometry passes to {checkpoint}.")
    finish_pack(args, state, elevation, executor)


def apply_city_tunnels(output, manifest, packets, root, frame):
    common = (output, manifest['tiles'], packets, manifest['tileSize'], manifest['groundStep'],
              root / 'osm', lambda p: world_xz(p, frame), add_accessor, write_glb)
    nqs_tunnels.apply_nqs_tunnels(*common, manifest)
    tunnel_calle26.apply_tunnels(*common)
    tunnel_busways.apply_tunnels(*common, manifest['reverseRoute'], manifest['route'])


def apply_city_bridges(output, manifest, packets, root, frame):
    project = lambda p: world_xz(p, frame)
    common = (output, manifest['tiles'], packets, manifest['tileSize'], manifest['groundStep'],
              root / 'osm', project, add_accessor, write_glb)
    footbridge_review.apply(*common)
    roads = road_bridge_review.apply(*common)
    supports = viaduct_review.apply(*common)
    viaduct_paving.apply(*common)
    nqs_calle26.apply(output, manifest, packets, root / 'osm', project, add_accessor, write_glb)
    calle105_landing.apply(*common)
    calle134_sidewalk.apply(*common)
    north_bridge_landings.apply(*common)
    transit_walkways.apply(*common)
    caracas_sidewalk.apply(*common)
    carrera13_sidewalks.apply(*common)
    bridge_walkway_ends.apply(*common)
    viaduct_review.clear_lane_fragments(output, manifest['tiles'], packets, manifest['tileSize'],
                                        add_accessor, write_glb)
    bridge_abutments.apply(*common, roads)
    campin_access.apply(*common)
    busway_joins.fit_nqs_guides(manifest, packets)
    carrera33.apply(*common)
    return roads, supports


def finish_pack(args, state, elevation, executor):
    output = args.output
    src = args.input / "src/prep/corridor"
    manifest = state["manifest"]
    indexed = manifest["tiles"]
    size, step = manifest["tileSize"], manifest["groundStep"]
    packets = state["packets"]
    frame = state["frame"]
    triangles = state["triangles"]
    paths = {tile: output / spec['mesh'] for tile, spec in indexed.items()}
    print("Applying mapped busway surfaces and final surveyed repairs.")
    dividers = run_tile_pass(executor, partial(clear_tile_dividers, size=size), paths.values())
    for spec, (faces, draws) in zip(indexed.values(), dividers):
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    supports_path = src / 'bridge-support-survey.json'
    if supports_path.exists():
        for tile, points in read_json(supports_path).items():
            spec = indexed[tile]
            _, faces = clear_bridge_supports(output / spec['mesh'], packets[tile], size, step,
                                             add_accessor, write_glb, core=DOWNTOWN_BOUNDS, surveyed=points)
            spec['triangles'] += faces
            triangles += faces
    layouts_path = src / 'bridge-interchange-layouts.json'
    if layouts_path.exists():
        for tile, layouts in read_json(layouts_path).items():
            spec = indexed[tile]
            faces = apply_interchange_layouts(output / spec['mesh'], packets[tile], size, step,
                                              layouts, add_accessor, write_glb)
            spec['triangles'] += faces
            triangles += faces
    busway = run_tile_pass(executor, partial(fit_tile_busway_surfaces, size=size, root=args.input, frame=frame),
                           indexed, paths.values(), packets.values())
    for spec, (faces, draws) in zip(indexed.values(), busway):
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    busway_layout_path = src / 'busway-layout-survey.json'
    if busway_layout_path.exists():
        for tile, layouts in read_json(busway_layout_path).items():
            if tile not in indexed:
                continue
            spec = indexed[tile]
            faces, draws = apply_busway_layout(
                output / spec['mesh'], packets[tile], tile, size, step,
                args.input / f'osm/candelaria_{tile}.osm', layouts,
                lambda p: world_xz(p, frame), add_accessor, write_glb)
            spec['triangles'] += faces
            spec['draws'] += draws
            triangles += faces
    if CASTELLANA_TILE in indexed:
        spec = indexed[CASTELLANA_TILE]
        faces, draws = repair_castellana_landings(
            output / spec['mesh'], args.input / f'osm/candelaria_{CASTELLANA_TILE}.osm', size,
            lambda p: world_xz(p, frame), elevation, add_accessor, write_glb)
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    if ALBINA_TILE in indexed:
        spec = indexed[ALBINA_TILE]
        faces, draws = repair_albina_footbridges(
            output / spec['mesh'], args.input / f'osm/candelaria_{ALBINA_TILE}.osm', size,
            lambda p: world_xz(p, frame), elevation, add_accessor, write_glb)
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    for tile in CAD_BRIDGE_TILES:
        if tile not in indexed:
            continue
        spec = indexed[tile]
        faces, draws = repair_cad_footbridge(
            output / spec['mesh'], args.input / f'osm/candelaria_{tile}.osm', tile, size,
            lambda p: world_xz(p, frame), elevation, packets[tile], add_accessor, write_glb)
        spec['triangles'] += faces
        spec['draws'] += draws
        triangles += faces
    final_supports = src / 'bridge-support-clearance.json'
    if final_supports.exists():
        for tile, points in read_json(final_supports).items():
            if tile not in indexed:
                continue
            spec = indexed[tile]
            _, faces = clear_bridge_supports(
                output / spec['mesh'], packets[tile], size, step, add_accessor, write_glb,
                core=DOWNTOWN_BOUNDS, surveyed=points, final_pass=True)
            spec['triangles'] += faces
            triangles += faces
    if CALLE150_TILE in indexed:
        spec = indexed[CALLE150_TILE]
        faces, _ = repair_calle150_footbridge(
            output / spec['mesh'], args.input / f'osm/candelaria_{CALLE150_TILE}.osm', size,
            lambda p: world_xz(p, frame), elevation, add_accessor, write_glb)
        spec['peakCellTriangles'] += max(0, faces)
    apply_city_paint(output, indexed, packets, size, step, args.input, frame, executor)
    if all(t in indexed for t in plaza_hoja.TILES):
        survey = plaza_hoja.survey(args.input / 'osm/candelaria_-2_3.osm', lambda p: world_xz(p, frame))
        for tile in plaza_hoja.TILES:
            spec = indexed[tile]
            faces, draws = plaza_hoja.restore_surface(output / spec['mesh'], tile, packets, size, step,
                                                      survey, add_accessor, write_glb)
            spec['triangles'] += faces
            spec['draws'] += draws
            spec['peakCellTriangles'] += max(0, faces)
    apply_city_tunnels(output, manifest, packets, args.input, frame)
    apply_city_bridges(output, manifest, packets, args.input, frame)
    project = partial(world_xz, frame=frame)
    calle39bis.apply(args.input, output, manifest, packets, project, add_accessor, write_glb)
    eldorado_approach.apply(args.input, output, manifest, packets, project, add_accessor, write_glb,
                           output.parent if (output.parent / 'world.glb').is_file() else None)
    street_location.build(args.input, output, manifest, project)
    triangles = sum(spec['triangles'] for spec in indexed.values())
    state['peakCellTriangles'] = max(spec['peakCellTriangles'] for spec in indexed.values())
    for tile, packet in packets.items():
        write_json(output / f"{tile}.json", packet)
    prefabs = {}
    if args.prefabs:
        for prefab in sorted(args.prefabs.glob("*.glb")):
            target = output / prefab.name
            if target.resolve() != prefab.resolve():
                target.write_bytes(prefab.read_bytes())
            prefabs[prefab.stem] = prefab.name
    basin = read_json(args.input / 'osm/dem_bogota.json')['basin']
    build_landscape(output / manifest['landscape'], basin, packets, size, step, add_accessor, write_glb)
    manifest['prefabs'] = prefabs
    write_json(output / "index.json", manifest)
    print(f"{len(indexed)} tiles, {triangles:,} static triangles total, {state['peakCellTriangles']:,} peak cell, "
          f"{state['pairedPorts'] // 2} paired ports, {len(manifest['reverseStops'])} northbound stop poses, "
          f"start {manifest['normalStart']}")


if __name__ == "__main__":
    if sys.byteorder != "little":
        sys.exit("tile packer expects a little-endian host")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("legacy_meta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefabs", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Number of independent tile workers")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--checkpoint", type=Path, help="Save pack state before final survey edits")
    recovery.add_argument("--resume", type=Path, help="Read pack state from a saved checkpoint")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    recovery_path = args.checkpoint or args.resume
    if recovery_path:
        checkpoint_path, output_path = recovery_path.resolve(), args.output.resolve()
        if (checkpoint_path == output_path or checkpoint_path in output_path.parents
                or output_path in checkpoint_path.parents):
            parser.error("checkpoint and output must use separate directories")
        if args.checkpoint and checkpoint_path.exists():
            parser.error("checkpoint must be a new directory")
        if args.resume and not (checkpoint_path / "packing.json").is_file():
            parser.error("resume requires a completed checkpoint")
        if args.resume and output_path.exists():
            parser.error("resume requires a new output directory")
    with ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else nullcontext() as executor:
        build(args, executor=executor, checkpoint=args.checkpoint, resume=args.resume)
