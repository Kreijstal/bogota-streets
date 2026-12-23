"""Refine both landings of the Universidad Nacional footbridge on the packed NQS world."""

import math
import shutil
import tempfile
from argparse import ArgumentParser
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import shapely as sh
import unal_materials
import unal_square as sq
import unal_steel
from intersection_surfaces import mesh_arrays
from lane_finish import append_geometry
from legacy_road_surfaces import compact_legacy_buffers
from nqs_tunnels import surveyed_paths
from pack_tiles import (
    add_accessor,
    load_elevation,
    read_glb,
    read_json,
    seam_adjustment,
    world_xz,
    write_glb,
    write_json,
)
from tunnel_calle26 import cut_faces
from unal_frontages import FRAME, GLASS, ROOF, WALL, Frontage
from unal_plaza import PLAZA, Plaza
from unal_sidewalk import (
    CONCRETE,
    LEAVES,
    MARK,
    METAL,
    PAVING,
    ROOT,
    SOURCE,
    Model,
    cell_audit,
    matrices,
    write_part,
)
from unal_square import EAST, RANGES, WEST, street
from unal_steel import fittings, west_sign

KEY = "unalCrossing"
CELLS = (*RANGES, sq.NORTH)
SOURCES = {
    "version": 3,
    "mapillary": [
        "595271603652999",
        "1201920538531771",
        "369611071123642",
        "279543740569271",
    ],
    "osmWays": [
        "188699718",
        "188699723",
        "1565653822",
        "553412189",
        "1226004549",
        "24323009",
        "89759875",
        "89759909",
        "1276259067",
        "1276259069",
    ],
    "survey": "src/prep/in/unal-crossing.json",
}
OLD = [(59.35, -94.785), (61.02448, -116.10689), (51.91636, -60.53640), (56.70302, -77.06690)]


class Survey:
    def __init__(self, assets, contract):
        self.data = read_json(ROOT / SOURCES["survey"])
        self.obstacles = []
        self.fronts = [Frontage(int(k[-3:]), r) for k, r in sorted(self.data["lots"].items())]
        self.dem = load_elevation(SOURCE, ROOT)
        project = partial(world_xz, frame=contract["frame"])
        paths = surveyed_paths(ROOT / "osm/candelaria_0_-1.osm", SOURCES["osmWays"], project)
        self.ramp = paths["188699718"]
        island = sh.Polygon(paths["1565653822"])
        for z in range(-154, 68):
            if island.boundary.distance(sh.Point(sq.side(z), z)) > 4.6:
                raise ValueError(f"Check plaza outline at {z}")
        self.trees = []
        self.edges = {}
        # The old streets cross cell boundaries. Use their actual edge
        # triangles to remove pavement intruding into the junctions.
        asphalt = []
        for cell in CELLS:
            if cell == WEST:
                continue
            doc, raw = read_glb(assets / f"chunks/t0/{cell}.glb")
            for n in cell_audit.draw_nodes(doc):
                if "mesh" not in n or n["extras"].get("group") != "roads":
                    continue
                for part in doc["meshes"][n["mesh"]]["primitives"]:
                    if doc["materials"][part["material"]]["name"] == "m5":
                        v, ix = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
                        asphalt.extend(sh.polygons(v[ix][:, :, [0, 2]]))
        self.asphalt = sh.union_all(asphalt)
        area = sh.Polygon(
            [
                (35, -170),
                (70.8, -164),
                (71, -154),
                (54, -86),
                (53, -42),
                (44, 2),
                (33.4, 71),
                (25, 74),
                (16, 73),
                (25, -80),
            ]
        )
        self.junctions = self.asphalt.intersection(area).buffer(0.012)
        for cell, (a, b) in RANGES.items():
            doc, raw = read_glb(assets / f"chunks/t0/{cell}.glb")
            road = []
            for n in cell_audit.draw_nodes(doc):
                if "mesh" not in n or n["extras"].get("group") != "roads":
                    continue
                for part in doc["meshes"][n["mesh"]]["primitives"]:
                    if doc["materials"][part["material"]]["name"] == "m6":
                        v, _ = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
                        road.extend(v[:, :3])
            road = np.array(road)
            zz = np.arange(a, b + 1, 4)
            extreme = np.min if cell == WEST else np.max
            xx = [extreme(road[road[:, 2] == z, 0]) for z in zz]
            self.edges[cell] = (zz, xx)
        for z in range(*sq.PAVED, 2):
            x = sum(street(z)) / 2
            if paths["188699723"].distance(sh.Point(x, z)) > 2.65:
                raise ValueError("Check Carrera 30 alignment")
        if self.ramp.distance(sh.Point(43, -140)) > 0.5:
            raise ValueError("Check ramp alignment")

    def edge(self, cell, z):
        return float(np.interp(z, *self.edges[cell]))

    def height(self, x, z):
        return self.dem(x, z) + seam_adjustment(self.dem, x, z)


def relocate(meta, instances, survey):
    caps = matrices(meta, instances, "railing top cap")
    x, z = caps[:, 12], caps[:, 14]
    ends = ((x > 36) & (x < 45) & (z > -142) & (z < -115)) | ((x < -31) & (x > -39) & (z > -159) & (z < -132))
    caps[ends, :4] *= 0.51
    caps[ends, 4:8] *= 0.68
    survey.caps = caps[ends]
    for cell in RANGES:
        if cell != WEST:
            survey.trees.extend(Plaza(survey, cell, 2).trees)
    for rec in meta["inst"]:
        if rec["group"] == "people":
            for m in matrices(meta, instances, rec["name"]):
                x, y, z = m[12:15]
                if abs(y - 0.2) > 0.01:
                    continue
                if 17 < x < 58 and -160 < z < 80:
                    cell = f"0_{math.floor(z / 80)}"
                    edge = survey.edge(cell, z)
                    if edge < x < sq.side(z) + 1.15:
                        m[12] = np.clip(x, edge + 0.59, sq.side(z) - 0.62)
                        for tx, tz, _, _ in survey.trees:
                            if abs(tx - m[12]) < 0.95 and abs(tz - z) < 0.95:
                                m[12] = tx + (1.33 if tx - edge < 2 else -1.33)
                        m[13] = survey.height(m[12], z) + sq.grade(z, 0.34)
                if 35 < x < 40 and -169 < z <= -160:
                    m[13] = survey.height(x, z) + 0.146
                if -34 < x < -26 and -126 < z < -110:
                    m[12] = survey.edge(WEST, z) - 2.4
                    m[13] = 0.34
        # The old frontage poles were inside the new facade. Move their
        # crossarms with the shaft, keeping both clear of the service lane.
        if rec["name"] in ("utility pole", "utility crossarm"):
            for m in matrices(meta, instances, rec["name"]):
                x, _, z = m[12:15]
                if (abs(x - 61.06) < 0.15 and abs(z + 132.29) < 0.15) or (
                    abs(x - 55.90) < 0.15 and abs(z + 104.18) < 0.15
                ):
                    m[12] = street(z)[1] + 0.58


def old_face(f):
    x, _y, z = f[:, :, :3].mean(axis=1).T
    top = f[:, :, 1].max(axis=1)
    return (
        ((x < 67.2) & (x > 51) & (z < -84.9) & (z > -105) & np.isclose(top, 12.5))
        | ((x < 65.6) & (x > 56) & (z < -110) & (z > -122) & np.isclose(top, 7.5))
        | ((x > 45) & (x < 66) & (z < -48) & (z > -88) & np.isclose(top, 9.5))
    )


def service_lanes(survey):
    """The two sides of way 188699723, ending at the existing junction approaches."""
    for north in (False, True):
        points = []
        for z in range(sq.PAVED[0], sq.PAVED[1] + 1, 2):
            a, b = street(z)
            x = a + (b - a) * (0.75 if north else 0.25)
            level = sq.grade(z, 0.17)
            points.append([round(x, 3), z, round(level + survey.height(x, z), 3)])
        if north:
            points.reverse()
        yield {"pts": points, "lane": 0, "osmWay": "188699723"}


def strip(doc, raw, data, stats, tier, survey):
    # Clip sidewalks in world coordinates, including the thin strips that
    # were drawn *across* Carrera 30 and both adjoining side roads.
    legacy_walks = sh.Polygon(
        [
            (35, -162.35),
            (60, -158.6),
            (69, -156.5),
            (68, -150),
            (55, -86),
            (53, -51.42),
            (47.2, -51),
            (46.99, -42),
            (43.21, -41),
            (36.6, 1),
            (25.65, 68),
            (25.8, 73.85),
            (21.5, 80),
            (17, 80),
            (24, -28),
            (26, -80),
            (28, -160),
        ]
    ).union(survey.junctions)
    for n in cell_audit.draw_nodes(doc):
        cell = n.get("extras", {}).get("chunk")
        if cell not in CELLS or "mesh" not in n:
            continue
        group = n["extras"]["group"]
        if cell == sq.CENTRAL and group == "vehicles":
            # TierManager.removeBakedVehicles discards these still-scene
            # copies on every load. Only the live lane traffic is rendered.
            for part in doc["meshes"][n["mesh"]]["primitives"]:
                stats[group] -= (
                    doc["accessors"][part.get("indices", part["attributes"]["POSITION"])]["count"] // 3
                )
            del n["mesh"]
            continue
        if group == "bridges" and cell not in (WEST, EAST):
            continue
        if group not in ("roads", "buildings", "bridges"):
            continue
        mesh = doc["meshes"][n["mesh"]]
        for part in list(mesh["primitives"]):
            name = doc["materials"][part["material"]]["name"]
            if name == LEAVES and cell == WEST and n["extras"].get(MARK):
                # Include height in the campus canopy UVs so the texture does
                # not streak down the vertical sides of the crown.
                v, _ = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
                x, y, z = v[:, :3].T
                uv = np.column_stack((x + 0.31 * z, y + 0.74 * z)).astype("<f4") / 3.0
                part["attributes"]["TEXCOORD_0"] = add_accessor(doc, data, uv, 5126, len(uv), "VEC2", 34962)
                continue
            if group == "bridges" and (tier == 2 or name != "m16"):
                continue
            if group == "roads" and name not in ("m5", "m10", "m11", "m12", "m13"):
                continue
            if group == "buildings" and cell not in (EAST, sq.CENTRAL):
                continue
            v, ix = mesh_arrays(doc, raw, part, np.ones(3), np.zeros(3))
            f = v[ix]
            if group == "bridges":
                keep = unal_steel.plate_sides(f)
            elif group == "roads":
                if cell == WEST:
                    area = sh.box(-35, RANGES[WEST][0], -23, RANGES[WEST][1])
                elif name == "m5":
                    # Retain asphalt around the flared junction mouths. The
                    # service road belongs to 0_-2 even where it crosses -80.
                    if cell != EAST:
                        continue
                    area = sh.box(28, sq.PAVED[0], 70, sq.PAVED[1])
                else:
                    area = legacy_walks
                keep = cut_faces(f, area, np.zeros(2))
                if keep is None:
                    continue
            else:
                removed = old_face(f)
                if not removed.any():
                    continue
                # Keep all vertex attributes, particularly the facade atlas tints.
                indices = ix[~removed].astype("<u2")
                part["indices"] = add_accessor(doc, data, indices, 5123, indices.size, "SCALAR", 34963)
                stats[group] -= int(removed.sum())
                continue
            stats[group] += len(keep) - len(ix)
            if not len(keep):
                mesh["primitives"].remove(part)
            else:
                append_geometry(
                    doc,
                    data,
                    part,
                    keep.reshape(-1, 8),
                    np.zeros(3),
                    np.ones(3),
                    add_accessor,
                )
        if not mesh["primitives"]:
            del n["mesh"]


def fit_physics(doc, meta, survey, obstacles):
    root = next(n for n in doc["nodes"] if n.get("name") == "transmilenio_world")
    previous = []
    for n in doc["nodes"]:
        if n.get("name") != "building":
            continue
        x, _y, z = n["translation"]
        if min(math.dist((x, z), p) for p in OLD) < 0.01:
            previous.append((x, z))
            n.pop("extras")
            n["name"] = "retired"
    if len(previous) != len(OLD):
        raise ValueError("Review old east frontage bodies")
    meta["legacyBuildingFootprints"] = [
        r
        for r in meta["legacyBuildingFootprints"]
        if min(math.dist(r["position"][::2], p) for p in previous) > 0.01
    ]
    for node in [*obstacles, *(front.collision() for front in survey.fronts)]:
        root["children"].append(len(doc["nodes"]))
        doc["nodes"].append(node)


def texture(doc, mat, name):
    mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(doc["textures"])}
    doc["textures"].append({"sampler": 0, "source": len(doc["images"])})
    doc["images"].append({"uri": "corridor/textures/" + name})


def material(doc, name, tier):
    mats = doc["materials"]
    for i, mat in enumerate(mats):
        if mat.get("name") == name:
            return i
    if tier < 2:
        mat = {"name": name}
    else:
        source = {
            WALL: CONCRETE,
            FRAME: METAL,
            ROOF: "m28",
            GLASS: METAL,
            PLAZA: PAVING,
        }[name]
        mat = deepcopy(next(m for m in mats if m.get("name") == source))
        mat["name"] = name
        pbr = mat["pbrMetallicRoughness"]
        if name == GLASS:
            pbr.pop("baseColorTexture", None)
            pbr.update(roughnessFactor=0.24, metallicFactor=0.09)
            mat["emissiveFactor"] = [0.028, 0.041, 0.054]
        if name in (WALL, FRAME):
            texture(doc, mat, unal_materials.STUCCO)
            mat["emissiveFactor"] = [0.017, 0.017, 0.017]
        if name == PLAZA:
            texture(doc, mat, "A25_adoquin_rectangular_albedo.jpg")
    mats.append(mat)
    return len(mats) - 1


def pack(path, dest, survey, tier, meta):
    doc, raw = read_glb(path)
    if KEY in doc.get("extras", {}):
        raise ValueError("Mixed versions of the crossing")
    data = bytearray(raw)
    stats = meta["tiers"]["stats"][f"T{tier}"]
    strip(doc, raw, data, stats, tier, survey)
    scene = doc["scenes"][doc.get("scene", 0)]["nodes"]
    if tier == 2:
        scene = next(n for n in doc["nodes"] if n.get("name") == "world_visual")["children"]
    obstacles = []
    for cell in RANGES:
        if tier != 2 and path.stem != cell:
            continue
        square = Plaza(survey, cell, tier)
        square.paving()
        square.furniture()
        if cell == WEST:
            west_sign(square)
        if tier == 0:
            obstacles.extend(square.bodies)
        frames = Model(survey, tier)
        for front in survey.fronts:
            if cell == (sq.CENTRAL if front.lot in (7, 8) else EAST):
                front.build(frames)
        bridge = Model(survey, tier)
        if cell in (EAST, WEST):
            fittings(bridge, cell)
            unal_steel.rail_details(bridge, survey.caps, cell)
        for model, group in (
            (square, "roads"),
            (frames, "buildings"),
            (bridge, "bridges"),
        ):
            for name, faces in model.parts.items():
                index = material(doc, name, tier)
                stats[group] += write_part(doc, data, scene, cell, name, index, faces, group, marker=KEY)
    if tier == 2:
        for mat in doc["materials"]:
            if mat.get("name") == PAVING:
                texture(doc, mat, unal_materials.PAVERS)
            if mat.get("name") == LEAVES:
                texture(doc, mat, unal_materials.FOLIAGE)
        fit_physics(doc, meta, survey, survey.obstacles)
    elif tier == 0:
        survey.obstacles.extend(obstacles)
    doc.setdefault("extras", {})[KEY] = SOURCES
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_glb(dest, doc, compact_legacy_buffers(doc, data), compress=False)


def install(assets):
    contract = read_json(SOURCE / "contract.json")
    meta = read_json(assets / "world_meta.json")
    if KEY in meta:
        if meta[KEY] != SOURCES:
            raise ValueError("Rebuild the plaza from the pre-crossing NQS assets")
        return
    if MARK not in meta:
        from unal_sidewalk import install as sidewalk

        sidewalk(assets)
        meta = read_json(assets / "world_meta.json")
    survey = Survey(assets, contract)
    instances = np.fromfile(assets / "world_inst.bin", "<f4")
    relocate(meta, instances, survey)
    meta["lanes"].extend(service_lanes(survey))
    cells = {c["cell"]: c for c in meta["tiers"]["cells"]}
    with tempfile.TemporaryDirectory(dir=assets) as stage:
        folder = Path(stage)
        for tier in range(3):
            files = ["world.glb"] if tier == 2 else [f"chunks/t{tier}/{k}.glb" for k in CELLS]
            for filename in files:
                dest = folder / filename
                pack(assets / filename, dest, survey, tier, meta)
                doc, _ = read_glb(dest)
                if tier == 2:
                    for cell in CELLS:
                        total = sum(
                            doc["accessors"][p.get("indices", p["attributes"]["POSITION"])]["count"] // 3
                            for n in cell_audit.draw_nodes(doc)
                            if n.get("extras", {}).get("chunk") == cell and "mesh" in n
                            for p in doc["meshes"][n["mesh"]]["primitives"]
                        )
                        if total > contract["triangleBudget"]["t2"]:
                            raise ValueError(
                                f"{cell} has {total} triangles and exceeds the world triangle budget"
                            )
                    meta["tiers"]["worldBytes"] = dest.stat().st_size
                else:
                    c = cells[dest.stem]
                    if dest.stem == sq.CENTRAL and "vehicles" in c["groups"]:
                        c["groups"].remove("vehicles")
                    count = cell_audit.count_triangles(doc)
                    if count > contract["triangleBudget"][f"t{tier}"]:
                        raise ValueError(f"{filename} has {count} triangles and exceeds its triangle budget")
                    c["tris"][tier] = count
                    c["bytes"][tier] = dest.stat().st_size
                    print(filename, c["tris"][tier])
        unal_materials.bake(folder / "corridor/textures")
        instances.tofile(folder / "world_inst.bin")
        meta[KEY] = SOURCES
        write_json(folder / "world_meta.json", meta)
        for path in folder.rglob("*"):
            if path.is_file():
                dest = assets / path.relative_to(folder)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    shutil.copymode(dest, path)
                path.replace(dest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    install(parser.parse_args().assets)
