#!/usr/bin/env python3
"""High-fidelity street-level & low-drone Bogotá Cycles preview renderer.

Matches scene_game.html's visual fidelity:
  - Procedural Bogotá facades (FAC.brick, FAC.conc, FAC.uni, FAC.house with windows,
    shopfronts, curtains, signage, and weathering) + bump/normal relief
  - Concrete TransMilenio busway slabs (tire tracks + slab joints) + weathered asphalt + grass
  - Real 3D curbs, busway separators, footbridges with yellow handrails, trees, rooftop tanks
  - Detailed architectural TransMilenio stations (columns, louvres, glass doors, red fascia)
  - Real GLB vehicles (game/build/assets/bus.glb, sitp_bus.glb, taxi_hatch.glb, taxi_sedan.glb, suv.glb)
  - Real sb/assets/sky.hdr HDRI lighting + Cerros Orientales mountain range backdrop

Run headless:
  blender --background --python src/prep/corridor/render_candelaria_district.py
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src" / "tools" / "corridor"))
from build_candelaria_tiles import DEMSampler, stable_hash
from calle45_canopy import NAME as CALLE45_CANOPY, WAY as CALLE45_FOOTBRIDGE, model as calle45_canopy_model
from station_rooflights import FRAME, PANEL, ROOF_FINISH, rooflight_quads

TILES_DIR = Path(__file__).resolve().parent / "tiles"
ASSETS_DIR = ROOT / "sb" / "assets"
GAME_ASSETS = ROOT / "game" / "build" / "assets"
PAVER_TEXTURES = GAME_ASSETS / "corridor" / "textures"
STATION_GLB = ROOT / "src" / "prep" / "in" / "station.glb"
DEM_PATH = ROOT / "osm" / "dem_bogota.json"
OUT_DIR = TILES_DIR / "previews"
TEX_CACHE = OUT_DIR / "tex_cache"

REF_OX, REF_OZ = 0.0, 0.0
DEM_DATA = json.loads(DEM_PATH.read_text(encoding="utf-8")) if DEM_PATH.exists() else None
CORRIDOR_DEM = DEMSampler(DEM_PATH)


def dem_elev_at(wx: float, wz: float) -> float:
    if DEM_DATA is None:
        return 0.0
    b = DEM_DATA["basin"]
    fx = (wx - b["x0"]) / b["stepM"]
    fz = (wz - b["z0"]) / b["stepM"]
    nx, nz = b["nx"], b["nz"]
    x0 = max(0, min(nx - 2, int(math.floor(fx))))
    z0 = max(0, min(nz - 2, int(math.floor(fz))))
    tx = max(0.0, min(1.0, fx - x0))
    tz = max(0.0, min(1.0, fz - z0))
    ev = b["elevRel"]
    return (ev[z0 * nx + x0] * (1 - tx) + ev[z0 * nx + x0 + 1] * tx) * (1 - tz) + (ev[(z0 + 1) * nx + x0] * (1 - tx) + ev[(z0 + 1) * nx + x0 + 1] * tx) * tz


def stable_h(key: str) -> float:
    return int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:4], "little") / 0xFFFFFFFF


def discover_all_tiles() -> dict[str, tuple[float, float]]:
    out = {}
    for hp in sorted(TILES_DIR.glob("*/handoff.json")):
        tid = hp.parent.name
        tx, tz = (int(v) for v in tid.split("_"))
        out[tid] = (tx * 640.0, tz * 640.0)
    return out


def world_to_blender(wx: float, wy: float, wz: float) -> Vector:
    return Vector((wx - REF_OX, -(wz - REF_OZ), wy))


def srgb_to_lin(hex_str: str):
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals] + [1.0]


def make_catalog_materials() -> dict[str, bpy.types.Material]:
    # (path, scale_u, scale_v, tint, roughness, bump_strength, bump_dist)
    recipes = {
        "road.asphalt": (TEX_CACHE / "tx_asph.png", 1.0 / 6.0, 1.0 / 6.0, "#FFFFFF", 0.86, 0.22, 0.04),
        "road.trunk": (TEX_CACHE / "tx_asph.png", 1.0 / 7.0, 1.0 / 7.0, "#EAEAEF", 0.84, 0.20, 0.04),
        "road.cycleway": (TEX_CACHE / "tx_asph.png", 1.0 / 5.0, 1.0 / 5.0, "#D1CFCC", 0.84, 0.12, 0.02),
        "road.busway": (TEX_CACHE / "tx_bus.png", 1.0, 1.0, "#FFFFFF", 0.78, 0.16, 0.03),
        "road.curb": (ASSETS_DIR / "concrete_floor_worn_001.jpg", 1.0 / 3.0, 1.0 / 3.0, "#EBE7DF", 0.86, 0.20, 0.03),
        "barrier.masonry": (ASSETS_DIR / "red_brick_03.jpg", 1.0 / 1.05, 1.0 / 1.05, "#FFFFFF", .86, .23, .008),
        "road.separator": (ASSETS_DIR / "concrete_floor_worn_001.jpg", 1.0 / 3.0, 1.0 / 3.0, "#D8D4CC", 0.86, 0.22, 0.03),
        "road.tactile": (ASSETS_DIR / "concrete_floor_worn_001.jpg", 1.0 / 3.0, 1.0 / 3.0, "#E4CC98", 0.84, 0.24, 0.03),
        "bridge.deck": (ASSETS_DIR / "concrete_floor_worn_001.jpg", 1.0 / 3.0, 1.0 / 3.0, "#D4D1C9", 0.86, 0.18, 0.03),
        "bridge.footdeck": (ASSETS_DIR / "concrete_pavement.jpg", 1.0 / 2.5, 1.0 / 2.5, "#DCDCD8", 0.82, 0.18, 0.02),
        "ground.pavement": (ASSETS_DIR / "concrete_pavement.jpg", 1.0 / 3.2, 1.0 / 3.2, "#B5B2AA", 0.90, 0.18, 0.03),
        "ground.sidewalk": (ASSETS_DIR / "concrete_pavers.jpg", 1.0 / 2.4, 1.0 / 2.4, "#DCDAD4", 0.86, 0.22, 0.03),
        "ground.paversA25": (PAVER_TEXTURES / "A25_adoquin_rectangular_albedo.jpg", 1., 1., "#FFFFFF", .86, 0., 0.),
        "ground.brickPavers": (TEX_CACHE / "tx_terra.png", 1.0 / 2.5, 1.0 / 2.5, "#FFFFFF", 0.84, 0.24, 0.03),
        "ground.grass": (TEX_CACHE / "tx_grass.png", 1.0 / 11.0, 1.0 / 11.0, "#FFFFFF", 0.94, 0.35, 0.06),
        "ground.dirt": (ASSETS_DIR / "withered_grass.jpg", 1.0 / 6.0, 1.0 / 6.0, "#7C6850", 0.96, 0.28, 0.05),
        "building.brick": (TEX_CACHE / "fac_brick.png", 1.0 / 12.8, 1.0 / 25.6, "#FFFFFF", 0.80, 0.22, 0.04),
        "building.concrete": (TEX_CACHE / "fac_conc.png", 1.0 / 12.8, 1.0 / 25.6, "#FFFFFF", 0.78, 0.18, 0.04),
        "building.house": (TEX_CACHE / "fac_house.png", 1.0 / 12.8, 1.0 / 25.6, "#F8F2E4", 0.84, 0.18, 0.04),
        "building.university": (TEX_CACHE / "fac_uni.png", 1.0 / 12.8, 1.0 / 25.6, "#FFFFFF", 0.80, 0.16, 0.04),
        "building.roof": (ASSETS_DIR / "concrete_floor_worn_001.jpg", 1.0 / 16.0, 1.0 / 16.0, "#9E9B94", 0.90, 0.22, 0.04),
    }
    solid_colors = {
        "road.marking": ("#DFDDD5", 0.65, 0.0),
        "road.paint.white": ("#FEFEFE", .84, 0.),
        "road.paint.yellow": ("#FFCC29", .84, 0.),
        "sign.red": ("#ED3237", .84, 0.),
        "sign.black": ("#373435", .84, 0.),
        "sign.galvanized": ("#9AA0A4", .58, .24),
        "barrier.iron": ("#343A3E", .62, .40),
        "station.floor": ("#2C3035", 0.80, 0.05),
        "station.louvre": ("#94999E", 0.45, 0.45),
        "station.steel": ("#A4A9AE", 0.40, 0.65),
        "station.yellow": ("#E5B200", 0.45, 0.05),
        "station.red": ("#C8181E", 0.38, 0.10),
        "station.glass": ("#4B7D92", 0.08, 0.15),
    }

    img_cache = {}
    mats = {}

    for key, (img_path, su, sv, tint, rough, bump_s, bump_d) in recipes.items():
        mat = bpy.data.materials.new(key)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = rough
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        p_str = str(img_path)
        if p_str not in img_cache:
            img_cache[p_str] = bpy.data.images.load(p_str) if img_path.exists() else None
        img = img_cache[p_str]
        if img is not None:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            if key in ("building.brick", "building.concrete"):
                # Prevent ground-floor shopfronts (v in 0..3.2m) from repeating on floor 9+ (v >= 25.6m)!
                # For v < 3.2: v_tex = v / 25.6; for v >= 3.2: v_tex = 0.125 + ((v - 3.2) mod 22.4) / 25.6
                sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
                u_mul = nt.nodes.new("ShaderNodeMath")
                u_mul.operation = "MULTIPLY"
                u_mul.inputs[1].default_value = su
                v_sub = nt.nodes.new("ShaderNodeMath")
                v_sub.operation = "SUBTRACT"
                v_sub.inputs[1].default_value = 3.2
                v_mod = nt.nodes.new("ShaderNodeMath")
                v_mod.operation = "FLOORED_MODULO"
                v_mod.inputs[1].default_value = 22.4
                v_add = nt.nodes.new("ShaderNodeMath")
                v_add.operation = "ADD"
                v_add.inputs[1].default_value = 3.2
                is_up = nt.nodes.new("ShaderNodeMath")
                is_up.operation = "GREATER_THAN"
                is_up.inputs[1].default_value = 3.2
                mix_v = nt.nodes.new("ShaderNodeMix")
                mix_v.data_type = "FLOAT"
                v_div = nt.nodes.new("ShaderNodeMath")
                v_div.operation = "MULTIPLY"
                v_div.inputs[1].default_value = sv
                comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
                nt.links.new(tc.outputs["UV"], sep_uv.inputs["Vector"])
                nt.links.new(sep_uv.outputs["X"], u_mul.inputs[0])
                nt.links.new(sep_uv.outputs["Y"], v_sub.inputs[0])
                nt.links.new(v_sub.outputs["Value"], v_mod.inputs[0])
                nt.links.new(v_mod.outputs["Value"], v_add.inputs[0])
                nt.links.new(sep_uv.outputs["Y"], is_up.inputs[0])
                nt.links.new(is_up.outputs["Value"], mix_v.inputs["Factor"])
                nt.links.new(sep_uv.outputs["Y"], mix_v.inputs[2])
                nt.links.new(v_add.outputs["Value"], mix_v.inputs[3])
                nt.links.new(mix_v.outputs[0], v_div.inputs[0])
                nt.links.new(u_mul.outputs["Value"], comb_uv.inputs["X"])
                nt.links.new(v_div.outputs["Value"], comb_uv.inputs["Y"])
                nt.links.new(comb_uv.outputs["Vector"], tex.inputs["Vector"])
            else:
                mp = nt.nodes.new("ShaderNodeMapping")
                mp.inputs["Scale"].default_value = (su, sv, 1.0)
                nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
                nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
            if key == "building.house":
                # Authentic Bogotá barrio variety: per-block warm plaster tints (cream, ochre, soft terracotta, sand, pale blue-grey)
                geom_h = nt.nodes.new("ShaderNodeNewGeometry")
                vor_h = nt.nodes.new("ShaderNodeTexVoronoi")
                vor_h.inputs["Scale"].default_value = 0.042
                ramp_h = nt.nodes.new("ShaderNodeValToRGB")
                ramp_h.color_ramp.elements[0].position = 0.0
                ramp_h.color_ramp.elements[0].color = srgb_to_lin("#E6C3A3")  # warm terracotta plaster
                ramp_h.color_ramp.elements[1].position = 1.0
                ramp_h.color_ramp.elements[1].color = srgb_to_lin("#F6F1E6")  # warm Bogotá cream
                eh1 = ramp_h.color_ramp.elements.new(0.24)
                eh1.color = srgb_to_lin("#EDD8B4")  # ochre/mustard plaster
                eh2 = ramp_h.color_ramp.elements.new(0.48)
                eh2.color = srgb_to_lin("#E5E1D8")  # warm stucco grey
                eh3 = ramp_h.color_ramp.elements.new(0.72)
                eh3.color = srgb_to_lin("#D8E0E4")  # pale highland blue-grey
                sep_vh = nt.nodes.new("ShaderNodeSeparateColor")
                mix_h = nt.nodes.new("ShaderNodeMix")
                mix_h.data_type = "RGBA"
                mix_h.blend_type = "MULTIPLY"
                mix_h.inputs["Factor"].default_value = 0.92
                nt.links.new(geom_h.outputs["Position"], vor_h.inputs["Vector"])
                nt.links.new(vor_h.outputs["Color"], sep_vh.inputs["Color"])
                nt.links.new(sep_vh.outputs["Red"], ramp_h.inputs["Fac"])
                nt.links.new(tex.outputs["Color"], mix_h.inputs[6])
                nt.links.new(ramp_h.outputs["Color"], mix_h.inputs[7])
                nt.links.new(mix_h.outputs[2], bsdf.inputs["Base Color"])
            elif key == "ground.grass":
                # Rich deep Bogotá foliage greens on curved tree canopies (Normal.Z < 0.85) + varied chlorophyll tone!
                geom_g = nt.nodes.new("ShaderNodeNewGeometry")
                sep_ng = nt.nodes.new("ShaderNodeSeparateXYZ")
                noise_g = nt.nodes.new("ShaderNodeTexNoise")
                noise_g.inputs["Scale"].default_value = 0.045
                noise_g.inputs["Detail"].default_value = 4.0
                ramp_leaf = nt.nodes.new("ShaderNodeValToRGB")
                ramp_leaf.color_ramp.elements[0].position = 0.25
                ramp_leaf.color_ramp.elements[0].color = srgb_to_lin("#264A1E")  # deep Bogotá eucalyptus/acacia
                ramp_leaf.color_ramp.elements[1].position = 0.78
                ramp_leaf.color_ramp.elements[1].color = srgb_to_lin("#4F732E")  # sunlit urapán green
                # Detect tree canopies (non-flat normals OR elevated above typical ground grass)
                canopy_fac = nt.nodes.new("ShaderNodeMapRange")
                canopy_fac.inputs["From Min"].default_value = 0.90
                canopy_fac.inputs["From Max"].default_value = 0.60
                mix_g = nt.nodes.new("ShaderNodeMix")
                mix_g.data_type = "RGBA"
                mix_g.blend_type = "MIX"
                mix_tint = nt.nodes.new("ShaderNodeMix")
                mix_tint.data_type = "RGBA"
                mix_tint.blend_type = "MULTIPLY"
                mix_tint.inputs["Factor"].default_value = 0.45
                nt.links.new(geom_g.outputs["Normal"], sep_ng.inputs["Vector"])
                nt.links.new(geom_g.outputs["Position"], noise_g.inputs["Vector"])
                nt.links.new(noise_g.outputs["Fac"], ramp_leaf.inputs["Fac"])
                nt.links.new(sep_ng.outputs["Z"], canopy_fac.inputs["Value"])
                nt.links.new(tex.outputs["Color"], mix_tint.inputs[6])
                nt.links.new(ramp_leaf.outputs["Color"], mix_tint.inputs[7])
                nt.links.new(canopy_fac.outputs["Result"], mix_g.inputs["Factor"])
                nt.links.new(mix_tint.outputs[2], mix_g.inputs[6])
                nt.links.new(ramp_leaf.outputs["Color"], mix_g.inputs[7])
                nt.links.new(mix_g.outputs[2], bsdf.inputs["Base Color"])
            elif tint != "#FFFFFF":
                # Brighten concrete_floor_worn_001.jpg (matching scene_game.html b:1.55..2.1) so limestone/curbs don't read dark!
                src_out = tex.outputs["Color"]
                if img_path.name == "concrete_floor_worn_001.jpg":
                    hsv = nt.nodes.new("ShaderNodeHueSaturation")
                    hsv.inputs["Saturation"].default_value = 0.45
                    hsv.inputs["Value"].default_value = 2.15
                    nt.links.new(src_out, hsv.inputs["Color"])
                    src_out = hsv.outputs["Color"]
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = "MULTIPLY"
                mix.inputs["Factor"].default_value = 1.0
                mix.inputs[7].default_value = srgb_to_lin(tint)
                nt.links.new(src_out, mix.inputs[6])
                nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            else:
                nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            if key == "ground.paversA25":
                for suffix in ("height", "roughness"):
                    detail = nt.nodes.new("ShaderNodeTexImage")
                    detail.image = bpy.data.images.load(str(PAVER_TEXTURES / f"A25_adoquin_rectangular_{suffix}.png"))
                    detail.image.colorspace_settings.name = "Non-Color"
                    nt.links.new(mp.outputs["Vector"], detail.inputs["Vector"])
                    if suffix == "height":
                        bump = nt.nodes.new("ShaderNodeBump")
                        bump.inputs["Strength"].default_value = .78
                        bump.inputs["Distance"].default_value = .006
                        nt.links.new(detail.outputs["Color"], bump.inputs["Height"])
                        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
                    else:
                        nt.links.new(detail.outputs["Color"], bsdf.inputs["Roughness"])
            if bump_s > 0.0:
                bump = nt.nodes.new("ShaderNodeBump")
                bump.inputs["Strength"].default_value = bump_s
                bump.inputs["Distance"].default_value = bump_d
                nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
                nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        else:
            bsdf.inputs["Base Color"].default_value = srgb_to_lin(tint)
        mats[key] = mat

    for key, (hx, rough, metal) in solid_colors.items():
        mat = bpy.data.materials.new(key)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = srgb_to_lin(hx)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        if key == "station.glass":
            bsdf.inputs["Alpha"].default_value = 0.55
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 1.0
        mats[key] = mat

    return mats


def load_glb_into_buckets(path: Path, ox: float, oz: float, buckets):
    raw = path.read_bytes()
    _, _, _, json_len, _ = struct.unpack_from("<4sIIII", raw, 0)
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len + 8
    bin_data = memoryview(raw)[bin_off:]

    bvs = gltf["bufferViews"]
    accs = gltf["accessors"]
    gmats = gltf["materials"]
    dx, dz = ox - REF_OX, oz - REF_OZ

    for mesh in gltf["meshes"]:
        for prim in mesh["primitives"]:
            mat_name = gmats[prim["material"]]["name"]
            verts, faces, uvs = buckets[mat_name]
            base = len(verts)

            a_pos = accs[prim["attributes"]["POSITION"]]
            bv_pos = bvs[a_pos["bufferView"]]
            n_v = a_pos["count"]
            p_raw = struct.unpack_from(f"<{n_v * 3}f", bin_data, bv_pos["byteOffset"])
            for i in range(0, n_v * 3, 3):
                verts.append((p_raw[i] + dx, -(p_raw[i + 2] + dz), p_raw[i + 1]))

            a_uv = accs[prim["attributes"]["TEXCOORD_0"]]
            bv_uv = bvs[a_uv["bufferView"]]
            uv_raw = struct.unpack_from(f"<{n_v * 2}f", bin_data, bv_uv["byteOffset"])

            a_idx = accs[prim["indices"]]
            bv_idx = bvs[a_idx["bufferView"]]
            n_i = a_idx["count"]
            fmt = "H" if a_idx["componentType"] == 5123 else "I"
            i_raw = struct.unpack_from(f"<{n_i}{fmt}", bin_data, bv_idx["byteOffset"])

            for j in range(0, n_i, 3):
                i0, i1, i2 = i_raw[j], i_raw[j + 1], i_raw[j + 2]
                faces.append((base + i0, base + i1, base + i2))
                uvs.append((uv_raw[i0 * 2], uv_raw[i0 * 2 + 1]))
                uvs.append((uv_raw[i1 * 2], uv_raw[i1 * 2 + 1]))
                uvs.append((uv_raw[i2 * 2], uv_raw[i2 * 2 + 1]))


def add_box_to_bucket(buckets, mat_name: str, center_bl: Vector, sx: float, sy: float, sz: float, rot_z: float = 0.0):
    """Fast direct-mesh box builder (zero bpy.ops overhead!) in Blender coords (X, Y, Z_up)."""
    verts, faces, uvs = buckets[mat_name]
    base = len(verts)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    cz, sz_r = math.cos(rot_z), math.sin(rot_z)
    local_corners = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    for lx, ly, lz in local_corners:
        rx = lx * cz - ly * sz_r + center_bl.x
        ry = lx * sz_r + ly * cz + center_bl.y
        verts.append((rx, ry, lz + center_bl.z))
    quads = [
        (4, 5, 6, 7), (0, 3, 2, 1),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (3, 0, 4, 7),
    ]
    for a, b, c, d in quads:
        faces.append((base + a, base + b, base + c))
        uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
        faces.append((base + a, base + c, base + d))
        uvs.extend([(0.0, 0.0), (1.0, 1.0), (0.0, 1.0)])


def add_detailed_station(buckets, placement: dict, ox: float, oz: float):
    """Build detailed multi-part TransMilenio station (matching station_lib.js) directly into buckets."""
    px, py, pz = placement["localPosition"]
    yaw = placement["yaw"]
    length = float(placement["parameters"].get("len", 44.0))
    fare_len = 7.0 if placement["parameters"].get("fare", True) else 0.0
    total_len = length + fare_len
    mid_z = 0.5 * (length - fare_len)

    # Local glTF (lx, ly, lz) -> world: forward (+Z_gltf) is (sin(yaw), 0, cos(yaw)), right (+X_gltf) is (cos(yaw), 0, -sin(yaw))
    fx, fz = math.sin(yaw), math.cos(yaw)
    rx, rz = math.cos(yaw), -math.sin(yaw)

    def to_bl(lx: float, ly: float, lz: float) -> Vector:
        wx = ox + px + lx * rx + lz * fx
        wz = oz + pz + lx * rz + lz * fz
        return world_to_blender(wx, py + ly, wz)

    # Blender Z rotation matching glTF yaw (since Blender Y = -Z_gltf, X = +X_gltf):
    # local +X_bl -> (cos(rot_z), sin(rot_z)) = (rx, -rz) = (cos(yaw), sin(yaw)) => rot_z = yaw!
    rz_bl = yaw

    # 1. Concrete platform base + dark charcoal floor + yellow safety edges!
    add_box_to_bucket(buckets, "road.separator", to_bl(0.0, -0.48, mid_z), 4.9, total_len, 0.86, rz_bl)
    add_box_to_bucket(buckets, "station.floor", to_bl(0.0, -0.02, mid_z), 4.86, total_len, 0.06, rz_bl)
    for sx in (-2.38, 2.38):
        add_box_to_bucket(buckets, "station.yellow", to_bl(sx, 0.015, mid_z), 0.16, total_len, 0.02, rz_bl)

    # 2. Steel portal frame columns every 4.2m + roof purlins
    z_start = -fare_len
    z_end = length
    n_bays = max(3, int(round(total_len / 4.2)))
    bay_len = total_len / n_bays
    door_bays = set(placement["parameters"].get("doorBays", [2, 6, 10]))
    for bi in range(n_bays + 1):
        zb = z_start + bi * bay_len
        for sx in (-2.35, 2.35):
            add_box_to_bucket(buckets, "station.steel", to_bl(sx, 1.65, zb), 0.18, 0.18, 3.30, rz_bl)
        # Cross truss beam under roof
        add_box_to_bucket(buckets, "station.steel", to_bl(0.0, 3.12, zb), 5.6, 0.16, 0.20, rz_bl)
        if bi < n_bays:
            zm = zb + bay_len * 0.5
            is_door = (bi in door_bays)
            for sx in (-2.38, 2.38):
                if is_door:
                    # Glass sliding doors + red header band
                    add_box_to_bucket(buckets, "station.glass", to_bl(sx, 1.15, zm), 0.06, bay_len - 0.25, 2.25, rz_bl)
                    add_box_to_bucket(buckets, "station.red", to_bl(sx, 2.42, zm), 0.12, bay_len - 0.15, 0.28, rz_bl)
                else:
                    # Slatted louvre wall panels + lower concrete kickplate
                    add_box_to_bucket(buckets, "road.curb", to_bl(sx, 0.42, zm), 0.12, bay_len - 0.22, 0.82, rz_bl)
                    add_box_to_bucket(buckets, "station.louvre", to_bl(sx, 1.75, zm), 0.08, bay_len - 0.22, 1.65, rz_bl)

    # 3. Overhanging silver canopy roof + iconic red TransMilenio fascia bands!
    add_box_to_bucket(buckets, "station.steel", to_bl(0.0, 3.32, mid_z), 6.2, total_len + 1.4, 0.16, rz_bl)
    for sx in (-3.06, 3.06):
        add_box_to_bucket(buckets, "station.red", to_bl(sx, 3.24, mid_z), 0.14, total_len + 1.4, 0.44, rz_bl)
    # End fascia & fare gatehouse booth
    add_box_to_bucket(buckets, "station.red", to_bl(0.0, 3.24, z_end + 0.65), 6.2, 0.14, 0.44, rz_bl)
    add_box_to_bucket(buckets, "station.red", to_bl(0.0, 3.24, z_start - 0.65), 6.2, 0.14, 0.44, rz_bl)
    if fare_len > 0.0:
        add_box_to_bucket(buckets, "station.glass", to_bl(0.0, 1.25, -fare_len * 0.5), 2.4, 2.2, 2.4, rz_bl)
        add_box_to_bucket(buckets, "station.red", to_bl(0.0, 2.45, -fare_len * 0.5), 2.5, 2.3, 0.25, rz_bl)


def add_wire_span(buckets, p0_bl: Vector, p1_bl: Vector, sag: float = 0.65, segs: int = 6):
    """Build a thin sagging black catenary overhead power line directly into station.floor bucket."""
    dx, dy, dz = p1_bl.x - p0_bl.x, p1_bl.y - p0_bl.y, p1_bl.z - p0_bl.z
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    if L < 1.0:
        return
    # Horizontal normal perpendicular to wire span
    hl = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / hl * 0.025, dx / hl * 0.025
    verts, faces, uvs = buckets["station.floor"]
    pts = []
    for k in range(segs + 1):
        t = k / segs
        s = sag * 4.0 * t * (1.0 - t)
        pts.append(Vector((p0_bl.x + dx * t, p0_bl.y + dy * t, p0_bl.z + dz * t - s)))
    for k in range(segs):
        a, b = pts[k], pts[k + 1]
        base = len(verts)
        verts.extend([
            (a.x - nx, a.y - ny, a.z - 0.02),
            (a.x + nx, a.y + ny, a.z + 0.02),
            (b.x + nx, b.y + ny, b.z + 0.02),
            (b.x - nx, b.y - ny, b.z - 0.02),
        ])
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
        uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)])


def add_pole_or_signal(buckets, placement: dict, ox: float, oz: float, utility_poles_out: list | None = None):
    px, py, pz = placement["localPosition"]
    yaw = placement["yaw"]
    fx, fz = math.sin(yaw), math.cos(yaw)
    rx, rz = math.cos(yaw), -math.sin(yaw)

    def to_bl(lx: float, ly: float, lz: float) -> Vector:
        return world_to_blender(ox + px + lx * rx + lz * fx, py + ly, oz + pz + lx * rz + lz * fz)

    if placement["asset"] == "utility.pole":
        params = placement.get("parameters", {})
        h = float(params.get("height", 11.5))
        kind = params.get("kind", "streetlight")
        if kind == "highway_double":
            # Tall galvanized tapered highway mast + twin cobra-head luminaire arms over BOTH carriageways!
            add_box_to_bucket(buckets, "road.curb", to_bl(0.0, 0.45, 0.0), 0.48, 0.48, 0.9, yaw)
            add_box_to_bucket(buckets, "station.steel", to_bl(0.0, h * 0.5, 0.0), 0.24, 0.24, h, yaw)
            for sgn in (-1.0, 1.0):
                add_box_to_bucket(buckets, "station.steel", to_bl(sgn * 1.45, h - 0.12, 0.0), 2.9, 0.12, 0.12, yaw)
                add_box_to_bucket(buckets, "station.louvre", to_bl(sgn * 2.75, h - 0.22, 0.0), 0.85, 0.34, 0.14, yaw)
                add_box_to_bucket(buckets, "road.marking", to_bl(sgn * 2.75, h - 0.30, 0.0), 0.72, 0.26, 0.04, yaw)
        elif kind == "utility":
            # Concrete Bogotá utility pole with double timber/steel crossarms (power lines strung between neighbors!)
            add_box_to_bucket(buckets, "road.curb", to_bl(0.0, h * 0.5, 0.0), 0.26, 0.26, h, yaw)
            add_box_to_bucket(buckets, "road.separator", to_bl(0.0, h - 0.35, 0.0), 2.1, 0.12, 0.14, yaw)
            add_box_to_bucket(buckets, "road.separator", to_bl(0.0, h - 1.25, 0.0), 1.4, 0.10, 0.12, yaw)
            if utility_poles_out is not None:
                utility_poles_out.append((ox + px, py, oz + pz, h, rx, rz))
        else:
            # Avenue concrete/steel streetlight with single cantilevered cobra-head luminaire
            add_box_to_bucket(buckets, "road.curb", to_bl(0.0, h * 0.5, 0.0), 0.24, 0.24, h, yaw)
            add_box_to_bucket(buckets, "station.steel", to_bl(-1.35, h - 0.14, 0.0), 2.7, 0.12, 0.12, yaw)
            add_box_to_bucket(buckets, "station.louvre", to_bl(-2.55, h - 0.24, 0.0), 0.80, 0.32, 0.14, yaw)
            add_box_to_bucket(buckets, "road.marking", to_bl(-2.55, h - 0.32, 0.0), 0.68, 0.24, 0.04, yaw)
    elif placement["asset"] == "signal.parametric":
        h = float(placement.get("parameters", {}).get("poleHeight", 5.8))
        arm = float(placement.get("parameters", {}).get("armLength", 4.4))
        lamp = placement.get("parameters", {}).get("lamp", "red")
        # Galvanized steel mast + concrete base + cantilever mast arm
        add_box_to_bucket(buckets, "road.curb", to_bl(0.0, 0.35, 0.0), 0.42, 0.42, 0.7, yaw)
        add_box_to_bucket(buckets, "station.steel", to_bl(0.0, h * 0.5, 0.0), 0.22, 0.22, h, yaw)
        add_box_to_bucket(buckets, "station.steel", to_bl(-arm * 0.5, h - 0.16, 0.0), arm, 0.16, 0.16, yaw)
        # Dual 3-lens traffic signal heads (cantilever + secondary pole-mounted head!) with yellow Bogotá contrast backing
        for hx_s, hy_s in ((-arm * 0.78, h - 0.68), (-arm * 0.42, h - 0.68), (0.0, 3.2)):
            add_box_to_bucket(buckets, "station.yellow", to_bl(hx_s, hy_s, -0.02), 0.46, 0.06, 1.06, yaw)
            add_box_to_bucket(buckets, "station.floor", to_bl(hx_s, hy_s, 0.04), 0.34, 0.26, 0.96, yaw)
            # Top red, middle amber, bottom green lenses (visored — only ONE active lamp lit at a time!)
            add_box_to_bucket(buckets, "station.red" if lamp == "red" else "station.floor", to_bl(hx_s, hy_s + 0.28, 0.18), 0.20, 0.06, 0.20, yaw)
            add_box_to_bucket(buckets, "station.yellow" if lamp == "amber" else "station.floor", to_bl(hx_s, hy_s, 0.18), 0.18, 0.05, 0.18, yaw)
            add_box_to_bucket(buckets, "ground.grass" if lamp == "green" else "station.floor", to_bl(hx_s, hy_s - 0.28, 0.18), 0.20, 0.06, 0.20, yaw)


def import_glb_collection(path: Path, name: str, normalize_ground: bool = True, trim_positive_y: bool = False):
    """Import a GLB into an unlinked prototype Collection for O(1) Blender Collection Instancing!"""
    if not path.exists():
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path), import_pack_images=True)
    added = list(set(bpy.data.objects) - before)

    min_z = 1e9
    if normalize_ground:
        for o in added:
            if o.type == "MESH":
                for v in o.bound_box:
                    wz = (o.matrix_world @ Vector(v)).z
                    if wz < min_z:
                        min_z = wz

    col = bpy.data.collections.new(f"proto_{name}")
    # Keep col unlinked from scene.collection so prototype itself is never rendered directly!
    for o in added:
        if trim_positive_y and o.type == "MESH":
            ys = [(o.matrix_world @ Vector(v)).y for v in o.bound_box]
            if ys and (sum(ys) / len(ys)) > 0.6:
                bpy.data.objects.remove(o, do_unlink=True)
                continue
        if o.parent is None and normalize_ground and min_z < 1e8:
            o.location.z -= min_z
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    return col


def instance_collection(col, name: str, loc_bl: Vector, rot_z: float, extra_rot_z: float = 0.0, scale: float | tuple[float, float, float] = 1.0):
    if col is None:
        return
    obj = bpy.data.objects.new(name, None)
    obj.instance_type = "COLLECTION"
    obj.instance_collection = col
    obj.location = loc_bl
    obj.rotation_euler = Euler((0.0, 0.0, rot_z + extra_rot_z), "XYZ")
    obj.scale = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
    bpy.context.scene.collection.objects.link(obj)


def add_photographed_station_roof(collection, length, has_fare):
    for obj in collection.objects:
        if obj.type != "MESH" or not obj.name.startswith(("roof sheet", "roof hip facet")):
            continue
        mat = obj.active_material
        bsdf = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        base_color = bsdf.inputs["Base Color"]
        if base_color.is_linked:
            tint = mat.node_tree.nodes.new("ShaderNodeMixRGB")
            tint.blend_type = "MULTIPLY"
            tint.inputs[0].default_value = 1.0
            tint.inputs[2].default_value = (*ROOF_FINISH, 1)
            mat.node_tree.links.new(base_color.links[0].from_socket, tint.inputs[1])
            mat.node_tree.links.new(tint.outputs[0], base_color)
        else:
            base_color.default_value = (*ROOF_FINISH, 1)
        bsdf.inputs["Roughness"].default_value = 0.73
        bsdf.inputs["Metallic"].default_value = 0.18

    start = -6.45 if has_fare else 0.55
    meshes = rooflight_quads((0, 3.56, start), (0, 3.56, length))
    for name, faces, color, roughness, metallic in (
        ("Skylight glazing", meshes[0], PANEL, 0.38, 0.03),
        ("Skylight ribs and flashing", meshes[1], FRAME, 0.58, 0.37),
    ):
        mesh = bpy.data.meshes.new(name)
        vertices = [(x, -z, y) for face in faces for x, y, z in face]
        mesh.from_pydata(vertices, [], [tuple(range(i, i + 4)) for i in range(0, len(vertices), 4)])
        mesh.update()
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        mesh.materials.append(mat)
        collection.objects.link(bpy.data.objects.new(name, mesh))


def add_calle45_canopy(material):
    offset = stable_hash("bj_fb_" + CALLE45_FOOTBRIDGE) * 0.03
    geometry, shafts = calle45_canopy_model(lambda x, z: 5.6 + offset + CORRIDOR_DEM.elev(x, z))
    vertices = [world_to_blender(*pos) for pos, _, _ in geometry]
    normals = [(x, -z, y) for _, (x, y, z), _ in geometry]
    mesh = bpy.data.meshes.new(CALLE45_CANOPY)
    mesh.from_pydata(vertices, [], [tuple(range(i, i + 3)) for i in range(0, len(vertices), 3)])
    mesh.update()
    uv_layer = mesh.uv_layers.new()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    for loop in mesh.loops:
        uv_layer.data[loop.index].uv = geometry[loop.vertex_index][2]
    mesh.normals_split_custom_set_from_vertices(normals)
    mesh.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(CALLE45_CANOPY, mesh))
    return shafts


def build_cerros_orientales_and_horizon(center_world: tuple[float, float], loaded_tile_origins: list[tuple[float, float]]):
    """Build the ACTUAL Copernicus GLO-30 DEM 3D terrain mesh for the entire Bogotá-Soacha basin
    and Andean mountains (Monserrate +602m, Guadalupe +707m, Cerros Orientales, Altos de Cazucá +154m, Suba).

    Use detailed tiles for the ground wherever they completely cover a basin cell.
    Lower the coarse mesh around the detail boundary to keep continuous distant terrain.
    """
    if DEM_DATA is None:
        return
    b = DEM_DATA["basin"]
    x0, z0, step = float(b["x0"]), float(b["z0"]), float(b["stepM"])
    nx, nz = int(b["nx"]), int(b["nz"])
    ev = b["elevRel"]

    def near_loaded_tile(wx: float, wz: float) -> bool:
        for ox, oz in loaded_tile_origins:
            if ox - 180.0 <= wx <= ox + 820.0 and oz - 180.0 <= wz <= oz + 820.0:
                return True
        return False

    m_verts = []
    m_faces = []
    covered_cells = set()
    for ox, oz in loaded_tile_origins:
        ix0 = math.ceil((ox - x0) / step)
        ix1 = math.floor((ox + 640.0 - x0) / step)
        iz0 = math.ceil((oz - z0) / step)
        iz1 = math.floor((oz + 640.0 - z0) / step)
        covered_cells.update((ix, iz) for iz in range(iz0, iz1) for ix in range(ix0, ix1))
    for iz in range(nz):
        wz = z0 + iz * step
        for ix in range(nx):
            wx = x0 + ix * step
            wy = float(ev[iz * nx + ix])
            if near_loaded_tile(wx, wz):
                wy -= 2.8
            pb = world_to_blender(wx, wy, wz)
            m_verts.append((pb.x, pb.y, pb.z))
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            if (ix, iz) in covered_cells:
                continue
            a = iz * nx + ix
            m_faces.append((a, a + 1, a + nx + 1, a + nx))

    m_mesh = bpy.data.meshes.new("bogota_copernicus_dem")
    m_mesh.from_pydata(m_verts, [], m_faces)
    for poly in m_mesh.polygons:
        poly.use_smooth = True
    m_mesh.update()
    m_obj = bpy.data.objects.new("bogota_copernicus_dem", m_mesh)

    # Elevation-, slope-, & noise-textured Andean mountain shader (forested gullies, cliff rock, crisp bump!)
    m_mat = bpy.data.materials.new("bogota_dem_terrain")
    m_mat.use_nodes = True
    nt = m_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.96
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")

    # Macro + micro fBM forest & mountain ridge noise
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.0022
    noise_macro.inputs["Detail"].default_value = 8.0
    noise_macro.inputs["Roughness"].default_value = 0.65

    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.inputs["Scale"].default_value = 0.022
    noise_fine.inputs["Detail"].default_value = 10.0
    noise_fine.inputs["Roughness"].default_value = 0.70

    # Altitude ramp (Sabana valley -> foothill grass -> dark pine/eucalyptus -> high Andean páramo)
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = 18.0
    map_r.inputs["From Max"].default_value = 540.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = srgb_to_lin("#858076")  # Warm urban Sabana floor
    ramp.color_ramp.elements[1].position = 0.14
    ramp.color_ramp.elements[1].color = srgb_to_lin("#4F603B")  # Foothill pasture & eucalyptus
    e2 = ramp.color_ramp.elements.new(0.45)
    e2.color = srgb_to_lin("#253924")  # Deep Cerros Orientales forest
    e3 = ramp.color_ramp.elements.new(0.86)
    e3.color = srgb_to_lin("#3C4C38")  # High Andean páramo ridges

    # Forest tonal variation via macro noise
    mix_var = nt.nodes.new("ShaderNodeMix")
    mix_var.data_type = "RGBA"
    mix_var.blend_type = "MULTIPLY"
    mix_var.inputs["Factor"].default_value = 0.52
    ramp_n = nt.nodes.new("ShaderNodeValToRGB")
    ramp_n.color_ramp.elements[0].position = 0.25
    ramp_n.color_ramp.elements[0].color = srgb_to_lin("#6A7460")
    ramp_n.color_ramp.elements[1].position = 0.78
    ramp_n.color_ramp.elements[1].color = srgb_to_lin("#EAE6D8")

    # Exposed Andean rock/earth on steep slopes (Normal.Z < 0.85)
    slope_map = nt.nodes.new("ShaderNodeMapRange")
    slope_map.inputs["From Min"].default_value = 0.88
    slope_map.inputs["From Max"].default_value = 0.65
    mix_rock = nt.nodes.new("ShaderNodeMix")
    mix_rock.data_type = "RGBA"
    mix_rock.inputs[7].default_value = srgb_to_lin("#585247")

    # Multi-scale mountain bump relief so ridges & forested ravines catch sunlight
    bump_m = nt.nodes.new("ShaderNodeBump")
    bump_m.inputs["Strength"].default_value = 0.62
    bump_m.inputs["Distance"].default_value = 14.0

    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(geom.outputs["Position"], noise_macro.inputs["Vector"])
    nt.links.new(geom.outputs["Position"], noise_fine.inputs["Vector"])
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(noise_macro.outputs["Fac"], ramp_n.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix_var.inputs[6])
    nt.links.new(ramp_n.outputs["Color"], mix_var.inputs[7])
    nt.links.new(sep_n.outputs["Z"], slope_map.inputs["Value"])
    nt.links.new(slope_map.outputs["Result"], mix_rock.inputs["Factor"])
    nt.links.new(mix_var.outputs[2], mix_rock.inputs[6])
    nt.links.new(mix_rock.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(noise_fine.outputs["Fac"], bump_m.inputs["Height"])
    nt.links.new(bump_m.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    m_obj.data.materials.append(m_mat)
    bpy.context.scene.collection.objects.link(m_obj)

    # Iconic white Santuario de Monserrate basilica perched on Monserrate's real summit (4.6057N, -74.0555W)!
    mon_wx, mon_wz = 2636.0, 3439.0
    mon_wy = dem_elev_at(mon_wx, mon_wz)
    if math.hypot(mon_wx - center_world[0], mon_wz - center_world[1]) < 9000.0:
        w_mat = bpy.data.materials.new("monserrate_white")
        w_mat.use_nodes = True
        bsdf_w = w_mat.node_tree.nodes.get("Principled BSDF")
        bsdf_w.inputs["Base Color"].default_value = srgb_to_lin("#F6F4EE")
        bsdf_w.inputs["Roughness"].default_value = 0.6
        for nm, off, sz in (
            ("monserrate_nave", (0.0, 9.0, 0.0), (22.0, 48.0, 18.0)),
            ("monserrate_tower", (-8.0, 21.0, 0.0), (11.0, 11.0, 32.0)),
        ):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            ob = bpy.context.active_object
            ob.name = nm
            ob.location = world_to_blender(mon_wx + off[0], mon_wy + off[1], mon_wz + off[2])
            ob.scale = sz
            ob.data.materials.append(w_mat)


def add_far_city_backdrop(buckets, center_world: tuple[float, float], loaded_tile_origins: list[tuple[float, float]]):
    """Port of scene_game.html's `far city` procedural Bogotá skyline backdrop.

    Densely populates the surrounding Sabana floor outside loaded corridor tiles (stopping cleanly
    at the Cerros Orientales foothills where elev > 55m) so there are ZERO empty beige horizon gaps!
    """
    cx, cz = center_world
    step = 44.0
    span = 2600.0
    x0 = math.floor((cx - span) / step) * step
    z0 = math.floor((cz - span) / step) * step
    n_steps = int((2.0 * span) / step)

    def inside_loaded(wx: float, wz: float) -> bool:
        for ox, oz in loaded_tile_origins:
            if ox - 16.0 <= wx <= ox + 656.0 and oz - 16.0 <= wz <= oz + 656.0:
                return True
        return False

    def add_textured_far_block(mat_name: str, wx: float, wy: float, wz: float, sx: float, sy: float, sz_w: float):
        # Build building box with real world-meter UVs so FAC.brick/conc/house window grids map properly!
        verts, faces, uvs = buckets[mat_name]
        base = len(verts)
        pb = world_to_blender(wx, wy, wz)
        hx, hy = sx * 0.5, sz_w * 0.5
        z_bot, z_top = pb.z - 9.0, pb.z + sy
        corners = [
            (pb.x - hx, pb.y - hy, z_bot), (pb.x + hx, pb.y - hy, z_bot),
            (pb.x + hx, pb.y + hy, z_bot), (pb.x - hx, pb.y + hy, z_bot),
            (pb.x - hx, pb.y - hy, z_top), (pb.x + hx, pb.y - hy, z_top),
            (pb.x + hx, pb.y + hy, z_top), (pb.x - hx, pb.y + hy, z_top),
        ]
        verts.extend(corners)
        wall_quads = [
            (0, 1, 5, 4, sx), (1, 2, 6, 5, sz_w),
            (2, 3, 7, 6, sx), (3, 0, 4, 7, sz_w),
        ]
        for a, b, c, d, wlen in wall_quads:
            faces.append((base + a, base + b, base + c))
            uvs.extend([(0.0, 0.0), (wlen, 0.0), (wlen, sy)])
            faces.append((base + a, base + c, base + d))
            uvs.extend([(0.0, 0.0), (wlen, sy), (0.0, sy)])
        # Roof cap in building.roof bucket
        rv, rf, ru = buckets["building.roof"]
        rb = len(rv)
        rv.extend([corners[4], corners[5], corners[6], corners[7]])
        rf.append((rb, rb + 1, rb + 2))
        ru.extend([(0.0, 0.0), (sx, 0.0), (sx, sz_w)])
        rf.append((rb, rb + 2, rb + 3))
        ru.extend([(0.0, 0.0), (sx, sz_w), (0.0, sz_w)])

    count = 0
    for iz in range(n_steps):
        gz = z0 + iz * step
        for ix in range(n_steps):
            gx = x0 + ix * step
            if math.hypot(gx - cx, gz - cz) > span:
                continue
            if inside_loaded(gx, gz):
                continue
            h1 = stable_h(f"fc_{int(gx)}_{int(gz)}")
            if h1 < 0.34:
                continue
            h2 = stable_h(f"fc2_{int(gx)}_{int(gz)}")
            h3 = stable_h(f"fc3_{int(gx)}_{int(gz)}")
            wx = gx + (h2 - 0.5) * 14.0
            wz = gz + (h3 - 0.5) * 14.0
            if inside_loaded(wx, wz):
                continue
            wy = dem_elev_at(wx, wz)
            if wy > 46.0:
                continue
            # Keep far-city blocks off steep hillsides (like Altos de Cazucá) so none ever float!
            slx = abs(dem_elev_at(wx + 20.0, wz) - wy) / 20.0
            slz = abs(dem_elev_at(wx, wz + 20.0) - wy) / 20.0
            if max(slx, slz) > 0.12:
                continue
            is_tower = h1 > 0.945
            bh = (24.0 + h2 * 28.0) if is_tower else (7.0 + h2 * 11.0)
            bw = 16.0 + h3 * 12.0
            bd = 16.0 + ((h1 * 7.3) % 1.0) * 12.0
            mat = "building.brick" if h3 < 0.56 else ("building.concrete" if h3 < 0.80 else "building.house")
            add_textured_far_block(mat, wx, wy, wz, bw, bh, bd)
            count += 1
    return count


def add_pedestrian_figure(buckets, wx: float, wy: float, wz: float, yaw: float, seed_key: str):
    """Natural-proportion Bogotá commuter figure (matching scene_game.html's people on footbridges & platforms)."""
    h = stable_h(seed_key)
    sc = 0.88 + h * 0.14
    loc_legs = world_to_blender(wx, wy + 0.40 * sc, wz)
    loc_torso = world_to_blender(wx, wy + 1.06 * sc, wz)
    loc_head = world_to_blender(wx, wy + 1.48 * sc, wz)
    jacket_mats = ("station.floor", "station.louvre", "station.glass", "building.house", "station.red", "station.yellow")
    jmat = jacket_mats[int(h * 97.0) % len(jacket_mats)]
    add_box_to_bucket(buckets, "station.floor", loc_legs, 0.22 * sc, 0.13 * sc, 0.80 * sc, yaw)
    add_box_to_bucket(buckets, jmat, loc_torso, 0.34 * sc, 0.18 * sc, 0.54 * sc, yaw)
    add_box_to_bucket(buckets, "road.tactile", loc_head, 0.16 * sc, 0.16 * sc, 0.19 * sc, yaw)


def setup_world_lighting(scene):
    world = bpy.data.worlds.new("BogotaSkyHDR")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_w = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    hdr_path = ASSETS_DIR / "sky.hdr"
    if hdr_path.exists():
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, -2.013)
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdr_path))
        bg.inputs["Strength"].default_value = 0.85
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_elevation = math.radians(38.0)
        sky.sun_rotation = math.radians(120.0)
        bg.inputs["Strength"].default_value = 0.18
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Warm crisp Bogotá afternoon directional sun lamp matching scene_game.html!
    sun_data = bpy.data.lights.new("BogotaSun", type="SUN")
    sun_data.energy = 3.8
    sun_data.color = (1.0, 0.94, 0.85)
    sun_data.angle = math.radians(1.2)
    sun_obj = bpy.data.objects.new("BogotaSun", sun_data)
    # Pointing along sunDir (-0.576, +0.743, +0.340) in glTF -> Blender (-0.576, -0.340, +0.743)
    sun_from = Vector((-0.576, -0.340, 0.743)).normalized()
    sun_obj.rotation_euler = (-sun_from).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(sun_obj)


def render_shot(fname: str, cam_pos: tuple[float, float, float], cam_tgt: tuple[float, float, float], lens: float, tile_origins: dict, radius_m: float = 2200.0):
    global REF_OX, REF_OZ
    REF_OX, REF_OZ = cam_tgt[0], cam_tgt[2]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.35

    setup_world_lighting(scene)

    # Native Collection Instancing for REAL 753-part station.glb (fare & no-fare wagons) + ALL real GLB vehicles!
    c_station_fare = import_glb_collection(STATION_GLB, "tm_station_fare", normalize_ground=False, trim_positive_y=False)
    c_station_nofare = import_glb_collection(STATION_GLB, "tm_station_nofare", normalize_ground=False, trim_positive_y=True)
    photo_station_collections = {}
    c_tm_bus = import_glb_collection(GAME_ASSETS / "bus.glb", "tm_bus")
    c_sitp = import_glb_collection(GAME_ASSETS / "props" / "sitp_bus.glb", "sitp")
    c_taxi_h = import_glb_collection(GAME_ASSETS / "props" / "taxi_hatch.glb", "taxi_hatch")
    c_taxi_s = import_glb_collection(GAME_ASSETS / "props" / "taxi_sedan.glb", "taxi_sedan")
    c_suv = import_glb_collection(GAME_ASSETS / "props" / "suv.glb", "suv")
    c_pickup = import_glb_collection(GAME_ASSETS / "props" / "pickup.glb", "pickup")
    c_van = import_glb_collection(GAME_ASSETS / "props" / "van.glb", "van")
    c_moto = import_glb_collection(GAME_ASSETS / "props" / "moto.glb", "moto")

    # Load all tiles within radius_m of camera/target so local neighborhood renders super fast & crisp!
    buckets = defaultdict(lambda: ([], [], []))
    loaded_tiles = []
    loaded_origins = []
    utility_poles = []
    veh_idx = 0
    placed_veh_pts = []

    for tid, (ox, oz) in tile_origins.items():
        tcx, tcz = ox + 320.0, oz + 320.0
        d_tgt = math.hypot(tcx - cam_tgt[0], tcz - cam_tgt[2])
        d_cam = math.hypot(tcx - cam_pos[0], tcz - cam_pos[2])
        if min(d_tgt, d_cam) > radius_m:
            continue
        loaded_tiles.append(tid)
        loaded_origins.append((ox, oz))
        tdir = TILES_DIR / tid
        handoff = json.loads((tdir / "handoff.json").read_text(encoding="utf-8"))
        for geo in handoff["geometry"]:
            load_glb_into_buckets(tdir / geo["file"], ox, oz, buckets)

        for p in handoff["placements"]:
            if p["asset"] == "station.standard":
                px, py, pz = p["localPosition"]
                params = p.get("parameters", {})
                st_len = float(params.get("len", 34.9))
                has_fare = bool(params.get("fare", True))
                scale_y = max(0.45, min(1.85, st_len / 34.9))
                col_st = c_station_fare if has_fare else c_station_nofare
                if col_st and params.get("name") in {"Universidad Nacional", "Avenida Eldorado"}:
                    if has_fare not in photo_station_collections:
                        detailed = import_glb_collection(
                            STATION_GLB, f"tm_station_skylight_{has_fare}",
                            normalize_ground=False, trim_positive_y=not has_fare,
                        )
                        add_photographed_station_roof(detailed, 34.91, has_fare)
                        photo_station_collections[has_fare] = detailed
                    col_st = photo_station_collections[has_fare]
                if col_st is not None:
                    instance_collection(
                        col_st,
                        p["id"],
                        world_to_blender(ox + px, py, oz + pz),
                        p["yaw"],
                        extra_rot_z=0.0,
                        scale=(1.0, scale_y, 1.0),
                    )
                else:
                    add_detailed_station(buckets, p, ox, oz)
                # Populate waiting Bogotá commuters on nearby station platforms!
                if math.hypot(ox + px - cam_tgt[0], oz + pz - cam_tgt[2]) < 360.0:
                    fx_s, fz_s = math.sin(p["yaw"]), math.cos(p["yaw"])
                    rx_s, rz_s = math.cos(p["yaw"]), -math.sin(p["yaw"])
                    for pk in range(10):
                        ph = stable_h(f"stped_{p['id']}_{pk}")
                        plz = (ph - 0.1) * st_len * 0.85
                        plx = (stable_h(f"stpedx_{p['id']}_{pk}") - 0.5) * 3.0
                        add_pedestrian_figure(
                            buckets,
                            ox + px + plx * rx_s + plz * fx_s,
                            py + 0.02,
                            oz + pz + plx * rz_s + plz * fz_s,
                            p["yaw"] + ph * 6.28,
                            f"stpedm_{p['id']}_{pk}",
                        )
            elif p["asset"] in ("utility.pole", "signal.parametric"):
                add_pole_or_signal(buckets, p, ox, oz, utility_poles_out=utility_poles)

        # Place real articulated TransMilenio buses at station boarding poses!
        for b in handoff["boarding"]:
            vx, vy, vz = b["vehiclePosition"]
            wx, wz = ox + vx, oz + vz
            if math.hypot(wx - cam_tgt[0], wz - cam_tgt[2]) > 950.0:
                continue
            if any(math.hypot(wx - px, wz - pz) < 32.0 for px, pz in placed_veh_pts):
                continue
            placed_veh_pts.append((wx, wz))
            veh_idx += 1
            instance_collection(c_tm_bus, f"bus_b_{veh_idx}", world_to_blender(wx, vy, wz), b["yaw"])

        # Walk ALONG every nearby surveyed lane polyline so avenues have realistic multi-lane Bogotá traffic!
        for lane in handoff["lanes"]:
            pts = lane["localCenterline"]
            if len(pts) < 2:
                continue
            is_bus = lane["kind"] == "bus-lane"
            is_traf = lane["kind"] == "traffic-lane"
            if not (is_bus or is_traf):
                continue
            is_trunk = lane.get("surfaceMaterial") == "road.trunk"
            # Multi-lane highways (Autopista Norte, NQS, Av El Dorado, Autopista Sur) spread traffic across 3 parallel lanes!
            lat_offsets = (-3.2, 0.0, 3.2) if (is_traf and is_trunk) else (0.0,)
            stride = 56.0 if is_bus else (28.0 if is_trunk else 36.0)
            for li_lat, lat_off in enumerate(lat_offsets):
                dist_to_next = stable_h(f"off_{lane['id']}_{li_lat}") * stride
                seg_idx = 0
                for si in range(len(pts) - 1):
                    a, b = pts[si], pts[si + 1]
                    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                    sl = math.hypot(dx, dz)
                    if sl < 0.5:
                        continue
                    lyaw = math.atan2(dx, dz)
                    # Right-hand perpendicular vector for parallel lanes
                    rx_l, rz_l = dz / sl, -dx / sl
                    pos_s = dist_to_next
                    while pos_s < sl:
                        t = pos_s / sl
                        lx = a[0] + dx * t + rx_l * lat_off
                        ly = a[1] + dy * t
                        lz = a[2] + dz * t + rz_l * lat_off
                        wx, wz = ox + lx, oz + lz
                        pos_s += stride
                        seg_idx += 1
                        d_focus = min(math.hypot(wx - cam_tgt[0], wz - cam_tgt[2]), math.hypot(wx - cam_pos[0], wz - cam_pos[2]))
                        if d_focus > 560.0:
                            continue
                        h = stable_h(f"veh_{lane['id']}_{li_lat}_{seg_idx}")
                        if is_bus:
                            if h > 0.34:
                                continue
                            if any(math.hypot(wx - px, wz - pz) < 34.0 for px, pz in placed_veh_pts):
                                continue
                            placed_veh_pts.append((wx, wz))
                            veh_idx += 1
                            instance_collection(c_tm_bus, f"bus_l_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                        else:
                            if h > (0.58 if is_trunk else 0.36):
                                continue
                            if any(math.hypot(wx - px, wz - pz) < 9.5 for px, pz in placed_veh_pts):
                                continue
                            placed_veh_pts.append((wx, wz))
                            veh_idx += 1
                            if h < 0.055:
                                instance_collection(c_sitp, f"sitp_{veh_idx}", world_to_blender(wx, ly, wz), lyaw, extra_rot_z=0.0)
                            elif h < 0.16:
                                instance_collection(c_taxi_h, f"taxi_h_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                            elif h < 0.25:
                                instance_collection(c_taxi_s, f"taxi_s_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                            elif h < 0.35:
                                instance_collection(c_suv, f"suv_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                            elif h < 0.43:
                                instance_collection(c_pickup, f"pickup_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                            elif h < 0.50:
                                instance_collection(c_van, f"van_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                            else:
                                instance_collection(c_moto, f"moto_{veh_idx}", world_to_blender(wx, ly, wz), lyaw)
                    dist_to_next = pos_s - sl

    # String authentic Bogotá sagging black overhead power lines between nearby utility poles (within 550m of target)
    near_poles = [u for u in utility_poles if math.hypot(u[0] - cam_tgt[0], u[2] - cam_tgt[2]) < 550.0]
    linked_pairs = set()
    for i, (x0, y0, z0, h0, rx0, rz0) in enumerate(near_poles):
        # Connect to nearest 2 neighbors within 18..50m
        cands = []
        for j, (x1, y1, z1, h1, rx1, rz1) in enumerate(near_poles):
            if i == j:
                continue
            d = math.hypot(x1 - x0, z1 - z0)
            if 18.0 <= d <= 50.0:
                cands.append((d, j))
        cands.sort()
        for _, j in cands[:2]:
            key_p = (min(i, j), max(i, j))
            if key_p in linked_pairs:
                continue
            linked_pairs.add(key_p)
            x1, y1, z1, h1, rx1, rz1 = near_poles[j]
            for off_x, dy_w in ((-0.7, 0.35), (0.7, 0.35), (0.0, 1.25)):
                pa = world_to_blender(x0 + rx0 * off_x, y0 + h0 - dy_w, z0 + rz0 * off_x)
                pb = world_to_blender(x1 + rx1 * off_x, y1 + h1 - dy_w, z1 + rz1 * off_x)
                add_wire_span(buckets, pa, pb, sag=0.65, segs=5)

    mats = make_catalog_materials()
    shafts = add_calle45_canopy(mats["bridge.deck"]) if {"-1_0", "0_0"}.issubset(loaded_tiles) else []

    # Populate pedestrians walking across nearby pedestrian footbridge decks!
    fb_verts, fb_faces, _ = buckets["bridge.footdeck"]
    ped_pts = []
    for fi, (i0, i1, i2) in enumerate(fb_faces):
        if fi % 6 != 0:
            continue
        v0, v1, v2 = fb_verts[i0], fb_verts[i1], fb_verts[i2]
        # Only horizontal/sloped top deck faces (skip vertical piers/soffits)
        e1 = Vector((v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]))
        e2 = Vector((v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]))
        n = e1.cross(e2)
        if n.length < 0.2 or n.z / n.length < 0.72:
            continue
        bx = (v0[0] + v1[0] + v2[0]) / 3.0
        by = (v0[1] + v1[1] + v2[1]) / 3.0
        bz = (v0[2] + v1[2] + v2[2]) / 3.0
        wx, wy, wz = bx + REF_OX, bz, -by + REF_OZ
        if any(math.hypot(wx - x, wz - z) < 0.7 for (x, _, z), _ in shafts):
            continue
        if math.hypot(wx - cam_tgt[0], wz - cam_tgt[2]) > 260.0 and math.hypot(wx - cam_pos[0], wz - cam_pos[2]) > 260.0:
            continue
        if any(math.hypot(wx - px, wz - pz) < 6.5 for px, pz in ped_pts):
            continue
        if stable_h(f"fbp_{fi}") > 0.55:
            continue
        ped_pts.append((wx, wz))
        add_pedestrian_figure(buckets, wx, wy, wz, stable_h(f"fbpy_{fi}") * 6.28, f"fbpm_{fi}")

    n_far = add_far_city_backdrop(buckets, (cam_tgt[0], cam_tgt[2]), loaded_origins)
    build_cerros_orientales_and_horizon((cam_tgt[0], cam_tgt[2]), loaded_origins)

    for mat_name, (verts, faces, uvs) in buckets.items():
        if not faces:
            continue
        mesh = bpy.data.meshes.new(f"merged_{mat_name}")
        mesh.from_pydata(verts, [], faces)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for li, uv in enumerate(uvs):
            uv_layer.data[li].uv = uv
        if mat_name == "ground.grass":
            # Weld duplicate per-quad vertices on tree canopies so smooth shading creates soft organic crowns!
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.04)
            for f in bm.faces:
                f.smooth = True
            bm.to_mesh(mesh)
            bm.free()
        mesh.update()
        obj = bpy.data.objects.new(f"merged_{mat_name}", mesh)
        if mat_name in mats:
            obj.data.materials.append(mats[mat_name])
        scene.collection.objects.link(obj)

    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    loc = world_to_blender(*cam_pos)
    tgt = world_to_blender(*cam_tgt)
    cam_obj.location = loc
    cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.lens = lens
    cam_obj.data.clip_start = 0.5
    cam_obj.data.clip_end = 35000.0

    out_path = OUT_DIR / fname
    scene.render.filepath = str(out_path)
    print(f"Rendering {fname}: {len(loaded_tiles)} tiles, {veh_idx} GLB vehicles, {len(ped_pts)} bridge peds, {n_far} far-city blocks...")
    bpy.ops.render.render(write_still=True)
    print(f"Saved {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tile_origins = discover_all_tiles()

    # Camera heights specified above real Copernicus DEM ground so every shot tracks hills!
    def at_agl(wx: float, agl: float, wz: float) -> tuple[float, float, float]:
        return (wx, dem_elev_at(wx, wz) + agl, wz)

    def at_road_agl(wx: float, agl: float, wz: float) -> tuple[float, float, float]:
        return (wx, CORRIDOR_DEM.elev(wx, wz) + agl, wz)

    shots = [
        # 1. AVENIDA EL DORADO CROSSING (-1_1) — directly comparable to eldorado-crossing.png!
        ("street_av_eldorado.png", at_agl(-108.0, 14.5, 845.0), at_agl(-48.0, 4.0, 718.0), 29.0, 2200.0),
        ("eldorado-roof-driver.png", at_agl(-62.0, 3.8, 820.0), at_agl(-76.0, 3.0, 765.0), 32.0, 1800.0),
        ("eldorado-roof-drone.png", at_agl(-116.0, 24.0, 833.0), at_agl(-74.0, 3.0, 738.0), 31.0, 1800.0),
        ("unal-roof-driver.png", at_agl(-20.0, 3.8, 108.0), at_agl(-7.0, 3.0, 48.0), 32.0, 1800.0),
        ("unal-roof-drone.png", at_agl(-46.0, 24.0, 123.0), at_agl(-6.0, 3.0, 6.0), 27.0, 1800.0),
        ("calle45-canopy-driver.png", at_road_agl(-37.0, 3.8, 184.0), at_road_agl(-10.0, 5.8, 241.0), 31.0, 1450.0),
        ("calle45-canopy-drone.png", at_road_agl(-65.0, 24.0, 291.0), at_road_agl(-4.0, 6.5, 241.0), 30.0, 1450.0),
        # 2. Autopista Norte at Pepe Sierra (4_-11) — 753-part station, X-lattice footbridge, multi-lane trunk traffic, smooth trees, far-city & Cerros!
        ("street_autopista_norte.png", at_agl(2680.0, 16.0, -6895.0), at_agl(2656.0, 4.0, -6720.0), 32.0, 2200.0),
        # 3. TRUE DRIVER / STREET-LEVEL (3.8m AGL) view on NQS (0_-2) under footbridge & El Campín!
        ("driver_level_nqs_bridge.png", at_agl(46.0, 3.8, -830.0), at_agl(115.0, 3.6, -1010.0), 28.0, 2000.0),
        # 4. PUENTE DE LA 92 HIGHWAY VIADUCT INTERCHANGE (3_-8: NQS x Autopista Norte) + multi-lane viaduct traffic + far-city + Cerros!
        ("highway_overpass_viaduct.png", at_agl(2145.0, 26.0, -4825.0), at_agl(2340.0, 6.0, -4650.0), 28.0, 2200.0),
        # 5. Portal Sur / Soacha (-16_6) — inside tile -16_6 looking directly across Portal Sur platforms, buses, warm varied barrio & Altos de Cazucá!
        ("street_portal_sur_soacha.png", at_agl(-9905.0, 22.0, 4215.0), at_agl(-10085.0, 4.0, 4390.0), 30.0, 2200.0),
        # 6. Plaza de Bolívar & La Candelaria (0_6 / 1_6) — warm sandstone Catedral Primada, sloped stone plaza, overhead wires & white Monserrate!
        ("street_la_candelaria_plaza.png", at_agl(290.0, 44.0, 4395.0), at_agl(640.0, 18.0, 4090.0), 28.0, 2400.0),
        # --- CORRIDOR-WIDE VISUAL AUDIT SHOTS (driver eye-level & low-drone across uninspected sectors) ---
        # 7. Mazurén / Calle 146 (5_-17) — northernmost terminus, 6 station wagons & 9 bridge GLBs
        ("audit_mazuren_146.png", at_agl(3232.0, 16.0, -10215.0), at_agl(3272.0, 4.0, -10410.0), 30.0, 2200.0),
        # 8. Venecia Interchange (-11_7) — Autopista Sur x Av. 68, 11 bridge GLBs!
        ("audit_venecia_interchange.png", at_agl(-6890.0, 24.0, 4495.0), at_agl(-7060.0, 5.0, 4575.0), 28.0, 2200.0),
        # 9. Soacha San Mateo (-22_8) — DRIVER EYE-LEVEL (3.8m AGL) at southern terminus (-10.5m DEM, 13 bridge GLBs!)
        ("audit_san_mateo_driver.png", at_agl(-13935.0, 3.8, 5575.0), at_agl(-14070.0, 3.8, 5650.0), 28.0, 2000.0),
        # 10. Ricaurte Calle 13 (-2_4) — DRIVER EYE-LEVEL (3.8m AGL) at 5-wagon hub + bridges
        ("audit_ricaurte_driver.png", at_agl(-1125.0, 3.8, 2740.0), at_agl(-1265.0, 3.8, 2605.0), 28.0, 2000.0),
        # 11. San Victorino / Caracas (0_6) — DRIVER EYE-LEVEL (3.8m AGL) on sloped downtown Caracas (+45m DEM)
        ("audit_san_victorino_driver.png", at_agl(115.0, 3.8, 4105.0), at_agl(225.0, 3.8, 3930.0), 28.0, 2000.0),
    ]

    only = set(sys.argv[sys.argv.index("--") + 1 :]) if "--" in sys.argv else set()
    for fname, pos, tgt, lens, rad in shots:
        if only and fname not in only:
            continue
        render_shot(fname, pos, tgt, lens, tile_origins, radius_m=rad)


if __name__ == "__main__":
    main()
