#!/usr/bin/env python3
"""Render visual verification previews of Tile 1_6 (La Candelaria) in Blender.

Run headless:
  blender --background --python src/prep/corridor/render_tile_preview.py
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parents[3]
TILE_DIR = Path(__file__).resolve().parent / "tiles" / "1_6"
ASSETS_DIR = ROOT / "sb" / "assets"
OUT_DIR = TILE_DIR / "previews"


def gltf_to_blender(x: float, y: float, z: float) -> Vector:
    """Blender's glTF importer maps glTF (X east, Y up, Z south) -> Blender (X east, -Z north, Y up)."""
    return Vector((x, -z, y))


def srgb_to_lin(hex_str: str):
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals] + [1.0]


def setup_catalog_materials():
    """Apply Bogotá catalog textures from sb/assets/ onto imported glTF materials."""
    # (filename, repeat_meters, tint_hex, roughness)
    recipes = {
        "road.asphalt": ("asphalt_02.jpg", 6.0, "#A8A8AC", 0.88),
        "road.trunk": ("asphalt_02.jpg", 7.0, "#B8B8BC", 0.85),
        "road.busway": ("asphalt_04.jpg", 1.0, "#CFC8B8", 0.82),  # UVs already normalized
        "road.curb": ("concrete_floor_worn_001.jpg", 3.0, "#CFCBC4", 0.90),
        "road.separator": ("concrete_floor_worn_001.jpg", 3.0, "#B9B6AE", 0.90),
        "road.tactile": ("concrete_floor_worn_001.jpg", 3.0, "#C9B372", 0.88),
        "ground.pavement": ("concrete_pavement.jpg", 3.2, "#B0ADA6", 0.92),
        "ground.sidewalk": ("concrete_pavers.jpg", 2.4, "#D6D4CE", 0.88),
        "ground.brickPavers": ("herringbone_pavement_03.jpg", 2.5, "#B5623E", 0.86),
        "ground.grass": ("grass_ground.jpg", 11.0, "#8CB86A", 0.95),
        "ground.dirt": ("withered_grass.jpg", 6.0, "#9A8B70", 0.96),
        "building.brick": ("brick_4.jpg", 4.0, "#C97E5D", 0.85),
        "building.concrete": ("concrete_layers.jpg", 6.0, "#E4DDD0", 0.84),
        "building.house": ("concrete_floor_worn_001.jpg", 6.0, "#EFE2C8", 0.86),
        "building.university": ("brick_4.jpg", 4.5, "#D9A478", 0.84),
        "building.roof": ("concrete_floor_worn_001.jpg", 12.0, "#8A8882", 0.90),
    }
    solid_colors = {
        "road.marking": ("#D8D6CE", 0.7),
        "station.floor": ("#3D4246", 0.85),
        "station.louvre": ("#92969A", 0.5),
        "station.steel": ("#9A9FA4", 0.45),
        "station.yellow": ("#D9A400", 0.6),
        "station.red": ("#C4161C", 0.45),
        "station.glass": ("#5B8FA3", 0.06),
    }

    img_cache = {}

    def get_img(fname: str):
        if fname not in img_cache:
            p = ASSETS_DIR / fname
            if p.exists():
                img_cache[fname] = bpy.data.images.load(str(p))
            else:
                img_cache[fname] = None
        return img_cache[fname]

    for mat in bpy.data.materials:
        base_name = mat.name.split(".")[0] + "." + mat.name.split(".")[1] if "." in mat.name else mat.name
        # Handle Blender's .001 deduplication suffix (e.g. road.asphalt.001)
        parts = mat.name.split(".")
        if len(parts) >= 2:
            key = f"{parts[0]}.{parts[1]}"
        else:
            key = mat.name

        if key in recipes:
            fname, rep, tint, rough = recipes[key]
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Roughness"].default_value = rough
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

            img = get_img(fname)
            if img is not None:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                mp = nt.nodes.new("ShaderNodeMapping")
                mp.inputs["Scale"].default_value = (1.0 / rep, 1.0 / rep, 1.0)
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image = img
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = "MULTIPLY"
                mix.inputs["Factor"].default_value = 1.0
                mix.inputs[7].default_value = srgb_to_lin(tint)
                nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
                nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
                nt.links.new(tex.outputs["Color"], mix.inputs[6])
                nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            else:
                bsdf.inputs["Base Color"].default_value = srgb_to_lin(tint)
        elif key in solid_colors:
            hx, rough = solid_colors[key]
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = srgb_to_lin(hx)
                bsdf.inputs["Roughness"].default_value = rough
                if key == "station.glass":
                    bsdf.inputs["Alpha"].default_value = 0.65
                    if "Coat Weight" in bsdf.inputs:
                        bsdf.inputs["Coat Weight"].default_value = 1.0


def make_solid_mat(name: str, hex_col: str, rough: float = 0.6, metallic: float = 0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = srgb_to_lin(hex_col)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return m


def build_station_proxy(placement: dict):
    """Build clean visual proxy of station.standard (Estación Museo del Oro) at its exact placement."""
    px, py, pz = placement["localPosition"]
    yaw = placement["yaw"]
    length = placement["parameters"].get("len", 44.3)
    fare_len = 7.0 if placement["parameters"].get("fare", True) else 0.0

    # Local frame of station.standard in glTF: +Z along platform (0..len), fare at (-fare..0), X in [-2.5, 2.5], Y=0 at platform floor
    # Forward in glTF: (sin(yaw), 0, cos(yaw)) -> in Blender: (sin(yaw), -cos(yaw), 0)
    # In Blender Z-up, Euler Z rotation: rotating local (0, -1, 0) by +yaw gives (sin(yaw), -cos(yaw), 0)!
    root = bpy.data.objects.new(placement["id"], None)
    bpy.context.collection.objects.link(root)
    root.location = gltf_to_blender(px, py, pz)
    root.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    m_floor = make_solid_mat("st_floor", "#5D6064", 0.9)
    m_roof = make_solid_mat("st_roof", "#B8BDC2", 0.45, 0.35)
    m_red = make_solid_mat("st_red", "#C4161C", 0.4)
    m_louvre = make_solid_mat("st_louvre", "#8E9398", 0.5, 0.3)
    m_yellow = make_solid_mat("st_yellow", "#D9A400", 0.6)

    def add_part(name, loc_gltf, size_gltf, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (size_gltf[0], size_gltf[2], size_gltf[1])
        obj.location = (loc_gltf[0], -loc_gltf[2], loc_gltf[1])
        obj.data.materials.append(mat)
        obj.parent = root
        return obj

    total_len = length + fare_len
    mid_z = 0.5 * (length - fare_len)
    # Platform slab (from y=-0.90 to y=0.0)
    add_part("platform", (0.0, -0.45, mid_z), (5.0, 0.90, total_len), m_floor)
    # Safety yellow edge lines
    add_part("yline_l", (-2.25, 0.02, mid_z), (0.18, 0.03, total_len), m_yellow)
    add_part("yline_r", (2.25, 0.02, mid_z), (0.18, 0.03, total_len), m_yellow)
    # Corrugated roof canopy
    add_part("roof", (0.0, 3.25, mid_z), (5.9, 0.25, total_len + 1.0), m_roof)
    # Red TransMilenio fascia band along roof edges
    add_part("fascia_l", (-2.96, 3.22, mid_z), (0.12, 0.38, total_len + 1.0), m_red)
    add_part("fascia_r", (2.96, 3.22, mid_z), (0.12, 0.38, total_len + 1.0), m_red)
    # Side louvre walls (leaving open door bays)
    for side in (-2.42, 2.42):
        for seg_z in (-3.5, 3.5, 13.0, 23.0, 33.0, 41.0):
            if seg_z < length:
                add_part(f"wall_{side}_{seg_z}", (side, 1.45, seg_z), (0.14, 2.7, 5.4), m_louvre)
    # Red TransMilenio portal arch at fare entrance
    add_part("portal_top", (0.0, 3.45, -fare_len), (5.4, 0.55, 0.5), m_red)


def build_bus_proxy(boarding: dict):
    """Place a red biarticulated TransMilenio bus proxy at the exact boarding pose to check clearance."""
    vx, vy, vz = boarding["vehiclePosition"]
    yaw = boarding["yaw"]
    root = bpy.data.objects.new(f"bus_{boarding['id']}", None)
    bpy.context.collection.objects.link(root)
    root.location = gltf_to_blender(vx, vy, vz)
    root.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    m_red = make_solid_mat("tm_red", "#C4161C", 0.35, 0.1)
    m_glass = make_solid_mat("tm_glass", "#1D262E", 0.15, 0.1)
    m_bellow = make_solid_mat("tm_bellow", "#2C2E30", 0.85)
    m_roof = make_solid_mat("tm_roof", "#E5E7E9", 0.5)

    def add_box(name, loc_gltf, size_gltf, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (size_gltf[0], size_gltf[2], size_gltf[1])
        obj.location = (loc_gltf[0], -loc_gltf[2], loc_gltf[1])
        obj.data.materials.append(mat)
        obj.parent = root

    # 3-section biarticulated TransMilenio (~27.3m long x 2.53m wide x 3.2m tall)
    for sec_z, sec_l in ((0.0, 9.2), (-10.0, 7.6), (-18.6, 8.2)):
        add_box(f"body_{sec_z}", (0.0, 1.75, sec_z), (2.53, 2.7, sec_l), m_red)
        add_box(f"win_{sec_z}", (0.0, 2.25, sec_z), (2.56, 1.15, sec_l - 0.6), m_glass)
        add_box(f"roof_{sec_z}", (0.0, 3.15, sec_z), (2.35, 0.18, sec_l - 0.3), m_roof)
    for bel_z in (-5.4, -14.2):
        add_box(f"bel_{bel_z}", (0.0, 1.80, bel_z), (2.40, 2.55, 1.5), m_bellow)


def aim_camera(cam_obj, pos_gltf, target_gltf, lens: float = 35.0):
    loc = gltf_to_blender(*pos_gltf)
    tgt = gltf_to_blender(*target_gltf)
    cam_obj.location = loc
    direction = tgt - loc
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.lens = lens
    cam_obj.data.clip_end = 5000.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 576
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -1.6

    # Sky lighting (Bogotá high-altitude crisp afternoon sun)
    world = bpy.data.worlds.new("BogotaSky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_w = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(34.0)
    sky.sun_rotation = math.radians(125.0)
    sky.altitude = 2640.0  # Bogotá elevation!
    bg.inputs["Strength"].default_value = 0.18
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Import all tile GLBs
    handoff = json.loads((TILE_DIR / "handoff.json").read_text(encoding="utf-8"))
    for geo in handoff["geometry"]:
        glb_path = TILE_DIR / geo["file"]
        bpy.ops.import_scene.gltf(filepath=str(glb_path))

    setup_catalog_materials()

    # Build station proxy and parked TransMilenio bus at eastbound boarding pose
    for p in handoff["placements"]:
        if p["asset"] == "station.standard":
            build_station_proxy(p)
    if handoff["boarding"]:
        build_bus_proxy(handoff["boarding"][0])

    # Camera setup
    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    shots = [
        # 1. Full tile overview from SW looking NE across La Candelaria toward Eje Ambiental
        ("preview_aerial.png", (-140.0, 400.0, 740.0), (310.0, 10.0, 290.0), 34.0),
        # 2. Eje Ambiental water canal + Academia Colombiana + Templete del Libertador (ref File:Eje ambiental, Bogotá, Colombia.jpg)
        ("preview_eje_ambiental.png", (625.0, 58.0, 18.0), (430.0, 6.0, 128.0), 32.0),
        # 3. Estación Museo del Oro with flush TransMilenio bus + Banco de la República (ref File:BOG2561.jpg)
        ("preview_museo_station.png", (128.0, 28.0, 152.0), (66.0, 6.0, 96.0), 34.0),
        # 4. Historic colonial core: Iglesia de la Candelaria twin towers, Chorro de Quevedo, terracotta roofs
        ("preview_colonial_core.png", (18.0, 68.0, 665.0), (220.0, 8.0, 515.0), 36.0),
    ]

    for fname, pos, tgt, lens in shots:
        aim_camera(cam_obj, pos, tgt, lens)
        scene.render.filepath = str(OUT_DIR / fname)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {OUT_DIR / fname}")


if __name__ == "__main__":
    main()
