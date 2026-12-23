"""Fit the photographed barrel skylights to the existing TransMilenio roof meshes."""

import json
import math
import struct
from argparse import ArgumentParser
from array import array
from pathlib import Path
from tempfile import NamedTemporaryFile


PANEL = (0.50, 0.53, 0.52)
FRAME = (0.21, 0.24, 0.24)
ROOF_FINISH = (0.34, 0.36, 0.36)


def rooflight_sections(length):
    """Return local quads, measured from the ridge, for glazing and flashing."""
    near, far = 4.2, length - 3.2
    panel_count = max(1, round((far - near) / 1.12))
    pitch = (far - near) / panel_count
    panel, frame = [], []

    def arch(z, lift=0):
        return [
            (0.57 * math.sin(t), 0.025 + 0.275 * math.cos(t) + lift, z)
            for t in (math.pi * (i / 12 - 0.5) for i in range(13))
        ]

    def surface(bucket, a, b):
        bucket.extend((a[i], b[i], b[i + 1], a[i + 1]) for i in range(len(a) - 1))

    surface(panel, arch(near), arch(far))
    for i in range(panel_count + 1):
        z = near + i * pitch
        a, b = z - 0.014, z + 0.014
        top_a, top_b = arch(a, 0.012), arch(b, 0.012)
        surface(frame, top_a, top_b)
        surface(frame, arch(a, -0.003), top_a)
        surface(frame, top_b, arch(b, -0.003))

    for sign in (-1, 1):
        def curb(z):
            profile = [(sign * x, y, z) for x, y in ((0.56, 0.033), (0.615, 0.023), (0.615, -0.084))]
            return profile if sign == 1 else profile[::-1]

        surface(frame, curb(near), curb(far))

    # Close the ends down into the roof. The lower edge follows the gable.
    for z, reverse in ((near, True), (far, False)):
        upper = arch(z)
        lower = [(x, -abs(x) * 0.12 - 0.008, z) for x, _, _ in upper]
        for i in range(len(upper) - 1):
            face = (lower[i], lower[i + 1], upper[i + 1], upper[i])
            frame.append(face[::-1] if reverse else face)

    return panel, frame


def rooflight_quads(start, end):
    dx, dz = end[0] - start[0], end[2] - start[2]
    length = math.hypot(dx, dz)
    if length <= 7.4:
        raise ValueError("the ridge is too short for the photographed skylight")
    ux, uz = dx / length, dz / length

    def transform(vertex):
        x, y, z = vertex
        return (start[0] + x * uz + z * ux, start[1] + y, start[2] - x * ux + z * uz)

    return [[tuple(map(transform, face)) for face in section] for section in rooflight_sections(length)]


def apply_roof_finish(pbr):
    pbr.update(baseColorFactor=[*ROOF_FINISH, 1], roughnessFactor=0.73, metallicFactor=0.18)


def add_rooflights(doc, binary, children, ridges):
    from pack_tiles import add_accessor

    name = "TransMilenio barrel skylights"
    if any(n.get("name") == name for n in doc["nodes"]):
        return
    sections = [rooflight_quads(start, end) for start, end in ridges]
    primitives = []
    for i, (color, roughness, metallic) in enumerate(((PANEL, 0.38, 0.03), (FRAME, 0.58, 0.37))):
        positions, normals, uv, indices = array("f"), array("f"), array("f"), array("H")
        for panel_and_frame in sections:
            for a, b, c, d in panel_and_frame[i]:
                edge1 = [v - u for u, v in zip(a, b)]
                edge2 = [v - u for u, v in zip(a, d)]
                cross = [edge1[j - 2] * edge2[j - 1] - edge1[j - 1] * edge2[j - 2] for j in range(3)]
                normal = [v / math.hypot(*cross) for v in cross]
                offset = len(positions) // 3
                positions.extend((*a, *b, *c, *d))
                normals.extend(normal * 4)
                uv.extend((0, 0, 0, 1, 1, 1, 1, 0))
                indices.extend(offset + j for j in (0, 1, 2, 0, 2, 3))
        material = len(doc["materials"])
        doc["materials"].append({
            "name": ("Skylight glazing", "Skylight ribs and flashing")[i],
            "pbrMetallicRoughness": {
                "baseColorFactor": [*color, 1], "roughnessFactor": roughness, "metallicFactor": metallic,
            },
        })
        count = len(positions) // 3
        bounds = ([min(positions[j::3]) for j in range(3)], [max(positions[j::3]) for j in range(3)])
        primitives.append({
            "attributes": {
                "POSITION": add_accessor(doc, binary, positions, 5126, count, "VEC3", 34962, bounds),
                "NORMAL": add_accessor(doc, binary, normals, 5126, count, "VEC3", 34962),
                "TEXCOORD_0": add_accessor(doc, binary, uv, 5126, count, "VEC2", 34962),
            },
            "indices": add_accessor(doc, binary, indices, 5123, len(indices), "SCALAR", 34963),
            "material": material,
        })
    children.append(len(doc["nodes"]))
    doc["nodes"].append({"name": name, "mesh": len(doc["meshes"])})
    doc["meshes"].append({"name": name, "primitives": primitives})


def bake(source, output, ridges, roof_materials):
    from pack_tiles import read_glb

    doc, buffer = read_glb(source)
    binary = bytearray(buffer)
    for index in roof_materials:
        pbr = doc["materials"][index]["pbrMetallicRoughness"]
        if "baseColorTexture" not in pbr:
            raise ValueError(f"{source}: roof material {index} has no texture")
        apply_roof_finish(pbr)
    children = doc["scenes"][doc.get("scene", 0)]["nodes"]
    if len(children) == 1 and "children" in doc["nodes"][children[0]]:
        children = doc["nodes"][children[0]]["children"]
    add_rooflights(doc, binary, children, ridges)
    doc["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            length = 28 + len(encoded) + len(binary)
            stream.write(struct.pack("<4sIIII", b"glTF", 2, length, len(encoded), 0x4E4F534A))
            stream.write(encoded)
            stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
            stream.write(binary)
            stream.close()
            temp.chmod((output if output.exists() else source).stat().st_mode & 0o777)
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    print(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="directory containing the built game GLBs")
    parser.add_argument("--base-assets", type=Path, help="original GLBs to use when regenerating the roofs")
    args = parser.parse_args()
    assets = args.assets
    base = args.base_assets or assets

    # Ridge endpoints from the exported meshes fitted to OSM station relations
    # 13419386 (Universidad Nacional) and 13486533 (Avenida Eldorado).
    bake(base / "world.glb", assets / "world.glb", [
        ((0.451, 4.46, -115.209), (-1.697, 4.46, -79.399)),
        ((-3.707, 4.46, -49.851), (-5.733, 4.46, -7.979)),
        ((-7.396, 4.46, 24.829), (-10.902, 4.46, 79.577)),
    ], (31, 32))
    bake(base / "eldorado.glb", assets / "eldorado.glb", [
        ((-61.624, 4.46, 663.731), (-70.143, 4.46, 718.554)),
    ], (8, 9))
    corridor = assets / "corridor"
    bake(corridor / "station-louvre-fare.glb", corridor / "station-louvre-eldorado.glb", [
        ((0, 3.56, -2.8), (0, 3.56, 45.53)),
    ], (8, 9))


if __name__ == "__main__":
    main()
