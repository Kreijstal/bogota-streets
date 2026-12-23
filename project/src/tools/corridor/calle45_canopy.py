"""Model the photographed Calle 45 footbridge cover on OSM way 1018320594."""

import json
import math
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from array import array
from bisect import bisect_right
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[3]
WAY = "1018320594"
NAME = "Calle 45 footbridge canopy"
# The deck photo locates the cover on the central span. The road photo shows four
# shallow crests. Module dimensions and offsets are estimates from those photos.
START = 29.0
MODULE_LENGTH = 14.5
MODULE_PITCH = 15.0
HALF_WIDTH = 1.65
SHAFT_RADIUS = 0.175
SPRING = 2.67
RISE = 0.29


def bridge_line():
    frame = json.loads((ROOT / "src/prep/corridor/contract.json").read_text())["frame"]
    lon0, lat0 = frame["datum"]
    xscale = frame["longitudeMetersAtEquator"] * math.cos(math.radians(lat0))
    zscale = frame["latitudeMetersPerDegree"]
    osm = ET.parse(ROOT / "osm/area.osm")
    way = osm.find(f"./way[@id='{WAY}']")
    refs = [node.get("ref") for node in way.findall("nd")]
    nodes = {
        node.get("id"): ((float(node.get("lon")) - lon0) * xscale, (lat0 - float(node.get("lat"))) * zscale)
        for node in osm.iter("node") if node.get("id") in refs
    }
    return [nodes[ref] for ref in refs]


def model(deck_height):
    """Return textured triangle vertices (position, normal, UV) and shaft boxes."""
    points = bridge_line()
    distances = [0.0]
    for a, b in zip(points, points[1:]):
        distances.append(distances[-1] + math.dist(a, b))
    vertices, shafts = [], []

    def at(s, across, height):
        i = min(len(points) - 2, bisect_right(distances, s) - 1)
        a, b = points[i], points[i + 1]
        run = distances[i + 1] - distances[i]
        ux, uz = (b[0] - a[0]) / run, (b[1] - a[1]) / run
        x = a[0] + ux * (s - distances[i]) + uz * across
        z = a[1] + uz * (s - distances[i]) - ux * across
        return x, deck_height(x, z) + height, z

    def face(corners, uv, normals=None):
        a, b, _, d = corners
        e = [v - u for u, v in zip(a, b)]
        f = [v - u for u, v in zip(a, d)]
        n = [e[j - 2] * f[j - 1] - e[j - 1] * f[j - 2] for j in range(3)]
        n = tuple(v / math.hypot(*n) for v in n)
        vertices.extend((corners[i], normals[i] if normals else n, uv[i]) for i in (0, 1, 2, 0, 2, 3))

    def slab(stations, widths, height, thickness):
        # Connect graded cross sections. Every segment has a soffit and fascia.
        def cross(s):
            low, high = widths
            y = height(s)
            return (at(s, low, y), at(s, high, y), at(s, high, y - thickness), at(s, low, y - thickness))

        rings = [cross(s) for s in stations]
        for s, t, a, b in zip(stations, stations[1:], rings, rings[1:]):
            for i, width in enumerate((widths[1] - widths[0], thickness) * 2):
                j = (i + 1) % 4
                face((a[i], b[i], b[j], a[j]), ((s, 0), (t, 0), (t, width), (s, width)))
        w = widths[1] - widths[0]
        uv = ((0, 0), (w, 0), (w, thickness), (0, thickness))
        face(rings[0], uv)
        face(rings[-1][::-1], uv[::-1])

    def shaft(s, top):
        x, y, z = at(s, 0, 0.007)
        h = top - 0.007
        shafts.append(((x, y + h / 2, z), (SHAFT_RADIUS, h / 2, SHAFT_RADIUS)))
        for i in range(18):
            a, b = (math.tau * j / 18 for j in (i, i + 1))
            c, d = (math.cos(a), 0, math.sin(a)), (math.cos(b), 0, math.sin(b))
            def point(n, height):
                return (x + SHAFT_RADIUS * n[0], y + height, z + SHAFT_RADIUS * n[2])
            face((point(c, 0), point(c, h), point(d, h), point(d, 0)),
                 ((a * SHAFT_RADIUS, 0), (a * SHAFT_RADIUS, h),
                  (b * SHAFT_RADIUS, h), (b * SHAFT_RADIUS, 0)), (c, c, d, d))

    for module in range(4):
        start = START + module * MODULE_PITCH
        stations = [start + i * MODULE_LENGTH / 12 for i in range(13)]
        stations = sorted(set(stations + [s for s in distances if stations[0] < s < stations[-1]]))

        def top(s):
            return SPRING + RISE * math.sin(math.pi * (s - start) / MODULE_LENGTH)

        slab(stations, (-HALF_WIDTH, HALF_WIDTH), top, 0.13)
        slab(stations, (-0.19, 0.19), lambda s: top(s) - 0.13, 0.19)
        for i in range(1, 13):
            rib = start + i * MODULE_LENGTH / 13
            slab([rib - 0.07, rib + 0.07], (-1.53, 1.53), lambda s: top(s) - 0.13, 0.09)
        for offset in (3.4, 11.1):
            s = start + offset
            shaft(s, top(s) - 0.315)
    return vertices, shafts


def bake(world):
    from pack_tiles import add_accessor, read_glb, write_glb

    doc, buffer = read_glb(world)
    if any(node.get("name") == NAME for node in doc["nodes"]):
        print(f"{world}: canopy already installed")
        return
    binary = bytearray(buffer)
    geometry, shafts = model(lambda x, z: 6.2)
    positions = array("f", (c for p, _, _ in geometry for c in p))
    normals = array("f", (c for _, n, _ in geometry for c in n))
    uvs = array("f", (c / 3 for _, _, uv in geometry for c in uv))
    count = len(geometry)
    bounds = ([min(positions[i::3]) for i in range(3)], [max(positions[i::3]) for i in range(3)])
    material = next(i for i, mat in enumerate(doc["materials"]) if mat.get("name") == "m16")
    primitive = {
        "attributes": {
            "POSITION": add_accessor(doc, binary, positions, 5126, count, "VEC3", 34962, bounds),
            "NORMAL": add_accessor(doc, binary, normals, 5126, count, "VEC3", 34962),
            "TEXCOORD_0": add_accessor(doc, binary, uvs, 5126, count, "VEC2", 34962),
        },
        "material": material,
    }
    root = next(n for n in doc["nodes"] if n.get("name") == "transmilenio_world")
    root["children"].append(len(doc["nodes"]))
    doc["nodes"].append({"name": NAME, "mesh": len(doc["meshes"]), "extras": {"osmWay": WAY}})
    doc["meshes"].append({"name": NAME, "primitives": [primitive]})
    for index, (center, extent) in enumerate(shafts, 1):
        root["children"].append(len(doc["nodes"]))
        doc["nodes"].append({
            "name": f"Calle 45 canopy column {index}", "translation": center, "scale": extent,
            "extras": {"data": "physics", "type": "box", "osmWay": WAY},
        })
    with NamedTemporaryFile(dir=world.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        write_glb(temp, doc, binary, compress=False)
        temp.chmod(world.stat().st_mode & 0o777)
        temp.replace(world)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{world}: {count // 3} canopy triangles and {len(shafts)} support colliders")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path, help="built legacy world.glb")
    bake(parser.parse_args().world)
