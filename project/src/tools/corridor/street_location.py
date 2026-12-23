"""Pack OSM streets, real junctions and nearby TransMilenio stops for offline lookup."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROAD_CLASSES = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "living_street",
    "unclassified",
    "service",
    "pedestrian",
}
TM = re.compile(r"trans\s*milenio", re.I)


def compress(obj):
    return gzip.compress(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode(), mtime=0)


def survey(osm, tiles, project):
    # Decimetres in the packed index. Junctions require shared OSM nodes.
    # An overpass crossing another street on the map is not a turn.
    roads, nodes, stops, addresses = {}, {}, {}, {}
    shared = defaultdict(set)
    for tile in sorted(tiles):
        path = osm / f"candelaria_{tile}.osm"
        root = ET.parse(path)
        for node in root.iter("node"):
            key = node.get("id")
            if key not in nodes:
                coords = project((float(node.get("lon")), float(node.get("lat"))))
                nodes[key] = tuple(round(v * 10) for v in coords)
        for feature in root.getroot():
            if feature.tag not in ("node", "way") or feature.find("tag") is None:
                continue
            tags = {t.get("k"): t.get("v") for t in feature.iter("tag")}
            key = feature.get("id")
            name = " ".join(tags.get("name", "").split())
            if feature.tag == "node":
                if (
                    name
                    and tags.get("public_transport") == "stop_position"
                    and tags.get("ref", "").startswith("TM")
                ):
                    stops[key] = [*nodes[key], name]
                refs = [key]
            else:
                refs = [v.get("ref") for v in feature.iter("nd")]
            if not refs or not all(n in nodes for n in refs):
                continue
            street = tags.get("addr:street", "").strip()
            number = tags.get("addr:housenumber", "").lstrip("# ").strip()
            if street and re.fullmatch(r"\d+[A-Za-z]?(?: [Bb]is)?\s*-\s*\d+[A-Za-z]?", number):
                unique = set(refs)
                center = [round(sum(nodes[n][k] for n in unique) / len(unique)) for k in (0, 1)]
                addresses[(feature.tag, key)] = [*center, street, number]
            kind = tags.get("highway", "").removesuffix("_link")
            if (
                len(refs) < 2
                or not name
                or kind not in ROAD_CLASSES
                or key in roads
                or tags.get("area") == "yes"
                or TM.fullmatch(name)
            ):
                continue
            layer = 1 if tags.get("bridge", "no") != "no" else -1 if tags.get("tunnel", "no") != "no" else 0
            roads[key] = [name, layer, [v for n in refs for v in nodes[n]]]
            for n in refs:
                shared[n].add(name)
    junctions = [[*nodes[n], *sorted(names)] for n, names in shared.items() if len(names) > 1]
    return dict(
        roads=list(roads.values()),
        junctions=junctions,
        stations=list(stops.values()),
        addresses=list(addresses.values()),
    )


def build(root, output, manifest, project):
    data = survey(root / "osm", manifest["tiles"], project)
    city = json.loads(gzip.decompress((root / "src/prep/in/addresses.json.gz").read_bytes()))
    data.update(city)
    # Exact matches are restricted to surveyed walls with an address on the same lot.
    # A neighbour's plate can be closer than the building's own entrance.
    parcels = json.loads((root / "src/prep/in/calle39bis.json").read_bytes())
    data["buildings"] = [
        [*lot["address"], [[v / 10 for v in ring] for ring in rings]]
        for lot in parcels.values()
        if lot["address"]
        for _, overhang, rings in lot["sections"]
        if not overhang
    ]
    path = output / "streets.json.gz"
    path.write_bytes(compress(data))
    print(path, {key: len(rows) for key, rows in data.items()}, path.stat().st_size, "bytes")


if __name__ == "__main__":
    from pack_tiles import read_json, world_xz

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    frame = read_json(root / "src/prep/corridor/contract.json")["frame"]
    build(root, args.output, read_json(args.output / "index.json"), lambda p: world_xz(p, frame))
