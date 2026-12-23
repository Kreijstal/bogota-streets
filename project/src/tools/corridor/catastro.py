"""Extract a reproducible public map subset. See docs/street-location.md for sources."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess

import shapely as sh
from shapely.affinity import affine_transform

from street_location import compress

PREFIXES = {
    "CL": "Calle",
    "KR": "Carrera",
    "AC": "Avenida Calle",
    "AK": "Avenida Carrera",
    "TV": "Transversal",
    "DG": "Diagonal",
}

# Both frontages of Calle 39 Bis A and the adjacent blocks east of the NQS.
BLOCKS = {"007107018", "007107019", "007107024", "007107025"}


def format_plate(street, number):
    parts = (street or "").split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in PREFIXES:
        return
    match = re.fullmatch(r"(\d+[A-Z]*) +(\d+)(?: (SUR|E|S))?", number or "")
    if not match:
        return

    def expand(s):
        return re.sub("BIS", " Bis ", s).replace("  ", " ").strip().replace(" SUR", " Sur")

    suffix = {"SUR": " Sur", "S": " Sur", "E": " Este", None: ""}[match[3]]
    return f"{PREFIXES[parts[0]]} {expand(parts[1])}", f"{expand(match[1])}-{match[2]}{suffix}"


def polygons(shape):
    return [p for p in sh.get_parts(shape) if p.geom_type == "Polygon" and p.area > 0.01]


def rings(shape, scale):
    return [
        [round(v * scale) for xy in ring.coords[:-1] for v in xy]
        for ring in [shape.exterior, *shape.interiors]
    ]


def features(source, table, columns, frame, area):
    # The city's GeoPackages use WGS84. Use the same projection as pack_tiles.world_xz.
    lon, lat = frame["datum"]
    mx = frame["longitudeMetersAtEquator"] * math.cos(math.radians(lat))
    mz = frame["latitudeMetersPerDegree"]
    xmin, zmin, xmax, zmax = area.bounds
    bbox = lon + xmin / mx, lon + xmax / mx, lat - zmax / mz, lat - zmin / mz
    sql = f"""SELECT geom, {columns} FROM {table} JOIN rtree_{table}_geom ON fid=id
              WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ? ORDER BY fid"""
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as db:
        if db.execute("SELECT srs_id FROM gpkg_geometry_columns").fetchone() != (4326,):
            raise ValueError(f"Unexpected coordinate system in {source}")
        sh.prepare(area)
        for blob, *props in db.execute(sql, bbox):
            # GeoPackageBinary header plus optional XY, XYZ, XYM or XYZM envelope.
            start = 8 + (0, 32, 48, 48, 64)[(blob[3] >> 1) & 7]
            geom = sh.from_wkb(blob[start:])
            if geom.geom_type == "Point":
                x, z = (geom.x - lon) * mx, (lat - geom.y) * mz
                if sh.contains_xy(area, x, z):
                    yield (x, z), props
            else:
                geom = affine_transform(geom, [mx, 0, 0, -mz, -lon * mx, lat * mz])
                if area.intersects(geom):
                    yield geom, props


def index(source, frame, manifest):
    size = manifest["tileSize"]
    boxes = []
    for key in manifest["tiles"]:
        x, z = (int(v) * size for v in key.split("_"))
        boxes.append(sh.box(x, z, x + size, z + size))
    area = sh.union_all(boxes).buffer(25)
    sectors, plates = [], []
    for geom, (name,) in features(source / "sector-catastral.gpkg", "SECTOR", "SCANOMBRE", frame, area):
        for part in polygons(geom.intersection(area).simplify(0.15)):
            sectors.append([name.title().replace("Americas", "Américas"), rings(part, 10)])
    for (x, z), (street, text, kind) in features(
        source / "placa-domiciliaria.gpkg", "PDOM", "PDONVIAL,PDOTEXTO,PDOTIPO", frame, area
    ):
        address = format_plate(street, text)
        if kind == 1 and address:
            plates.append([round(x * 10), round(z * 10), *address])
    return dict(sectors=sectors, plates=sorted(plates, key=lambda a: (a[2], a[0], a[1])))


def buildings(source, frame):
    area = sh.box(-140, 865, 5, 1100)
    addresses = {}
    for _, (lot, street, text, kind) in features(
        source / "placa-domiciliaria.gpkg", "PDOM", "PDOCLOTE,PDONVIAL,PDOTEXTO,PDOTIPO", frame, area
    ):
        if kind == 1 and lot:
            addresses[lot] = format_plate(street, text)
    parcels = {}
    for geom, (lot, levels, overhang) in features(
        source / "construccion.gpkg", "CONST", "LOTECODIGO,CONNPISOS,CONVOLADIZ", frame, area
    ):
        if not lot or lot[:9] not in BLOCKS or levels < 1:
            continue
        parcel = parcels.setdefault(lot, dict(address=addresses.get(lot), sections=[]))
        for poly in polygons(sh.make_valid(geom)):
            parcel["sections"].append([levels, overhang, rings(poly, 100)])
    return parcels


def vegetation(source, frame):
    from pack_tiles import world_xz

    # The JBB shape file uses MAGNA-SIRGAS. Reproject it before using the OSM datum.
    raw = subprocess.check_output(
        [
            "ogr2ogr",
            "-f",
            "GeoJSON",
            "-select",
            "Codigo_Arb,Nombre_Esp,Altura_Tot,Tipo_Empla",
            "-t_srs",
            "EPSG:4326",
            "-spat",
            "-74.08059",
            "4.62682",
            "-74.0793",
            "4.62891",
            "/vsistdout/",
            f"/vsizip/{source.resolve()}",
        ]
    )
    rows = []
    for feature in json.loads(raw)["features"]:
        tree = feature["properties"]
        if tree["Altura_Tot"]:
            x, z = world_xz(feature["geometry"]["coordinates"], frame)
            rows.append([tree["Codigo_Arb"], x, z, round(tree["Altura_Tot"], 2), tree["Nombre_Esp"]])
    return sorted(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder with the three UAECD GeoPackages and arbolado.zip")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    frame = json.loads((root / "src/prep/corridor/contract.json").read_bytes())["frame"]
    manifest = json.loads((root / "game/build/assets/corridor/index.json").read_bytes())
    city = index(args.source, frame, manifest)
    path = root / "src/prep/in/addresses.json.gz"
    path.write_bytes(compress(city))
    print(path, {key: len(rows) for key, rows in city.items()}, path.stat().st_size, "bytes")
    parcels = buildings(args.source, frame)
    path = root / "src/prep/in/calle39bis.json"
    path.write_text(json.dumps(parcels, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    print(path, len(parcels), "parcels")
    trees = vegetation(args.source / "arbolado.zip", frame)
    path = root / "src/prep/in/calle39bis-trees.json"
    path.write_text(json.dumps(trees, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(path, len(trees), "surveyed plants")
