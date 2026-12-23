#!/usr/bin/env python3
"""Download official free Copernicus GLO-30 (30m) DEM GeoTIFF for Bogotá-Soacha (N04W075)
from AWS Open Data and build /opt/bogota/project/osm/dem_bogota.json.

Anchored to contract datum (lon0=-74.0793, lat0=4.6368 -> Universidad Nacional = 0.0m relative).
"""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[3]
CORRIDOR_DIR = Path(__file__).resolve().parent
CONTRACT = json.loads((CORRIDOR_DIR / "contract.json").read_text(encoding="utf-8"))
TIF_PATH = ROOT / "osm" / "copernicus_N04W075_dem.tif"
OUT_PATH = ROOT / "osm" / "dem_bogota.json"

URL = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N04_00_W075_00_DEM/Copernicus_DSM_COG_10_N04_00_W075_00_DEM.tif"

LON0, LAT0 = CONTRACT["frame"]["datum"]
MX = CONTRACT["frame"]["longitudeMetersAtEquator"] * math.cos(math.radians(LAT0))
MZ = CONTRACT["frame"]["latitudeMetersPerDegree"]


def world_to_latlon(wx: float, wz: float) -> tuple[float, float]:
    lon = LON0 + wx / MX
    lat = LAT0 - wz / MZ
    return lat, lon


def main():
    if not TIF_PATH.exists():
        print(f"Downloading Copernicus GLO-30 DEM N04W075 (~41 MB)...")
        req = urllib.request.Request(URL, headers={"User-Agent": "bogota-map-builder/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            TIF_PATH.write_bytes(r.read())
        print(f"Downloaded {TIF_PATH} ({TIF_PATH.stat().st_size // 1024} KB)")

    im = Image.open(TIF_PATH)
    # Read GeoTIFF ModelPixelScaleTag (33550) & ModelTiepointTag (33922)
    tags = im.tag_v2
    sx, sy, _ = tags[33550]
    tp = tags[33922]  # (i, j, k, x, y, z)
    origin_lon, origin_lat = tp[3] - tp[0] * sx, tp[4] + tp[1] * sy
    arr = np.array(im, dtype=np.float32)
    h, w = arr.shape
    print(f"Loaded DEM {w}x{h}, origin=({origin_lon:.6f}, {origin_lat:.6f}), scale=({sx:.8f}, {sy:.8f})")

    # Smooth gently with a 3x3 box kernel (90m footprint) for corridor roads so 30m building-roof DSM spikes don't create bumps
    pad = np.pad(arr, 1, mode="edge")
    arr_smooth = (
        pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
        + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
        + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
    ) / 9.0

    def sample(grid: np.ndarray, wx: float, wz: float) -> float:
        lat, lon = world_to_latlon(wx, wz)
        fx = (lon - origin_lon) / sx
        fy = (origin_lat - lat) / sy
        x0 = max(0, min(w - 2, int(math.floor(fx))))
        y0 = max(0, min(h - 2, int(math.floor(fy))))
        tx = max(0.0, min(1.0, fx - x0))
        ty = max(0.0, min(1.0, fy - y0))
        v00 = float(grid[y0, x0])
        v10 = float(grid[y0, x0 + 1])
        v01 = float(grid[y0 + 1, x0])
        v11 = float(grid[y0 + 1, x0 + 1])
        return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty

    datum_elev = sample(arr_smooth, 0.0, 0.0)
    print(f"UNAL datum elevation (4.6368N, 74.0793W): {datum_elev:.2f} m ASL")

    # Sanity check iconic Bogotá landmarks!
    for label, lat, lon in [
        ("Plaza de Bolívar", 4.5981, -74.0760),
        ("Chorro de Quevedo", 4.5973, -74.0696),
        ("Cerro de Monserrate", 4.6057, -74.0555),
        ("Cerro de Guadalupe", 4.5919, -74.0545),
        ("Mazurén", 4.7340, -74.0490),
        ("Portal Sur", 4.5974, -74.1695),
        ("Soacha San Mateo", 4.5855, -74.2055),
        ("Altos de Cazucá", 4.5760, -74.1850),
    ]:
        wx = (lon - LON0) * MX
        wz = (LAT0 - lat) * MZ
        e = sample(arr, wx, wz)
        print(f"  {label:22s}: {e:7.1f} m ASL ({e - datum_elev:+6.1f} m vs UNAL)")

    # 1. Exact 80m render-cell DEM grid across ALL 72 tiles (+ 1-cell border)
    tile_dirs = sorted((CORRIDOR_DIR / "tiles").glob("*/handoff.json"))
    step_hi = 80.0
    hi_keys: set[tuple[int, int]] = set()
    for hp in tile_dirs:
        tx, tz = (int(v) for v in hp.parent.name.split("_"))
        gx0, gz0 = tx * 8, tz * 8
        for ix in range(gx0 - 1, gx0 + 10):
            for iz in range(gz0 - 1, gz0 + 10):
                hi_keys.add((ix, iz))
    hi_map = {f"{ix}_{iz}": round(sample(arr_smooth, ix * step_hi, iz * step_hi) - datum_elev, 2) for ix, iz in sorted(hi_keys)}

    # 2. High-detail 240m full Bogotá-Soacha basin & Andean mountains DEM grid
    #    Covers Monserrate, Guadalupe, Cerros Orientales, Altos de Cazucá, Ciudad Bolívar, Suba!
    step_bg = 240.0
    x0, x1 = -18000.0, 9600.0
    z0, z1 = -14400.0, 10800.0
    nx = int(round((x1 - x0) / step_bg)) + 1
    nz = int(round((z1 - z0) / step_bg)) + 1
    bg_elevs = [
        round(sample(arr, x0 + ix * step_bg, z0 + iz * step_bg) - datum_elev, 1)
        for iz in range(nz)
        for ix in range(nx)
    ]

    payload = {
        "source": "Copernicus GLO-30 DEM (30m) N04W075 via AWS Open Data",
        "datumASL": round(datum_elev, 2),
        "corridorStepM": step_hi,
        "corridorGrid": hi_map,
        "basin": {
            "x0": x0,
            "z0": z0,
            "stepM": step_bg,
            "nx": nx,
            "nz": nz,
            "elevRel": bg_elevs,
        },
    }
    OUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB). "
        f"Corridor 80m pts: {len(hi_map):,} [{min(hi_map.values()):+.1f}m, {max(hi_map.values()):+.1f}m]; "
        f"Basin 240m grid: {nx}x{nz} [{min(bg_elevs):+.1f}m, {max(bg_elevs):+.1f}m]"
    )


if __name__ == "__main__":
    main()
