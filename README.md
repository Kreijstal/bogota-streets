# Bogotá street builder
Builds detailed 3D street tiles of Bogotá from open city data and photo-checked notes.

    ./setup.sh
    ./build.sh out -16_7

- `project/models/`: 3D models as plain text, one file per part, one vertex or triangle per line. `models.py` converts to GLB and back without loss; `setup.sh` does it for you. Do not commit GLB files.
- `data/`: map data as plain text, one building or tree per line. `mapdata.py` converts both ways; `setup.sh` does it for you.
- `kit/areas/READER.md`: how street photos are read and turned into `<tile>.json`.
- `kit/areas/plan.json`: which streets to read in each tile.
- `MAPILLARY_TOKEN` is needed to look at photos. Never commit it. No photo is stored here.

## Licence
Copyright (C) 2026 Kreijstal. The code is free software under the GNU Affero General Public License, version 3 only (SPDX: `AGPL-3.0-only`, see `LICENSE`). It comes without any warranty. The data and the 3D models made from it are not covered by this licence: they stay under the licences of their sources, listed here.

## Data sources
- © OpenStreetMap contributors, ODbL 1.0 (`project/osm`, contributor metadata removed)
- Building footprints and floors: Unidad Administrativa Especial de Catastro Distrital (UAECD), CC BY 4.0, cut to the tiles used here, converted to text
- Tree census: Jardín Botánico de Bogotá José Celestino Mutis, CC BY 4.0, reduced and converted to text
- Building outlines for Soacha: Overture Maps Foundation, ODbL 1.0
- Positions and types of signs and street objects: Mapillary, CC BY-SA 4.0
- Terrain: Copernicus GLO-30 DEM, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA
