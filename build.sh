#!/bin/bash
# build.sh OUT TILE...   build tiles from the untouched inputs into OUT/build/assets/corridor. AREA_DATA = folder with checked street data.
set -euo pipefail
OUT=$1; shift; mkdir -p "$OUT/build/assets"; cp -r /opt/bogota/project/game/build/assets/corridor "$OUT/build/assets/"
AREA_DATA=${AREA_DATA:-/opt/bogota/kit/areas/data}; export AREA_DATA; mkdir -p "$AREA_DATA"
bash /opt/bogota/kit/areas/build.sh "$OUT" "$@"
