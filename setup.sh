#!/bin/bash
# Prepares a fresh Linux machine. Needs MAPILLARY_TOKEN in the environment for photo work; builds do not need it.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); SUDO=""; [ -w /opt ] || SUDO=sudo
$SUDO mkdir -p /opt/bogota; for d in kit project; do $SUDO ln -sfn "$H/$d" /opt/bogota/$d; done
[ -x "$H/kit/pwenv/bin/python" ] || python3 -m venv "$H/kit/pwenv"
"$H/kit/pwenv/bin/pip" -q install -r "$H/requirements.txt"
"$H/kit/pwenv/bin/python" "$H/mapdata.py" native "$H/data" "$H/kit"   # map data and models are kept as text
for m in "$H"/project/models/*/; do t=$(basename "$m"); "$H/kit/pwenv/bin/python" "$H/models.py" glb "$m" "$H/project/game/build/assets/corridor/$t.glb.gz"; done
echo ready
