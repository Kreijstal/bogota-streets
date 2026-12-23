#!/bin/bash
# build.sh SITE_DIR TILE...   rebuild tiles in your own game copy from the untouched project files, with your AREA_DATA
S=/opt/bogota/kit; SITE=$(realpath "$1"); shift; L=/opt/bogota/project/game/build/assets/corridor; case $SITE in /opt/bogota/kit/*) echo "SITE must be outside the kit"; exit 2;; *) ;; esac
for f in ${AREA_DATA:-$S/areas/data}/*.json; do [ -e "$f" ] && { $S/pwenv/bin/python $S/areas/areas.py check $f || exit 1; }; done
exec 7>$S/areas/.build0.lock; flock -n 7 || { exec 7>$S/areas/.build1.lock; flock 7; }   # at most two builds at once
for t in "$@"; do cp $L/$t.glb.gz $L/$t.json $SITE/build/assets/corridor/; done
cd $S; nice pwenv/bin/python blocks/city_kit.py $SITE/build/assets citydata/const/CONST.gpkg "$@" | grep -E "TOTAL|FAILED" | cut -c1-400; nice bash blocks/dress2.sh $SITE "$@"
