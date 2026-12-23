# usage: dress.sh SITE TILE...   everything after the buildings, in dependency order
S=/opt/bogota/kit; A=$(realpath $1)/build/assets; shift; PY=$S/pwenv/bin/python; set -e
set -o pipefail
$PY $S/blocks/facade_rows.py $A "$@"
cd $S/parts/paving; $PY -c "import sys,json; sys.path.insert(0,'$S/areas'); import areas,part; part.apply(sys.argv[1],sys.argv[2:],areas.sections(json.load(open('paving-sections.json'))))" $A "$@" | tail -4 | cut -c1-300
cd $S/parts/signs; $PY -c "import sys,part; [print(q['tile'],q['triangles'],sum(q['placed'].values())) for q in part.apply(sys.argv[1],sys.argv[2:])]" $A "$@"
cd $S/parts/objects; $PY -c "import sys,part; print(str(part.apply(sys.argv[1],sys.argv[2:]))[:600])" $A "$@"
cd $S/parts/trees; $PY -c "import sys,part; print(str(part.apply(sys.argv[1],sys.argv[2:]))[:600])" $A "$@"
