#!/usr/bin/env python3
"""Keep map data in Git as plain text, one building or tree per line.
    mapdata.py text   KIT_WITH_NATIVE_FILES FOLDER     native files -> FOLDER/*.jsonl
    mapdata.py native FOLDER KIT                       and back (setup.sh does this)
Coordinates are longitude and latitude, written with every digit."""
import gzip, json, sqlite3, struct, sys, tempfile
from pathlib import Path
import shapely as sh
FILES = dict(cadastre='citydata/const/CONST.gpkg', border='citydata/border.parquet', soacha='citydata/soacha.parquet', trees='parts/trees/census.json.gz')
line = lambda v: json.dumps(v, ensure_ascii=False, separators=(',', ':')) + '\n'
def shape(g): return [g.geom_type, sh.to_geojson(g) and json.loads(sh.to_geojson(g))['coordinates']]
def solid(v): return sh.from_geojson(json.dumps(dict(type=v[0], coordinates=v[1])))
def skip(b): return 8 + (0, 32, 48, 48, 64)[(b[3] >> 1) & 7]
def to_text(kit, out):
    kit, out = Path(kit), Path(out); out.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f'file:{kit / FILES["cadastre"]}?mode=ro', uri=True) as db, open(out / 'cadastre.jsonl', 'w') as f:
        f.write(line(['fid', 'lot', 'floors', 'overhang', 'shape'])); [f.write(line([i, l, n, v, shape(exact(b[skip(b):]))])) for i, b, l, n, v in db.execute('select fid,geom,LOTECODIGO,CONNPISOS,CONVOLADIZ from CONST order by fid')]
    import duckdb
    for k in ('border', 'soacha'):
        q = duckdb.connect().execute(f"select id,height,num_floors,src,x0,x1,y0,y1,geometry from '{kit / FILES[k]}' order by id").fetchall()
        with open(out / f'{k}.jsonl', 'w') as f: f.write(line(['id', 'height', 'num_floors', 'src', 'x0', 'x1', 'y0', 'y1', 'shape'])); [f.write(line([*r[:8], shape(exact(bytes(r[8])))])) for r in q]
    d = json.loads(gzip.open(kit / FILES['trees']).read())
    with open(out / 'trees.jsonl', 'w') as f:
        f.write(line({k: v for k, v in d.items() if k != 'tiles'})); [f.write(line([t, *r])) for t, rows in d['tiles'].items() for r in (rows or [[]])]
def exact(wkb):
    g = sh.from_wkb(wkb); assert sh.to_wkb(solid(shape(g))) == sh.to_wkb(g), 'coordinates would lose digits'; return g
def rows(f): it = map(json.loads, open(f, encoding='utf-8')); return next(it), it
def to_native(src, kit):
    src, kit = Path(src), Path(kit); [(kit / p).parent.mkdir(parents=True, exist_ok=True) for p in FILES.values()]
    p = kit / FILES['cadastre']; p.unlink(missing_ok=True); db = sqlite3.connect(p); db.execute('create table gpkg_geometry_columns(table_name text)'); db.execute("insert into gpkg_geometry_columns values('CONST')")
    db.execute('create table CONST(fid integer primary key,geom blob,LOTECODIGO text,CONNPISOS integer,CONVOLADIZ integer)'); db.execute('create virtual table rtree_CONST_geom using rtree(id,minx,maxx,miny,maxy)')
    for i, l, n, v, s in rows(src / 'cadastre.jsonl')[1]:
        g = solid(s); a, b, c, d = g.bounds; db.execute('insert into CONST values(?,?,?,?,?)', (i, b'GP\0\1' + struct.pack('<i', 4326) + sh.to_wkb(g), l, n, v)); db.execute('insert into rtree_CONST_geom values(?,?,?,?,?)', (i, a, c, b, d))
    db.commit(); db.close(); import duckdb
    for k in ('border', 'soacha'):
        names = ('id', 'height', 'num_floors', 'src', 'x0', 'x1', 'y0', 'y1', 'g'); types = ('VARCHAR', 'DOUBLE', 'INTEGER', 'VARCHAR', *['DOUBLE'] * 4, 'VARCHAR'); (kit / FILES[k]).unlink(missing_ok=True)
        with tempfile.NamedTemporaryFile('w', suffix='.json') as t:
            t.writelines(line(dict(zip(names, [*r[:8], sh.to_wkb(solid(r[8]), hex=True)]))) for r in rows(src / f'{k}.jsonl')[1]); t.flush()
            duckdb.connect().execute(f"copy (select * exclude g, unhex(g) as geometry from read_json('{t.name}', format='newline_delimited', columns={dict(zip(names, types))})) to '{kit / FILES[k]}' (format parquet)")
    head, it = rows(src / 'trees.jsonl'); tiles = {}
    for t, *r in it: tiles.setdefault(t, []); r and tiles[t].append(r)
    (kit / FILES['trees']).write_bytes(gzip.compress(line(dict(head, tiles=tiles)).encode(), 6, mtime=0))
if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] not in ('text', 'native'): sys.exit(__doc__)
    (to_text if sys.argv[1] == 'text' else to_native)(*sys.argv[2:])
