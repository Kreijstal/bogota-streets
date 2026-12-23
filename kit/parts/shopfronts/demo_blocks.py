"""PRIVATE TEST COPY of blocks/city_blocks.py with the facade kit wired in (made by wire.py; KIT marks each edit).

Fill packed corridor tiles with the UAECD Construcción buildings that OpenStreetMap lacks.

Every lot is shaped from the whole lot (base height, material, floors), then clipped to the tile, so
both sides of a tile edge agree. Existing buildings, roads, decks and stations keep their place.
usage: city_blocks.py GAME_ASSETS CONST.gpkg TILE...
"""
import collections, glob, json, math, sqlite3, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
R = Path('/opt/bogota/project'); sys.dont_write_bytecode = True
sys.path[:0] = [str(R / 'src/tools/corridor'), str(R / 'src/prep/corridor')]
import numpy as np, shapely as sh
import calle39bis as c39
import part as kit   # KIT
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, write_glb
from regulatory_signage import Paint, PLAN
from roadside_fixtures import read_glb
from route_grade import ground_at
MARK = 'cityBlocks'; SIZE, STEP, CHUNK = 640, 16, 160; KX = 111320 * math.cos(math.radians(4.6368)); KZ = 110574
LIMIT = {'-19_7', '-19_6'}; BORDER = str(Path(__file__).resolve().parent.parent / 'citydata/border.parquet')
SOUTH = {'-20_7', '-21_7', '-21_8', '-22_8', '-23_8'}; SOACHA = str(Path(__file__).resolve().parent.parent / 'citydata/soacha.parquet')
REACH = 14                                    # a bus leaving the carriageway cannot hit walls beyond this
CORE = sh.box(-280, -815, 240, 800)          # the detailed NQS world has its own buildings
ROADS = {'road.asphalt', 'road.trunk', 'road.busway', 'road.cycleway'}
DECKS = {'bridge.deck', 'bridge.footdeck', 'station.floor', 'station.yellow', 'canal.water', 'water'}

def lots_in(gpkg, box, jut=False):   # KIT: jut=True returns the voladizo outlines instead
    x0, z0, x1, z1 = box
    with sqlite3.connect(f'file:{gpkg}?mode=ro', uri=True) as db:
        t = db.execute('select table_name from gpkg_geometry_columns').fetchone()[0]
        rows = db.execute(f'select geom,LOTECODIGO,CONNPISOS,CONVOLADIZ from {t} join rtree_{t}_geom on fid=id '
                          'where maxx>=? and minx<=? and maxy>=? and miny<=? order by fid',
                          (-74.0793 + x0 / KX, -74.0793 + x1 / KX, 4.6368 - z1 / KZ, 4.6368 - z0 / KZ)).fetchall()
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for blob, lot, floors, overhang in rows:
        if not lot or not floors or floors < 1 or bool(overhang) != jut: continue
        g = sh.from_wkb(blob[8 + (0, 32, 48, 48, 64)[(blob[3] >> 1) & 7]:])
        g = sh.transform(sh.force_2d(g), lambda p: np.column_stack(((p[:, 0] + 74.0793) * KX, (4.6368 - p[:, 1]) * KZ)))
        out[lot][int(floors)].append(sh.make_valid(g))
    return out

def overture_lots(parquet, box, city=None):
    """Outlines for Soacha, outside the city cadastre. Floors come from the source where recorded,
    otherwise from the five nearest recorded buildings: an ESTIMATE, flagged in the tile's extras."""
    import duckdb
    rows = duckdb.connect().execute(f"select id,num_floors,geometry,(x0+x1)/2,(y0+y1)/2 from '{parquet}' where not (src='OpenStreetMap') or num_floors is not null order by id").fetchall()
    known = [((x + 74.0793) * KX, (4.6368 - y) * KZ, n) for _, n, _, x, y in rows if n]
    out, guessed = {}, set(); x0, z0, x1, z1 = box; covered = None
    if city:   # city limit tiles: only outlines the cadastre lacks, floors estimated from its nearest lots
        shapes = [(g, max(f)) for f in city.values() for a in f.values() for g in a]; covered = sh.STRtree([g for g, _ in shapes])
        known = [(g.centroid.x, g.centroid.y, n) for g, n in shapes]
    for id_, n, g, x, y in rows:
        X, Z = (x + 74.0793) * KX, (4.6368 - y) * KZ
        if not (x0 <= X <= x1 and z0 <= Z <= z1): continue
        if covered is not None and len(covered.query(sh.Point(X, Z).buffer(6), predicate='intersects')): continue
        if not n:
            near = sorted(((a - X) ** 2 + (b - Z) ** 2, c) for a, b, c in known)[:5]; n = sorted(c for _, c in near)[len(near) // 2] if near else 2; guessed.add('ov-' + id_)
        g = sh.transform(sh.force_2d(sh.from_wkb(bytes(g))), lambda p: np.column_stack(((p[:, 0] + 74.0793) * KX, (4.6368 - p[:, 1]) * KZ)))
        out['ov-' + id_] = {min(int(n), 12): [sh.make_valid(g)]}
    return out, guessed

def flat(g, tol=.01): return sh.set_precision(sh.make_valid(g), tol)

def build(job):
    assets, gpkg, tile, mode = job; t0 = time.time()
    out = Path(assets) / 'corridor'; tx, tz = map(int, tile.split('_')); org = np.array([tx * SIZE, tz * SIZE], float)
    packets = {f'{tx+a}_{tz+b}': json.loads((out / f'{tx+a}_{tz+b}.json').read_bytes()) for a in (-1, 0, 1) for b in (-1, 0, 1) if (out / f'{tx+a}_{tz+b}.json').exists()}
    packet = packets[tile]; path = out / f'{tile}.glb.gz'; doc, raw = read_glb(path)
    if MARK in doc.get('extras', {}): return tile, 'already built'
    node = next(n for n in doc['nodes'] if n.get('name') == tile); scale, origin = np.asarray(node['scale'], float), np.asarray(node['translation'], float)
    parts = doc['meshes'][node['mesh']]['primitives']; box = sh.box(*org, *(org + SIZE))
    def ground(p):
        y = ground_at(packets, SIZE, STEP, *p)
        if y is None:   # beyond the modelled tiles: hold the edge height
            q = np.clip(p, org + .01, org + SIZE - .01); y = ground_at(packets, SIZE, STEP, *q)
        return y
    # carriageways, decks and platforms stay clear of walls
    roads, decks = [], []
    everything = [(p, np.asarray(n.get('scale', [1, 1, 1]), float), np.asarray(n.get('translation', [0, 0, 0]), float))
                  for n in doc['nodes'] if 'mesh' in n for p in doc['meshes'][n['mesh']]['primitives']]
    for part, part_scale, part_origin in everything:
        name = doc['materials'][part['material']]['name']
        if name not in ROADS | DECKS: continue
        v, ix = mesh_arrays(doc, raw, part, part_scale, part_origin); f = v[ix][:, :, PLAN]
        e, g = f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]; d = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) > 1e-3
        (roads if name in ROADS else decks).extend(sh.polygons(f[d]))
    for l in packet['lanes']:
        if l.get('underground'): continue
        c = np.asarray(l['localCenterline'])[:, [0, 2]]
        if len(c) > 1: roads.append(sh.LineString(c).buffer(1.9))
    for p in packet['placements']:
        if p['asset'] == 'station.standard': decks.append(sh.Point(p['localPosition'][0], p['localPosition'][2]).buffer(9))
    keep = sh.union_all([flat(sh.union_all(roads, grid_size=.01)).buffer(1.15, join_style='mitre') if roads else sh.Polygon(),
                         flat(sh.union_all(decks, grid_size=.01)).buffer(1.0, join_style='mitre') if decks else sh.Polygon()]).simplify(.03)
    old = [sh.Polygon(r) for c in packet['physics'] if c['kind'] == 'building' for r in c.get('footprintParts', [])]
    old = sh.union_all([p.buffer(0) for p in old]).buffer(.25) if old else sh.Polygon()
    drive = sh.transform(flat(sh.union_all(roads, grid_size=.01)).simplify(.3), lambda p: p + org) if roads else sh.Polygon(); sh.prepare(drive)
    keep = sh.transform(sh.union_all([keep, old]), lambda p: p + org); keep = sh.union_all([keep, CORE]); sh.prepare(keep)
    lots, stats = {}, collections.Counter(); area = (org[0] - 30, org[1] - 30, org[0] + SIZE + 30, org[1] + SIZE + 30)
    source, guessed = (overture_lots(SOACHA, area) if tile in SOUTH else (lots_in(gpkg, area), set())); juts = {} if tile in SOUTH else lots_in(gpkg, area, True)   # KIT
    if tile in LIMIT:
        extra, guessed = overture_lots(BORDER, area, source); source = {**source, **extra}
    for lot, floors in source.items():
        full = {n: flat(sh.union_all(p, grid_size=.01)) for n, p in floors.items()}; site = sh.union_all(list(full.values()), grid_size=.01)
        if not site.intersects(box): continue
        h = [ground(p) for p in sh.get_coordinates(site.simplify(.3))]
        seed = int(lot) * 2654435761 % 4294967296 if lot.isdigit() else int.from_bytes(__import__('hashlib').md5(lot.encode()).digest()[:4], 'big')
        clear = {n: flat(g.difference(keep)).simplify(.05) if g.intersects(keep) else g.simplify(.05) for n, g in full.items()}
        left = sum(g.area for g in clear.values()); total = sum(g.area for g in full.values())
        if left < 12 or left < .35 * total: stats['blocked'] += 1; continue
        body = sh.union_all(list(clear.values()), grid_size=.01); c0 = site.centroid   # KIT
        v = {n: flat(sh.union_all(p, grid_size=.01).difference(sh.union_all([body, keep]))) for n, p in juts.get(lot, {}).items() if n > 1}
        v = {n: g for n, g in v.items() if not g.is_empty}
        lots[lot] = dict(over=v, jut=sh.union_all(list(v.values())) if v else None, body=body, district=kit.district_of(c0.x, c0.y), sec=clear, base=float(np.median(h)) + .05, low=min(h) - 2.2, seed=seed, cut=left < .98 * total)
    # walls against an equally tall or taller neighbour are never visible
    polys, tops = [], []
    for l in lots.values():
        for n, g in l['sec'].items():
            for p in sh.get_parts(g):
                if p.geom_type == 'Polygon': polys.append(p); tops.append(l['base'] + 3.2 * n)
    # KIT: carriageway mesh of this tile plus lane centrelines of all nine
    lanes = []
    for k, q in packets.items():
        o = np.array([int(v) * SIZE for v in k.split('_')], float)
        for l in q['lanes']:
            c = np.asarray(l['localCenterline'])[:, [0, 2]] + o
            if len(c) > 1 and not l.get('underground') and l['kind'] in ('traffic-lane', 'bus-lane'): lanes.append((sh.LineString(c), l['kind'] == 'bus-lane'))
    streets = kit.StreetIndex([drive, *(l.buffer(1.7) for l, _ in lanes)], polys + [p for p in sh.get_parts(sh.transform(old, lambda p: p + org)) if not p.is_empty], lanes)
    paints = collections.defaultdict(Paint); types = collections.defaultdict(lambda: collections.defaultdict(list))
    tree, tops = sh.STRtree(polys), np.array(tops); paint = Paint(); lo, hi = org + .02, org + SIZE - .02
    def walls(poly, mat, low, high, base, phase, hide):
        for ring in (poly.exterior, *poly.interiors):
            q = np.asarray(ring.coords); a, b = q[:-1], q[1:]; d = b - a; L = np.linalg.norm(d, axis=1); ok = L > .02
            edge = ((np.abs(a - org) < .02) & (np.abs(b - org) < .02)).any(1) | ((np.abs(a - org - SIZE) < .02) & (np.abs(b - org - SIZE) < .02)).any(1)
            n = np.column_stack((-d[:, 1], d[:, 0])) / np.maximum(L, 1e-9)[:, None]; u = phase
            for i in range(len(a)):
                if ok[i] and not edge[i] and not (hide and hidden(a[i], b[i], n[i], high)): c39.wall(paint, mat, a[i], b[i], low, high, u, base)
                u += L[i]
    def hidden(a, b, n, high):
        s = sh.LineString([a + n * .3 + (b - a) * .04, b + n * .3 - (b - a) * .04]); hit = tree.query(s, predicate='covered_by')
        return len(hit) and tops[hit].max() >= high - .2
    phys = []   # KIT from here: every lot is painted three times into its own 160 m chunk, chosen by the lot centre
    def covered(a, b, n, high): return hidden(a, b, n, high)
    for lot, l in lots.items():
        c = l['body'].centroid; ch = tuple(int(v) for v in np.clip((np.array([c.x, c.y]) - org) // CHUNK, 0, SIZE // CHUNK - 1))
        for det in ('near', 'middle', 'far'):
            r = kit.building(paints[ch, det], [(p, n) for n, g in l['sec'].items() for p in sh.get_parts(g) if p.geom_type == 'Polygon'], l['base'], lot, l['district'], streets.classify, det, l['low'], [(g, n) for n, g in l['over'].items()], covered, box)
            if r['triangles']: types[r['kind']][det].append(r['triangles'])
        site = flat(r['outline'].simplify(.12)); c39.ORIGIN, c39.TILE = org, tile
        if site.area > 4 and sh.dwithin(drive, site, REACH): phys.append(c39.collider(site, lot, l['low'], l['base'] + 3.2 * max(l['sec']) + .19))
        stats['lots'] += 1; stats['estimatedHeight'] += lot in guessed; stats['cut'] += l['cut']
    mats = {m['name']: i for i, m in enumerate(doc['materials'])}; data = bytearray(raw); cells = {d: collections.Counter() for d in ('near', 'middle', 'far')}; total = collections.Counter(); draws = 0
    for (ch, det), pt in sorted(paints.items()):
        prims = []
        for name, tris in pt.parts.items():
            facade = name == kit.MATERIAL; width = 11 if facade else 8
            if name not in mats: mats[name] = len(doc['materials']); doc['materials'].append(dict(kit.GLTF_MATERIAL, name=name))
            pts = np.asarray(tris, float).reshape(-1, width); pts[:, PLAN] -= org
            if not np.isfinite(pts).all() or pts[:, PLAN].min() < -1.7 or pts[:, PLAN].max() > SIZE + 1.7: raise ValueError(f'{tile} {name} {det} outside tile {pts[:, PLAN].min(0)} {pts[:, PLAN].max(0)}')
            k = np.clip(pts.reshape(-1, 3, width)[:, :, PLAN].mean(1) // 80, 0, 7).astype(int); cells[det].update(map(tuple, k.tolist())); total[det] += len(k)
            part = dict(mode=4, material=mats[name]); (kit.append_colored if facade else append_geometry)(doc, data, part, pts, origin, scale, add_accessor); prims.append(part); draws += det == 'near'
        if not prims: continue
        doc['meshes'].append(dict(primitives=prims)); doc['nodes'].append(dict(name=f'buildings {ch[0]} {ch[1]} {det}', mesh=len(doc['meshes']) - 1, scale=node['scale'], translation=node['translation'], extras=dict(buildingDetail=det, chunk=[ch[0] * CHUNK, ch[1] * CHUNK, CHUNK])))
        doc['scenes'][doc.get('scene', 0)]['nodes'].append(len(doc['nodes']) - 1)
    packet['physics'] += phys; doc.setdefault('extras', {})[MARK] = dict(stats, triangles=total['near'])
    write_glb(path, doc, compact_views(doc, data)); (out / f'{tile}.json').write_text(json.dumps(packet, ensure_ascii=False, separators=(',', ':')))
    return tile, dict(stats), dict(tris=total['near'], perLevel=dict(total), peakCell=max(cells['near'].values(), default=0), peakCells={d: max(c.values(), default=0) for d, c in cells.items()}, draws=draws, mb=round(path.stat().st_size / 1e6, 2), secs=round(time.time() - t0, 1),
        types={k: {d: [len(v), int(np.median(v)), max(v)] for d, v in q.items()} for k, q in types.items()})

GPKG = '/opt/bogota/kit/citydata/const/CONST.gpkg'
def run(assets, tiles, mode='auto', fresh='/opt/bogota/project/game/build/assets/corridor'):
    """Restart each tile from the project's untouched copy, then build. mode: auto | full | flat"""
    import shutil
    out = Path(assets) / 'corridor'; idx = out / 'index.json'; m = json.loads(idx.read_bytes()); base = json.loads((Path(fresh) / 'index.json').read_bytes())
    if '/parts/shopfronts/' not in str(out.resolve()): raise SystemExit('demo writes only inside parts/shopfronts')
    for t in tiles:
        for e in ('.json', '.glb.gz'): shutil.copy(Path(fresh) / (t + e), out / (t + e))
        m['tiles'][t] = base['tiles'][t]
    import facade_rows_copy as rows   # the integrator's fix for older walls: upright textures, no doors upstairs
    with ProcessPoolExecutor(2) as ex: print('older walls', [r[:4] for r in ex.map(rows.run, [(assets, t) for t in tiles])])
    with ProcessPoolExecutor(2) as ex: res = list(ex.map(build, [(assets, GPKG, t, mode) for t in tiles]))
    for r in res:
        print(*r, flush=True)
        if len(r) == 3: s = m['tiles'][r[0]]; s['triangles'] += r[2]['tris']; s['draws'] += r[2]['draws']; s['peakCellTriangles'] += r[2]['peakCell']
    idx.write_text(json.dumps(m, ensure_ascii=False, separators=(',', ':'))); return res
if __name__ == '__main__': run(sys.argv[1], sys.argv[3:], sys.argv[2])
