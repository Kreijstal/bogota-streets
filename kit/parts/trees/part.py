"""Surveyed Bogotá trees for the packed corridor tiles.

  build_assets(out_dir)                              trees.glb + tree-atlas.png for the runtime
  tree(paint, kind, position, ground, yaw, seed)     near model into a Paint-like object (material street.trees)
  far_tree(paint, kind, position, ground, yaw, seed) two crossed far cards
  pit(paint, position, ground, yaw, guard)           tree pit in paving
  apply(assets_dir, tiles)                           places the census in packed tiles; the runtime draws them instanced

usage: part.py GAME_ASSETS [TILE...]      (run after city_blocks.py, before any later step that adds surfaces under trees)
"""
import sys; sys.dont_write_bytecode = True
import collections, functools, gzip, hashlib, json, math, time, xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
R = Path('/opt/bogota/project'); HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(R / 'src/tools/corridor'), str(R / 'src/prep/corridor')]
import numpy as np, shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import tree_models as tm
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, write_glb
from roadside_fixtures import read_glb
from route_grade import ground_at

MARK, MATERIAL = 'surveyedTrees', 'street.trees'; SIZE, STEP, PLAN = 640, 16, [0, 2]; CORE = (-280, -815, 240, 800)
KX = 111320 * math.cos(math.radians(4.6368)); KZ = 110574
MIN_HEIGHT = .9          # census seedlings below this are recorded, not drawn
KIND = {k: i for i, k in enumerate(tm.KINDS)}
# crown radius as a share of height, smallest, largest. ESTIMATED: the census has no crown field.
CROWN = dict(shrub=(.50, .35, 1.9), round_s=(.36, .35, 2.2), round=(.36, 1.4, 6.), spread=(.34, 1.6, 7.), feathery=(.30, .9, 5.), weeping=(.42, .6, 4.5), cypress=(.17, .35, 2.4),
             araucaria=(.25, .35, 3.2), pine=(.26, .5, 4.2), chicala=(.40, .4, 2.6), yucca=(.32, .4, 1.8), phoenix=(.62, .7, 3.3), waxpalm=(.26, 1.2, 2.8))
TINTS = {'plain': (1, 1, 1), 'dark': (.74, .84, .74), 'olive': (1.0, .95, .76), 'light': (1.06, 1.08, .86), 'grey': (.84, .93, .88), 'blue': (.82, .96, 1.02), 'red': (1.16, .90, .80), 'yellow': (1.40, 1.26, .72)}
TINT = {k: i for i, k in enumerate(TINTS)}
# first match wins: (words in the common name, tall kind, tint)
SPECIES = [(('palma yuca', 'palma de yuca', 'yuca,', 'palma cinta'), 'yucca', 'plain'), (('palma de cera', 'washingtoniana', 'sancona', 'botella'), 'waxpalm', 'blue'), (('palma alejandra', 'payanesa', 'areca'), 'waxpalm', 'light'), (('palma', 'datiles'), 'phoenix', 'plain'),
    (('araucaria',), 'araucaria', 'plain'), (('eucalipto pomarroso',), 'round', 'red'), (('eucalipto de flor',), 'round', 'olive'), (('ciprés', 'cipres', 'tuya', 'thuja'), 'cypress', 'plain'), (('pino', 'romer', 'cedro del'), 'pine', 'plain'),
    (('calistemo', 'falso pimiento', 'sauce'), 'weeping', 'plain'), (('acacia morada',), 'feathery', 'red'), (('acacia japonesa',), 'feathery', 'dark'), (('acacia', 'eucalipto', 'casuarina', 'grevil'), 'feathery', 'grey'),
    (('chicala rosado',), 'round', 'light'), (('chicala', 'alcaparro', 'retamo'), 'chicala', 'plain'), (('urap', 'nogal', 'cedro', 'aliso', 'alamo', 'álamo'), 'spread', 'plain'), (('liquidambar', 'roble', 'guayacan', 'sangregao'), 'spread', 'olive'),
    (('caucho', 'magnolio', 'jazmin de la china', 'holly'), 'round', 'dark'), (('cerezo', 'eugenia', 'jazmin del cabo'), 'round', 'olive'), (('sauco', 'higuerillo', 'cajeto'), 'round', 'light')]
BUSHES = ('cayeno', 'abutilon', 'fucsia', 'poligala', 'hayuelo', 'caballero de la noche', 'ligustrum', 'carbonero', 'arrayan', 'durazno', 'feijoa', 'sietecueros', 'corono', 'té de', 'holly')


def digest(key): return int.from_bytes(hashlib.blake2b(str(key).encode(), digest_size=8).digest(), 'little')
def species_kind(name, h):
    n = name.lower(); kind, tint = next(((k, t) for w, k, t in SPECIES if any(x in n for x in w)), ('round', 'plain'))
    if kind == 'waxpalm' and h < 4: kind = 'phoenix'
    if h < 3 and any(b in n for b in BUSHES): kind = 'shrub'
    elif kind in ('round', 'spread') and h < 5.5: kind = 'round_s'
    elif kind == 'feathery' and h < 3.5: kind, tint = 'round_s', 'grey'
    return kind, tint
def crown_radius(kind, h, seed=0): k, lo, hi = CROWN[kind]; return float(np.clip(k * h * (.88 + .24 * (seed % 997) / 996), lo, hi))


@functools.lru_cache(None)
def assets(): return tm.build()
@functools.lru_cache(None)
def unit_model(kind):
    """Near model scaled to height 1 and crown radius 1."""
    t, H, Rr, base = assets()[1][kind]; t = t.copy(); t[:, :, :3] /= (Rr, H, Rr); n = t[:, :, 3:6] * (Rr, H, Rr) / math.sqrt(Rr * H); t[:, :, 3:6] = n / np.linalg.norm(n, axis=2, keepdims=True); return t, base / H


def _emit(paint, tris, position, ground, yaw, scale):
    c, s = math.cos(yaw), math.sin(yaw); M = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); p = (tris[:, :, :3] * scale) @ M + (position[0], ground, position[1]); n = tris[:, :, 3:6] @ M
    paint.parts[MATERIAL].extend(np.concatenate((p, n, tris[:, :, 6:8]), 2))
def tree(paint, kind, position, ground, yaw=0., seed=0, height=None, radius=None):
    t, _ = unit_model(kind); H = height or assets()[1][kind][1]; r = radius or crown_radius(kind, H, seed); _emit(paint, t, position, ground, yaw, (r, H, r)); return len(t)
def far_tree(paint, kind, position, ground, yaw=0., seed=0, height=None, radius=None):
    H = height or assets()[1][kind][1]; r = (radius or crown_radius(kind, H, seed)) * 1.12; m = tm.Mesh(); uv = [tm.slot_uv(kind, *q) for q in ((0, 1), (1, 1), (1, 0), (0, 0))]
    for a in (0, math.pi / 2): d = np.array([math.cos(a), 0, math.sin(a)]); m.quad([-r * d - (0, .02 * H, 0), r * d - (0, .02 * H, 0), r * d + (0, 1.04 * H, 0), -r * d + (0, 1.04 * H, 0)], tm.unit((-d[2], .8, d[0])), uv, [1.] * 3)
    _emit(paint, m.array(), position, ground, yaw, 1.); return len(m.t)
def pit(paint, position, ground, yaw=0., guard=False): t = tm.pit_model(guard); _emit(paint, t, position, ground, yaw, 1.); return len(t)


def build_assets(out):
    """One GLB node per near model; the pit models are pit and pit_guard. The far cell of a kind is slot_box(kind)."""
    from PIL import Image
    out = Path(out); (out / 'textures').mkdir(parents=True, exist_ok=True); img, models = assets(); Image.fromarray(img).save(out / 'textures/tree-atlas.png', optimize=True)
    doc = dict(asset=dict(version='2.0', generator='Bogotá trees'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[dict(name=MATERIAL, alphaMode='MASK', doubleSided=True)], bufferViews=[], accessors=[]); data = bytearray(); info = {}
    for k in (*tm.KINDS, 'pit', 'pit_guard'):
        t = unit_model(k)[0] if k in KIND else tm.pit_model(k == 'pit_guard'); v, ix = np.unique(np.round(t.reshape(-1, 11), 5).astype('<f4'), axis=0, return_inverse=True); ix = ix.reshape(-1).astype('<u2'); at = {}
        for name, a, b, kind in (('POSITION', 0, 3, 'VEC3'), ('NORMAL', 3, 6, 'VEC3'), ('TEXCOORD_0', 6, 8, 'VEC2'), ('COLOR_0', 8, 11, 'VEC3')):
            q = np.ascontiguousarray(v[:, a:b]); at[name] = add_accessor(doc, data, q, 5126, len(q), kind, 34962, [q.min(0).tolist(), q.max(0).tolist()] if a == 0 else None)
        doc['meshes'].append(dict(name=k, primitives=[dict(attributes=at, indices=add_accessor(doc, data, ix, 5123, len(ix), 'SCALAR', 34963), material=0)])); doc['nodes'].append(dict(name=k, mesh=len(doc['meshes']) - 1)); doc['scenes'][0]['nodes'].append(len(doc['nodes']) - 1); info[k] = len(t)
    doc['extras'] = dict(kinds=list(tm.KINDS), tints=[list(v) for v in TINTS.values()], far=[[*tm.slot_uv(k, 0, 0), *tm.slot_uv(k, 1, 1)] for k in tm.KINDS]); write_glb(out / 'trees.glb', doc, data, compress=False); return info


# ---------------------------------------------------------------- what is already in a tile
SEATS = {'ground.grass': 0, 'ground.shrubs': 0, 'ground.walks': 1, 'ground.sidewalk': 1, 'ground.brickPavers': 1, 'ground.pavement': 2, 'ground.paversA25': 1, 'ground.clayRunningBond': 1, 'ground.claySquare': 1}
WATER = {'canal.water', 'water', 'water.channel'}
def base_name(n): return n.split('.', 1)[1] if n.startswith(('dorado.', 'carrera33.')) else n
def is_road(n): n = base_name(n); return n in ('m6', 'm7', 'ramp') or n.startswith(('road.asphalt', 'road.trunk', 'road.concrete', 'road.pavers', 'road.busway', 'road.cycleway', 'nqs.asphalt', 'nqs.busway', 'tunnel.floor', 'tunnel.busway'))
def is_deck(n): n = base_name(n); return n.startswith(('bridge.deck', 'bridge.footdeck', 'station.floor', 'nqs.parapet', 'nqs.retaining'))


@functools.lru_cache(12)
def packet(assets_dir, tile):
    f = Path(assets_dir) / f'corridor/{tile}.json'; return json.loads(f.read_bytes()) if f.exists() else None
@functools.lru_cache(12)
def scene(assets_dir, tile):
    """Obstacles and seating surfaces of one tile in world coordinates."""
    f = Path(assets_dir) / f'corridor/{tile}.glb.gz'
    if not f.exists(): return None
    doc, raw = read_glb(f); org = np.array([int(v) * SIZE for v in tile.split('_')], float); shift = np.array([org[0], 0, org[1]])
    pk = packet(assets_dir, tile); G = np.asarray(pk['ground']); road, deck, water, seat = [], [], [], ([], [])
    def rough(p): i = np.clip(np.rint((p - org) / STEP).astype(int), 0, len(G) - 1); return G[i[:, 0], i[:, 1]]
    for node, part in ((n, p) for n in doc['nodes'] if 'mesh' in n for p in doc['meshes'][n['mesh']]['primitives']):
        scale, origin = np.asarray(node.get('scale', (1, 1, 1)), float), np.asarray(node.get('translation', (0, 0, 0)), float); n = doc['materials'][part['material']]['name']; b = base_name(n)
        if not (is_road(n) or is_deck(n) or b in WATER or b in SEATS): continue
        v, ix = mesh_arrays(doc, raw, part, scale, origin); t = v[ix][:, :, :3] + shift; q = t[:, :, PLAN]; e, g = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; keep = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) > 2e-3; t = t[keep]
        if not len(t): continue
        if b in SEATS: nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); up = np.abs(nrm[:, 1]) > .6 * np.linalg.norm(nrm, axis=1); seat[0].append(t[up]); seat[1].append(np.full(up.sum(), SEATS[b])); continue
        if b in WATER: water.append(t); continue
        high = t[:, :, 1].mean(1) - rough(t[:, :, PLAN].mean(1)) > 2.4
        if is_deck(n): deck.append(t)
        else: road.append(t[~high]); deck.append(t[high])
    cat = lambda a: np.concatenate(a) if a else np.zeros((0, 3, 3))
    lanes = [np.asarray(l['localCenterline'])[:, PLAN] + org for l in pk['lanes'] if not l.get('underground') and len(l['localCenterline']) > 1]
    walls = [sh.Polygon(np.asarray(r) + org).buffer(0) for c in pk['physics'] + [{'kind': 'building', 'footprintParts': pk.get('buildingOutlines', [])}] if c['kind'] == 'building' for r in c.get('footprintParts', []) if len(r) > 2]
    for c in pk['physics']:
        if c['kind'] in ('building', 'pier') and not c.get('footprintParts'): x, _, z = c['localCenter']; a, _, d = c['halfExtents']; w = c.get('rotationYXZ', [0, 0, 0])[1]; k, s = math.cos(w), math.sin(w); walls.append(sh.Polygon([(x + org[0] + u * a * k + v * d * s, z + org[1] - u * a * s + v * d * k) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    posts, stations = [], []
    for p in pk['placements']:
        x, _, z = p['localPosition']; x += org[0]; z += org[1]
        if p['asset'] == 'station.standard': L = (p.get('parameters') or {}).get('len') or 46.08; s, c = math.sin(p['yaw']), math.cos(p['yaw']); stations.append(sh.LineString([(x - 19 * s, z - 19 * c), (x + L * s, z + L * c)]).buffer(3.2, cap_style='flat'))
        elif p['asset'] in ('utility.pole', 'signal.parametric'): posts.append((x, z))
    return dict(road=cat(road), deck=cat(deck), water=cat(water), seat=cat(seat[0]), paved=np.concatenate(seat[1]) if seat[1] else np.zeros(0), lanes=lanes, walls=walls, posts=posts, stations=stations)


class Obstacles:
    def __init__(s, assets_dir, tile):
        a, b = map(int, tile.split('_')); near = [f'{a + i}_{b + j}' for i in (0, -1, 1) for j in (0, -1, 1)]; S = [q for q in (scene(assets_dir, t) for t in near) if q]; s.packets = {t: packet(assets_dir, t) for t in near if packet(assets_dir, t)}; box = np.array([a, b]) * SIZE; lo, hi = box - 12, box + SIZE + 12
        def tris(k): t = np.concatenate([q[k] for q in S]); p = t[:, :, PLAN]; m = ((p.max(1) > lo) & (p.min(1) < hi)).all(1); return t[m], m
        flat = lambda t: sh.STRtree(sh.polygons(t[:, :, PLAN]))
        s.road = flat(tris('road')[0]); s.water = flat(tris('water')[0]); s.decks = tris('deck')[0]; s.deck = flat(s.decks); s.lane = sh.STRtree([sh.LineString(l) for q in S for l in q['lanes']]); s.wall = sh.STRtree([w for q in S for w in q['walls']])
        s.station = sh.STRtree([w for q in S for w in q['stations']]); s.post = cKDTree(np.array([p for q in S for p in q['posts']] or [(1e9, 1e9)])); s.seats, m = tris('seat'); s.paved = np.concatenate([q['paved'] for q in S])[m]; s.seat = flat(s.seats)
    @staticmethod
    def dist(tree, p, cap=9.):
        out = np.full(len(p), cap)
        if len(tree.geometries): (i, _), d = tree.query_nearest(sh.points(p), max_distance=cap, return_distance=True, all_matches=False); out[i] = d
        return out
    def clear(s, p):
        """Free distance for the trunk, plus distances that limit the crown."""
        road, lane, wall, deck, water, st = (s.dist(t, p) for t in (s.road, s.lane, s.wall, s.deck, s.water, s.station)); post = s.post.query(p)[0]
        return dict(road=np.minimum(road - .45, lane - 2.25), building=wall - .45, deck=deck - .6, water=water - .6, station=st - .6, post=post - .7), dict(lane=lane - 1.55, wall=wall, deck=deck, post=post)
    def seating(s, p):
        """Highest surveyed surface under each point near the terrain, and whether it is paved."""
        g = np.array([ground_at(s.packets, SIZE, STEP, *q) for q in p], float); y, paved = g.copy(), np.zeros(len(p)); found = np.zeros(len(p), bool); i, j = s.seat.query(sh.points(p), predicate='intersects')
        if len(i):
            t = s.seats[j]; a = t[:, 0][:, PLAN]; e, f, q = t[:, 1][:, PLAN] - a, t[:, 2][:, PLAN] - a, p[i] - a; d = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]; u = (q[:, 0] * f[:, 1] - q[:, 1] * f[:, 0]) / d; v = (e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0]) / d; h = t[:, 0, 1] + u * (t[:, 1, 1] - t[:, 0, 1]) + v * (t[:, 2, 1] - t[:, 0, 1])
            for k in np.argsort(h):
                n = i[k]
                if abs(h[k] - g[n]) < 1.2: y[n], paved[n], found[n] = h[k], s.paved[j[k]], True
        return y, paved, found


def parts_of(tris):
    """Label connected triangles after welding at 1 cm."""
    key = np.unique(np.rint(tris[:, :, :3].reshape(-1, 3) * 100).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3); n = key.max() + 1
    return connected_components(coo_matrix((np.ones(len(key) * 2), (np.r_[key[:, 0], key[:, 0]], np.r_[key[:, 1], key[:, 2]])), (n, n)), directed=False)[1][key[:, 0]]
def boxes(tris, lab):
    order = np.argsort(lab, kind='stable'); L = lab[order]; at = np.flatnonzero(np.r_[True, L[1:] != L[:-1]]); p = tris[order][:, :, :3]; return L[at], np.minimum.reduceat(p.min(1), at), np.maximum.reduceat(p.max(1), at), np.diff(np.r_[at, len(L)])


def old_trees(geo):
    """Find the earlier generated trees: three leaf blobs of 80 triangles around a five-sided trunk, and the smooth canopies of calle39bis."""
    found, drop = [], {}; dirt = geo.get('ground.dirt', np.zeros((0, 3, 8)))
    if not len(dirt): return found, drop
    dl = parts_of(dirt); ids, lo, hi, _ = boxes(dirt, dl); wide = (hi - lo)[:, PLAN].max(1); stem = (wide < 1.3) & (hi[:, 1] - lo[:, 1] > .5) & (hi[:, 1] - lo[:, 1] > 1.6 * wide); ids, lo, hi = ids[stem], lo[stem], hi[stem]
    if not len(ids): return found, drop
    near = cKDTree(((lo + hi) / 2)[:, PLAN]); used = set()
    # crowns that kept the lawn material or were restyled for the Calle 26 bridge are recognised by size and triangle count
    for name in ('tree.leaves', 'street.canopy', 'ground.grass', 'bridge.foliage'):
        if name not in geo: continue
        t = geo[name]; lab = parts_of(t); li, l0, l1, count = boxes(t, lab); d, j = near.query(((l0 + l1) / 2)[:, PLAN]); e = l1 - l0; ok = (d < 4.2) & (l1[:, 1] > lo[j, 1] + 1.2)
        if name in ('ground.grass', 'bridge.foliage'): ok &= (e[:, 1] > 1.2) & (e.max(1) < 14) & (e[:, 1] > .5 * e[:, PLAN].max(1)) & (count >= 50) & (count <= (95 if name == 'ground.grass' else 260))
        drop[name] = np.isin(lab, li[ok])
        for k in np.unique(j[ok]):
            m = ok & (j == k); used.add(ids[k]); found.append((*((lo[k] + hi[k]) / 2)[PLAN], float(l1[m, 1].max() - lo[k, 1] - (.12 if name == 'street.canopy' else .3)), name))
    drop['ground.dirt'] = np.isin(dl, list(used)); return found, drop


@functools.lru_cache(None)
def census(): return json.loads(gzip.open(HERE / 'census.json.gz').read())
def mapped_nodes(tile):
    f = R / f'osm/candelaria_{tile}.osm'
    if not f.exists(): return np.zeros((0, 2))
    return np.array([((float(n.get('lon')) + 74.0793) * KX, (4.6368 - float(n.get('lat'))) * KZ) for n in ET.parse(f).getroot().iter('node') if any(t.get('k') == 'natural' and t.get('v') == 'tree' for t in n.findall('tag'))]).reshape(-1, 2)


def place(assets_dir, tile, old):
    D = census(); org = np.array([int(v) * SIZE for v in tile.split('_')]); ob = Obstacles(assets_dir, tile); rows, log = [], []; stats = collections.Counter()
    todo = []
    for key, x, z, h, sp, *_ in D['tiles'].get(tile, []):
        if CORE[0] < x < CORE[2] and CORE[1] < z < CORE[3]: log.append((key, 'downtown world')); continue
        if h is None or h < MIN_HEIGHT: log.append((key, 'seedling')); continue
        if h > 45: log.append((key, 'height error')); continue
        todo.append((key, x, z, h, D['species'][sp], 0))
    # an earlier tree survives only where the census is silent: none within 40 m, or a mapped OSM tree with none within 6 m
    a, b = map(int, tile.split('_')); around = [r[1:3] for i in (-1, 0, 1) for j in (-1, 0, 1) for r in D['tiles'].get(f'{a + i}_{b + j}', [])]; near = cKDTree(np.array(around or [(1e9, 1e9)], float)); osm = mapped_nodes(tile); osm = cKDTree(osm) if len(osm) else None
    for x, z, h, src in old:
        p = np.array([x, z]) + org; q = near.query(p)[0]; mapped = osm is not None and osm.query(p)[0] < .6
        if CORE[0] < p[0] < CORE[2] and CORE[1] < p[1] < CORE[3]: stats['old in downtown'] += 1
        elif src == 'street.canopy' or q < (6 if mapped else 40): stats['old replaced'] += 1
        else: s = digest(f'{tile}/{x:.1f}/{z:.1f}'); todo.append((f'old-{tile}-{x:.1f}-{z:.1f}', *p, h, ('Jazmin del cabo', 'Urapan', 'Caucho')[s % 3], 1)); stats['old kept as new model'] += 1
    if not todo: return rows, log, stats
    todo.sort(key=lambda t: (t[5], -t[3], t[0])); P = np.array([t[1:3] for t in todo], float); hold, limit = ob.clear(P); free = np.min(list(hold.values()), 0); final, moved = P.copy(), np.zeros(len(P)); inside = lambda q: ((q >= org + .8) & (q <= org + SIZE - .8)).all(1)
    for step in (.4, .8, 1.2, 1.6):   # the game's kerbs can sit a little outside the real ones
        for k in range(12):
            bad = np.flatnonzero(free < 0)
            if not len(bad): break
            q = P[bad] + step * np.array([math.cos(k * math.pi / 6), math.sin(k * math.pi / 6)]); h2, _ = ob.clear(q); ok = (np.min(list(h2.values()), 0) >= 0) & inside(q); final[bad[ok]] = q[ok]; moved[bad[ok]] = step; free[bad[ok]] = 0
    names = list(hold); why = [names[i] for i in np.argmin(list(hold.values()), 0)]; hold, limit = ob.clear(final); y, paved, found = ob.seating(final); taken = np.zeros((0, 2)); kept, pits = [], []
    for i, (key, _, _, h, name, legacy) in enumerate(todo):
        if free[i] < 0: log.append((key, 'blocked by ' + why[i])); continue
        if not np.isfinite(y[i]): log.append((key, 'no ground')); continue
        if len(taken) and np.min(np.linalg.norm(taken - final[i], axis=1)) < (.45 if h < 3 else .8): log.append((key, 'same spot as a taller tree')); continue
        s = digest(key); kind, tint = species_kind(name, h); r = want = crown_radius(kind, h, s); low = unit_model(kind)[1] * h
        if low < 4.7: r = min(r, max(limit['lane'][i], 0) / .98)             # keep low foliage out of the bus envelope
        j = ob.deck.query(sh.Point(final[i]).buffer(min(want * 1.15, 8.5)))
        if len(j) and ob.decks[j][:, :, 1].min() - y[i] < h + .8: r = min(r, limit['deck'][i] / 1.2)
        r = min(r, limit['wall'][i] + 1.0)                                      # a crown may brush a facade
        if r < .42 * want: log.append((key, 'crown has no room')); continue
        spot = 0 if not paved[i] or not found[i] or kind == 'shrub' and h < 1.5 else 1 + ((s >> 20) % 2 if paved[i] == 1 else 0)   # steel hoops only on laid sidewalks
        if spot and min(limit['wall'][i], limit['lane'][i] + 1.2, hold['road'][i] + .45) < .74: spot = 0
        if spot:   # trees planted close together share one opening
            d = min((math.hypot(*(final[i] - q)) for q in pits), default=9.)
            if d < 1.6: spot = 0
            elif d < 2.6: spot = 1
            if spot: pits.append(final[i])
        taken = np.vstack((taken, final[i])); kept.append(i)
        rows.append([int(round(v * 100)) for v in (final[i][0] - org[0], y[i], final[i][1] - org[1])] + [KIND[kind], int(round(h * 100)), int(round(r * 100)), s % 360, TINT[tint], spot, legacy]); log.append((key, 'placed' if not moved[i] else f'placed, moved {moved[i]:.1f} m'))
    stats['kept'] = len(kept); return rows, log, stats


def build(job):
    assets_dir, tile = job; t0 = time.time(); path = Path(assets_dir) / f'corridor/{tile}.glb.gz'; doc, raw = read_glb(path)
    if MARK in doc.get('extras', {}): return tile, None, None, None
    node = next(n for n in doc['nodes'] if n.get('name') == tile); scale, origin = np.asarray(node['scale'], float), np.asarray(node['translation'], float); prims = doc['meshes'][node['mesh']]['primitives']; geo, where = {}, collections.defaultdict(list)
    for p in prims:
        n = doc['materials'][p['material']]['name']
        if n in ('tree.leaves', 'street.canopy', 'ground.dirt', 'ground.grass', 'bridge.foliage'): v, ix = mesh_arrays(doc, raw, p, scale, origin); where[n].append((p, v[ix]))
    geo = {n: np.concatenate([t for _, t in v]) for n, v in where.items()}; old, drop = old_trees(geo); rows, log, stats = place(assets_dir, tile, old); data = bytearray(raw); removed = 0
    for n, mask in drop.items():
        at = 0
        for p, t in where[n]:
            m = mask[at:at + len(t)]; at += len(t); removed += int(m.sum())
            if m.all(): prims.remove(p)
            elif m.any(): append_geometry(doc, data, p, t[~m].reshape(-1, 8), origin, scale, add_accessor)
    stats['old found'] = len(old); doc.setdefault('extras', {})[MARK] = dict(trees=len(rows), removed=removed); return tile, (doc, data), rows, dict(stats=stats, removed=removed, log=log, secs=round(time.time() - t0, 1), draws=len(prims))


def apply(assets_dir, tiles=None, jobs=2):
    """Every tile is read before any is written, so the result does not depend on tile order."""
    assets_dir = str(Path(assets_dir).resolve()); cor = Path(assets_dir) / 'corridor'
    if str(R) in assets_dir + '/': raise SystemExit('refusing to edit the project')
    idx = json.loads((cor / 'index.json').read_bytes()); tiles = list(tiles or sorted(idx['tiles'])); build_assets(cor); [unit_model(k) for k in tm.KINDS]
    with ProcessPoolExecutor(jobs) as ex: results = list(ex.map(build, [(assets_dir, t) for t in tiles], chunksize=4))
    report = {}
    for tile, mesh, rows, info in results:
        if mesh is None: print(tile, 'already done'); continue
        doc, data = mesh; pk = json.loads((cor / f'{tile}.json').read_bytes()); pk['trees'] = rows; write_glb(cor / f'{tile}.glb.gz', doc, compact_views(doc, data)); (cor / f'{tile}.json').write_text(json.dumps(pk, ensure_ascii=False, separators=(',', ':')))
        s = idx['tiles'][tile]; s['triangles'] += 2 * len(rows) - info['removed']; s['draws'] = info['draws'] + bool(rows); why = collections.Counter(w.split(', moved')[0] for _, w in info['log']); report[tile] = dict(trees=len(rows), surveyed=sum(1 for r in rows if not r[9]), census=len(census()['tiles'].get(tile, [])), moved=sum('moved' in w for _, w in info['log']), pits=sum(r[8] > 0 for r in rows), removedTriangles=info['removed'], **info['stats'], outcome=why, log=info['log']); print(tile, len(rows), dict(info['stats']), dict(why), info['secs'], 's', flush=True)
    idx['trees'] = dict(models='trees.glb', texture='tree-atlas.png'); (cor / 'index.json').write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':'))); return report


if __name__ == '__main__':
    rep = apply(sys.argv[1], sys.argv[2:]); out = HERE / 'placement.json'; old = json.loads(out.read_bytes()) if out.exists() else {}; old.update(rep); out.write_text(json.dumps(old, ensure_ascii=False, indent=0, separators=(',', ':')))
