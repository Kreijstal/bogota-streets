"""Bogotá sidewalk surfaces: restyle stretches of sidewalk, fill the ground up to the building fronts, add kerb ramps and tactile strips.

  part.py apply  ASSETS [--sections FILE] TILE...    restyle packed tiles (run after city_blocks.py)
  part.py locate X Z [--look DEGREES]                street, side, metre mark and current type at a world point
  part.py check  FILE                                validate a sections file

All positions are world metres (+X east, +Z south). Streets are OpenStreetMap ways; a metre mark is the distance
along the way in its own node order, so both sides of a tile edge compute the same section borders and joints.

Sections file (paving-sections.json), one entry per street, side and stretch:
  version 1; default: type used without evidence ('neutral'); draw: 'confirmed' (default) or 'probable' = lowest confidence drawn
  sections[]: id unique name; way OSM way id; side left|right|both seen in node order; from, to metre marks (to null = end)
    type one of TYPES; frontage paved|garden|none = ground between sidewalk and building; ramps true|false (default true)
    surface 'walk' (default) or 'road'; a road section takes a type of ROAD_TYPES, side both, and repaves the carriageway
    surface 'flush': the whole width between across [d0, d1] (metres right of the way) is one level without kerbs: at road level with a type
      of ROAD_TYPES (removes median islands on a crossing), at sidewalk level with a sidewalk type (a street mouth paved through, ramp to the road)
    path {offsetM, widthM} only with type lawn: an asphalt path through the lawn, offsetM from the street centre to its middle
    planter {setbackM, heightM, wall} only with type planter: raised bed on the strip, wall 'stripe', 'red' or 'concrete'
    guide true|false tactile strip, guideOffsetM from the kerb
    confidence confirmed (photos from two trips) | probable (one trip) | unconfirmed; evidence [{photo, trip, year}]; note, street free text
Get way, side and metre mark for a photo position with 'locate'; run 'check' before 'apply'. The same pictures sometimes
exist under two sequence ids: that is one trip.
"""
import collections, json, math, sys, time, xml.etree.ElementTree as ET, zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
R = Path('/opt/bogota/project'); sys.dont_write_bytecode = True
for p in (R / 'src/tools/corridor', R / 'src/prep/corridor', Path(__file__).parent):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import numpy as np, shapely as sh
import atlas
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, write_glb
from regulatory_signage import Paint
from roadside_fixtures import read_glb
from route_grade import ground_at
from tunnel_calle26 import triangles

MATERIAL, GRASS, MARK, SIZE, STEP = 'ground.walks', 'ground.grass', 'sidewalkSections', 640, 16
KX, KZ = 111320 * math.cos(math.radians(4.6368)), 110574
ROWS = atlas.layout(); WALK_H = .158          # sidewalk top above the road level given by ground_at
FRONT = 14.                                   # how far a frontage surface may reach behind the sidewalk
EXT = 5.                                      # a street's pattern also covers the corner past its end

# strips from the kerb outward: (atlas row or GRASS, width in metres); the last strip runs to the building
TYPES = {
    'neutral': [('concrete', None)],                                                  # no evidence: plain poured concrete
    'poured_cracked': [('cracked', None)],
    'lot_patchwork': None,                                                            # each house front paves its own stretch
    'slab_grey': [('slab', None)],
    'a25_grey': [('band', .4), ('a25_grey', 1.6), ('band', .4), ('a25_grey', None)],
    'clay_banded': [('a25_clay', 1.2), ('band', .4), ('a25_clay', None)],
    'clay_herringbone': [('a25_clay_hb', None)],
    'clay_square': [('clay_square', None)],
    'avenue_two_strip': [('a25_clay', 1.2), ('band', .2), ('a25_grey', None)],
    'clay_two_tone': [('a25_buff', 2.), ('band', .4), ('a25_clay', None)],           # buff strip at the kerb, red to the building
    'tile_diagonal': [('checker', None)],                                             # red and cream squares set on the diagonal
    'lawn': [(GRASS, None)],                                                          # whole strip is grass, e.g. a central strip
    'planter': [('slab', None)],                                                  # kerb ledge; planters() builds the raised bed
    'mall': [('a25_clay', 3.2), ('band', .4), ('mixed', None)],                     # pedestrian Carrera 7: paver lane in the middle, mixed stone slabs to the shops
    'mixed_slabs': [('mixed', None)],
    'verge_concrete': [(GRASS, 1.1), ('concrete', None)],
    'verge_slab': [(GRASS, 1.1), ('slab', None)],
}
LOTS = (('concrete', .36), ('cracked', .72), ('slab', .80), ('checker', .92), ('redtile', 1.)); LOT_DEPTH = 1.6
ROAD_TYPES, PATH, SHRUB, DIRT = {'slab_concrete': 'road.concrete', 'slab_worn': 'road.concrete.worn', 'slab_red': 'road.concrete.red'}, 'road.cycleway', 'ground.shrubs', 'ground.dirt'    # carriageway finishes; default asphalt is left alone
KERB = .2                                     # visible width of the kerb stone; the rest of the wide cap takes the sidewalk's surface
FRONTAGES = ('paved', 'garden', 'none'); CONFIDENCE = ('confirmed', 'probable', 'unconfirmed')
RANK = {k: i for i, k in enumerate(('trunk', 'primary', 'secondary', 'tertiary', 'trunk_link', 'primary_link', 'secondary_link',
                                    'residential', 'unclassified', 'living_street', 'footway', 'steps', 'pedestrian'))}
MINOR = {'residential', 'unclassified', 'living_street'}

def rnd(*key): return zlib.crc32('|'.join(map(str, key)).encode()) / 2 ** 32

# ---------------------------------------------------------------- streets
class Way:
    def __init__(self, wid, tags, pts, marks):
        self.id, self.tags, self.kind = wid, tags, tags['highway']; keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > .02]
        self.p = pts[keep]; d = np.diff(self.p, axis=0); L = np.linalg.norm(d, axis=1); self.t = d / L[:, None]; self.s = np.r_[0, np.cumsum(L)]
        self.n = np.column_stack((-self.t[:, 1], self.t[:, 0])); self.length = self.s[-1]; self.walk = self.kind in ('footway', 'steps')
        # the same widths the tile builder uses (build_candelaria_tiles.py)
        if self.walk: self.road, self.d0, self.d1, self.sides = 0, -1.25, 1.25, (1,)
        elif self.kind == 'pedestrian': self.road, self.d0, self.d1, self.sides = 0, 0, 4.7, (1, -1)
        elif self.kind in MINOR: self.road = 3.1; self.d0, self.d1, self.sides = 3.42, 5.62, (1, -1)
        else:
            n = tags.get('lanes', '2'); self.road = max(3.4, (max(1, int(n)) if n.isdigit() else 2) * 1.75); self.d0, self.d1, self.sides = self.road + .4, self.road + 3.2, (1, -1)
        self.rank = (RANK[self.kind], int(wid)); self.crossings = sorted(self.s[int(np.argmin(np.linalg.norm(self.p - m, axis=1)))] for m in marks)
    def at(self, s):
        i = int(np.clip(np.searchsorted(self.s, s, 'right') - 1, 0, len(self.t) - 1)); return self.p[i] + self.t[i] * (s - self.s[i]), self.t[i], self.n[i]

@lru_cache(None)
def osm_tile(tile):
    f = R / f'osm/candelaria_{tile}.osm'; out = {}
    if not f.exists(): return out
    r = ET.parse(f).getroot(); N, cross = {}, set()
    for n in r.findall('node'):
        N[n.get('id')] = ((float(n.get('lon')) + 74.0793) * KX, (4.6368 - float(n.get('lat'))) * KZ)
        if any(g.get('k') == 'highway' and g.get('v') == 'crossing' for g in n.findall('tag')): cross.add(n.get('id'))
    for w in r.findall('way'):
        t = {g.get('k'): g.get('v') for g in w.findall('tag')}; refs = [x.get('ref') for x in w.findall('nd')]
        if t.get('highway') not in RANK or t.get('area') == 'yes' or t.get('tunnel', 'no') != 'no' or t.get('bridge', 'no') != 'no' or t.get('layer', '0').startswith('-'): continue
        if t['highway'] in ('footway', 'steps') and (t.get('footway') == 'crossing' or 'crossing' in t): continue
        if len(refs) < 2 or any(q not in N for q in refs): continue
        pts = np.array([N[q] for q in refs])
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).max() > .02: out[w.get('id')] = Way(w.get('id'), t, pts, [N[q] for q in refs if q in cross])
    return out

def streets(tile, malls=()):
    """Streets of a tile and its neighbours, most important first. Neighbours are included so shared edges agree."""
    tx, tz = map(int, tile.split('_')); W = {}
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for k, w in osm_tile(f'{tx+a}_{tz+b}').items():
                if k not in W or len(w.p) > len(W[k].p): W[k] = w
    return sorted((w for w in W.values() if w.kind != 'pedestrian' or w.id in malls), key=lambda w: w.rank)   # pedestrian streets only where a section describes them

# ---------------------------------------------------------------- section data
def check(data):
    """Return a list of problems; an empty list means the file can be used."""
    bad, spans = [], collections.defaultdict(list)
    if data.get('version') != 1: bad.append('version must be 1')
    if data.get('default', 'neutral') not in TYPES: bad.append('unknown default type')
    if data.get('draw', 'confirmed') not in ('confirmed', 'probable'): bad.append('draw must be confirmed or probable')
    ids = set()
    for k, s in enumerate(data.get('sections', [])):
        n = s.get('id') or f'#{k}'; e = s.get('evidence', [])
        if n in ids: bad.append(f'{n}: id used twice')
        ids.add(n)
        on_road = s.get('surface') == 'road'; whole = s.get('surface') == 'flush'
        if s.get('surface', 'walk') not in ('walk', 'road', 'flush'): bad.append(f'{n}: surface must be walk, road or flush')
        if s.get('type') not in (ROAD_TYPES if on_road else {**TYPES, **ROAD_TYPES} if whole else TYPES): bad.append(f'{n}: unknown type {s.get("type")}')
        if (on_road or whole) and s.get('side') != 'both': bad.append(f'{n}: a road or flush section needs side both')
        if whole and (s.get('to') is None or len(s.get('across', ())) != 2 or s['across'][0] >= s['across'][1] or s['to'] - s.get('from', 0) > 60): bad.append(f'{n}: flush needs to, across [d0, d1] and at most 60 m')
        if 'path' in s and (s.get('type') != 'lawn' or not s['path'].get('offsetM', 0) > s['path'].get('widthM', 0) / 2 > 0): bad.append(f'{n}: path needs type lawn, offsetM and widthM')
        if 'planter' in s and (s.get('type') != 'planter' or s['planter'].get('wall', 'stripe') not in ('stripe', 'red', 'concrete')): bad.append(f'{n}: planter options')
        if s.get('side') not in ('left', 'right', 'both'): bad.append(f'{n}: side must be left, right or both')
        if s.get('frontage', 'paved') not in FRONTAGES: bad.append(f'{n}: unknown frontage')
        if s.get('confidence') == 'test' and data.get('purpose') == 'visual-test': continue
        if s.get('confidence') not in CONFIDENCE: bad.append(f'{n}: confidence must be one of {CONFIDENCE}')
        if not str(s.get('way', '')).isdigit(): bad.append(f'{n}: way must be an OpenStreetMap way id')
        if any(not str(p.get('photo', '')).isdigit() or not p.get('trip') or not p.get('year') for p in e): bad.append(f'{n}: every evidence entry needs photo, trip and year')
        if s.get('confidence') == 'confirmed' and len({p.get('trip') for p in e}) < 2: bad.append(f'{n}: confirmed needs photos from two trips')
        if s.get('confidence') == 'probable' and not e: bad.append(f'{n}: probable needs at least one photo')
        a, b = s.get('from', 0), s.get('to')
        if b is not None and b <= a: bad.append(f'{n}: to must be beyond from')
        for side in ('left', 'right') if s.get('side') == 'both' else (s.get('side'),): spans[s.get('way'), side, s.get('surface', 'walk')].append((a, math.inf if b is None else b, n))
    for k, s in enumerate(data.get('streetTypes', [])):   # the usual sidewalk of a kind of street inside one surveyed area
        n = s.get('id') or f'street type {k}'; e = s.get('evidence', [])
        if s.get('type') not in TYPES or not s.get('kinds') or set(s['kinds']) - set(RANK) or len(s.get('box', ())) != 4 or s.get('road', 'slab_concrete') not in ROAD_TYPES: bad.append(f'{n}: needs type, kinds and box')
        if len({p.get('trip') for p in e}) < 2 or len(e) < 4: bad.append(f'{n}: needs four photos from two trips')
    for v in spans.values():
        v.sort(); bad += [f'{q[2]}: overlaps {p[2]}' for p, q in zip(v, v[1:]) if q[0] < p[1] - 1e-6]
    return bad

class Sections:
    def __init__(self, data):
        if (bad := check(data)): raise ValueError('; '.join(bad))
        self.default = dict(type=data.get('default', 'neutral'), frontage='paved', guide=False, ramps=False, id=None); self.types, self.kind = data.get('streetTypes', []), {}; self.ids = {str(s.get('way')) for s in data['sections']}; self.by = collections.defaultdict(list); self.roads = collections.defaultdict(list); self.flush = []
        for s in data['sections']:
            if s['confidence'] == 'unconfirmed' or s['confidence'] == 'probable' and data.get('draw', 'confirmed') != 'probable': continue   # kept in the file, drawn as the default
            if s.get('surface') == 'road': self.roads[str(s['way'])].append((s.get('from', 0), math.inf if s.get('to') is None else s['to'], s)); continue
            if s.get('surface') == 'flush': self.flush.append(s); continue
            for side in {'left': (-1,), 'right': (1,), 'both': (1, -1)}[s['side']]:
                self.by[str(s['way']), side].append((s.get('from', 0), math.inf if s.get('to') is None else s['to'], {**self.default, 'ramps': True, **s}))
    def known(self, way, side, s0, s1):
        """Does any photo-checked section touch this stretch? Known stretches win where the areas of two streets overlap."""
        return any(a < s1 and b > s0 for a, b, _ in self.by.get((way.id, side), ()))
    def breaks(self, way, side): return sorted({v for a, b, _ in self.by.get((way.id, side), ()) for v in (a, b) if 0 < v < way.length})
    def get(self, way, side, s):
        s = min(max(s, 0), way.length)
        for a, b, r in self.by.get((way.id, side), ()):
            if a <= s < b or (s == way.length and b >= s >= a): return r
        return self.usual(way)
    def usual(self, way):
        if way.id not in self.kind:   # decided by the middle of the street, so both tiles of a shared edge agree
            m = way.at(way.length / 2)[0]; t = next((t for t in self.types if way.kind in t['kinds'] and t['box'][0] <= m[0] < t['box'][2] and t['box'][1] <= m[1] < t['box'][3]), None)
            self.kind[way.id] = {**self.default, 'type': t['type'], 'id': t['id'], 'driveways': t.get('driveways', False), 'road': t.get('road'), 'paintedKerbs': t.get('paintedKerbs', (0, 0))} if t else self.default
        return self.kind[way.id]

# ---------------------------------------------------------------- exact cutting. A polygon is k x 6: xyz, normal
def slices(poly, f, cuts):
    """Split along f = each cut. Yields (piece, index); index i lies between cuts[i-1] and cuts[i]."""
    v = f(poly); i0, i1 = np.searchsorted(cuts, [v.min() + 1e-7, v.max() - 1e-7])
    if i0 >= i1: yield poly, int(i0); return
    rest = poly
    for i in range(i0, i1):
        v = f(rest) - cuts[i]; lo, hi = split(rest, v)
        if lo is not None: yield lo, i
        if hi is None: return
        rest = hi
    yield rest, int(i1)

def split(p, v):
    if (v <= 1e-7).all(): return p, None
    if (v >= -1e-7).all(): return None, p
    A, B = [], []; k = len(p)
    for i in range(k):
        a, b, va, vb = p[i], p[(i + 1) % k], v[i], v[(i + 1) % k]
        if va <= 1e-7: A.append(a)
        if va >= -1e-7: B.append(a)
        if (va < -1e-7 and vb > 1e-7) or (va > 1e-7 and vb < -1e-7): m = a + (b - a) * (va / (va - vb)); A.append(m); B.append(m)
    return (np.array(A) if len(A) > 2 else None), (np.array(B) if len(B) > 2 else None)

def inside(p, planes):
    """(inside or None, [outside pieces]) for half planes a*x + b*z + c >= 0."""
    out, whole = [], p
    for a, b, c in planes:
        lo, hi = split(p, a * p[:, 0] + b * p[:, 2] + c)
        if lo is not None: out.append(lo)
        if hi is None: return None, [whole]   # no overlap: leave the polygon in one piece
        p = hi
    return p, out

def size(p): a = p[1:, :3] - p[0, :3]; return np.linalg.norm(np.cross(a[:-1], a[1:]).sum(0)) / 2

class Sink(Paint):
    def __init__(self): super().__init__(); self.lawn, self.beds, self.checked, self.bare = [], [], [], []   # plan outlines painted as lawn, and (outline, section) of planter strips
    def poly(self, mat, p, uv):
        q = np.column_stack((p, uv)); a = np.array([[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)])
        ok = np.linalg.norm(np.cross(a[:, 1, :3] - a[:, 0, :3], a[:, 2, :3] - a[:, 0, :3]), axis=1) > 2e-5
        self.parts[mat].extend(a[ok])

def atlas_uv(row, u, v): top, high, m = ROWS[row]; return np.column_stack((u / atlas.U_M, top + high * v / m))

def fill(sink, poly, row, u, v):
    """Paint a polygon with one atlas row; v is split at every repeat so no texel of another row shows."""
    if row == GRASS: sink.poly(GRASS, poly, poly[:, [0, 2]]); return
    m = ROWS[row][2]; q = np.column_stack((poly, u, v)); k0 = math.floor(v.min() / m + 1e-6); k1 = math.ceil(v.max() / m - 1e-6)
    for part, i in slices(q, lambda p: p[:, 7], np.arange(k0 + 1, k1) * m):
        sink.poly(MATERIAL, part[:, :6], atlas_uv(row, part[:, 6], np.clip(part[:, 7] - (k0 + i) * m, 0, m)))

# ---------------------------------------------------------------- one side of one straight piece of street
class Cell:
    """Street piece i on one side. ext=True is the corner beyond a street end."""
    def __init__(self, way, i, side, near, far, end=0, ext=EXT):
        self.way, self.side, self.a, self.t, self.n, self.s0 = way, side, way.p[i], way.t[i], way.n[i] * side, way.s[i]
        def mitre(j, sign):   # plane through node j halving the bend; sign +1 keeps what follows
            t = way.t[i] + (way.t[i - 1] if sign > 0 and i else way.t[i + 1] if sign < 0 and i + 1 < len(way.t) else way.t[i])
            t = t / np.linalg.norm(t); return (sign * t[0], sign * t[1], -sign * t @ way.p[j])
        t, p0, p1 = self.t, way.p[i], way.p[i + 1]
        if end < 0: planes = [(-t[0], -t[1], t @ p0), (t[0], t[1], -t @ p0 + ext)]
        elif end > 0: planes = [(t[0], t[1], -t @ p1), (-t[0], -t[1], t @ p1 + ext)]
        else: planes = [mitre(i, 1), mitre(i + 1, -1)]
        self.planes = planes + [(self.n[0], self.n[1], -self.n @ self.a - near), (-self.n[0], -self.n[1], self.n @ self.a + far)]
        L = way.s[i + 1] - way.s[i]; self.len = L; bend = far * 1.2 if end == 0 else 0
        lo, hi = {0: (-bend, L + bend), -1: (-ext, 0), 1: (L, L + ext)}[end]
        q = [self.a + self.t * s + self.n * d for s, d in ((lo, near), (hi, near), (hi, far), (lo, far))]; self.flat = sh.Polygon(q)
        for a, b, c in self.planes[:2]: self.flat = sh.Polygon(half(np.array(self.flat.exterior.coords)[:-1], a, b, c)) if not self.flat.is_empty else self.flat
    def s(self, p): return (p[:, [0, 2]] - self.a) @ self.t + self.s0
    def d(self, p): return (p[:, [0, 2]] - self.a) @ self.n

def half(q, a, b, c):
    out = []; v = q @ (a, b) + c
    for i in range(len(q)):
        j = (i + 1) % len(q)
        if v[i] >= 0: out.append(q[i])
        if v[i] * v[j] < 0: out.append(q[i] + (q[j] - q[i]) * v[i] / (v[i] - v[j]))
    return out if len(out) > 2 else []

def cells(ways, box, near, far, roads_only=False, known=None):
    main, ends = [], []
    for w in ways:
        if roads_only and w.walk: continue
        for i in range(len(w.t)):
            if not sh.box(*np.minimum(w.p[i], w.p[i + 1]) - 25, *np.maximum(w.p[i], w.p[i + 1]) + 25).intersects(box): continue
            for side in w.sides:
                a, b = near(w), far(w); main.append(Cell(w, i, side, a, b))
                if i == 0: ends.append(Cell(w, i, side, a, b, -1, FRONT if roads_only else EXT))
                if i == len(w.t) - 1: ends.append(Cell(w, i, side, a, b, 1, FRONT if roads_only else EXT))
    if known: main, ends = (sorted(g, key=lambda c: not known.known(c.way, c.side, c.s0, c.s0 + 1e-6 + c.len)) for g in (main, ends))   # stable: streets stay in order of rank
    return [c for c in main + ends if not c.flat.is_empty and c.flat.is_valid and c.flat.area > .01]

def lot_cuts(way, lo, hi):
    """House-front borders every 6 m on average."""
    return [k * 6. + (rnd(way.id, k) - .5) * 2.4 for k in range(math.floor(lo / 6) - 1, math.ceil(hi / 6) + 2)]

def garden_cuts(way, lo, hi): return [q for k in range(math.floor(lo / 14) - 1, math.ceil(hi / 14) + 1) for q in (k * 14 + rnd(way.id, 'g', k) * 4, k * 14 + 4 + rnd(way.id, 'g', k) * 4)]

def pattern_cuts(cell, sections, lo, hi, far):
    """Every line where the frontage pattern changes: (from, to, [distances from the street centre])."""
    w = cell.way; edges = [lo - .1, *(b for b in sections.breaks(w, cell.side) if lo < b < hi), hi + .1]
    for a, b in zip(edges, edges[1:]):
        rec = sections.get(w, cell.side, (max(a, lo) + min(b, hi)) / 2); kind = rec['type']; garden = rec['frontage'] == 'garden'; lots = kind == 'lot_patchwork' and not garden
        inner = [a, *(v for v in (garden_cuts(w, a, b) if garden else lot_cuts(w, a, b) if lots else ()) if a < v < b), b]
        for u0, u1 in zip(inner, inner[1:]):
            if u1 - u0 < 1e-6: continue
            mid = (u0 + u1) / 2
            if garden and np.searchsorted(garden_cuts(w, a, b), mid) % 2 == 0: yield u0, u1, []; continue
            if lots: spec = [(lot_row(w, cell.side, mid), None)]
            else: spec = TYPES[kind] or [('concrete', None)]
            start, cuts = w.d0, []
            for row, width in spec:
                end = start + width if width else far
                if row != GRASS: m = ROWS[row][2]; cuts += [start + m * k for k in range(1, math.ceil((end - start) / m - 1e-9))]
                if width: cuts.append(end)
                start = end
            if lots and spec[0][0] in ('checker', 'redtile'): cuts.append(LOT_DEPTH + w.d1)
            yield u0, u1, sorted(cuts)

def lot_row(way, side, s):
    k = round(s / 6); k += (s >= k * 6. + (rnd(way.id, k) - .5) * 2.4) - 1; q = rnd(way.id, side, 'lot', k); return next(r for r, top in LOTS if q <= top)

def restyle(sink, poly, cell, sections, frontage=False):
    """Paint an existing surface polygon in the type of its street section. Shape and height stay untouched."""
    w = cell.way; v = cell.s(poly); cuts = sections.breaks(w, cell.side)
    for part, _ in slices(poly, cell.s, np.array(cuts)) if cuts else [(poly, 0)]:
        s = cell.s(part); rec = sections.get(w, cell.side, float(s.mean())); kind = rec['type']; garden = frontage and rec['frontage'] == 'garden'
        if frontage and rec['frontage'] == 'none': continue
        if not frontage and rec['id']: sink.checked.append(part[:, [0, 2]])
        if kind == 'lawn':
            sink.lawn.append(part[:, [0, 2]])
            if rec.get('bare'): sink.bare.append((part[:, [0, 2]], rec['bare']))
        elif kind == 'planter': sink.beds.append((part[:, [0, 2]], rec))
        if garden:   # lawns between paved entrances, the lot rhythm seen on Calle 104
            for bit, i in slices(part, cell.s, np.array(garden_cuts(w, s.min(), s.max()))):
                if i % 2: strips(sink, bit, cell, TYPES[kind] or [('concrete', None)])
                else: fill(sink, bit, GRASS, None, None)
        elif kind == 'lot_patchwork':
            edges = np.array(lot_cuts(w, s.min(), s.max()))
            for bit, i in slices(part, cell.s, edges):
                row = lot_row(w, cell.side, float(cell.s(bit).mean())); deep = [LOT_DEPTH + w.d1] if row in ('checker', 'redtile') else []
                for q, k in slices(bit, cell.d, np.array(deep)) if deep else [(bit, 0)]: fill(sink, q, 'cracked' if k else row, cell.s(q) - edges[max(i - 1, 0)], cell.d(q) - w.d0)   # own tiles reach the house front, not across open ground
        else: strips(sink, part, cell, TYPES[kind])

def strips(sink, poly, cell, spec):
    edge, cuts = cell.way.d0, []
    for _, width in spec[:-1]: edge += width; cuts.append(edge)
    starts = [cell.way.d0] + cuts
    if len(cuts) > 1 and cell.way.walk: spec, cuts, starts = spec[-1:], [], [cell.way.d0]
    for bit, i in slices(poly, cell.d, np.array(cuts)) if cuts else [(poly, 0)]: fill(sink, bit, spec[i][0], cell.s(bit), cell.d(bit) - starts[i])

def world_fill(sink, poly):
    """Sidewalk surfaces that belong to no street: plain concrete on the world grid."""
    n = poly[0, 3:6]
    if n[1] > .5: fill(sink, poly, 'concrete', poly[:, 0], poly[:, 2])
    else: t = np.array([-n[2], n[0]]) / max(math.hypot(n[0], n[2]), 1e-6); fill(sink, poly, 'concrete', poly[:, [0, 2]] @ t, poly[:, 1])

# ---------------------------------------------------------------- ramps and tactile strips
def kerb_ramp(paint, front, along, inward, ground, top=WALK_H, width=1.6, flare=.5, run=1.4, landing=.4, tactile=True):
    """Pedestrian kerb ramp. front: point on the road edge, along: unit vector along the kerb, inward: unit vector to the
    buildings, ground(x, z): road level. 16 triangles. Returns the footprint corners that must be cut from the old sidewalk."""
    front, along, inward = (np.asarray(v, float) for v in (front, along, inward)); w, W, D = width / 2, width / 2 + flare, run + landing
    def P(u, d, h): q = front + along * u + inward * d; return np.array([q[0], ground(*q) + h, q[1]])
    def face(row, pts, uv):
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0]); up = n[1] if abs(n[1]) > 1e-9 else -n[[0, 2]] @ inward
        if up < 0: pts, uv, n = pts[::-1], uv[::-1], -n
        n = n / np.linalg.norm(n); u, v = np.array(uv, float).T; paint.parts[MATERIAL].append(np.column_stack((pts, np.tile(n, (3, 1)), atlas_uv(row, u, v))))
    def tri(row, *q): face(row, np.array([P(*x) for x in q]), [(u + 4, d + .05) for u, d, _ in q])
    def quad(row, a, b, c, d): tri(row, a, b, c); tri(row, a, c, d)
    low = .012; quad('concrete', (-w, 0, low), (w, 0, low), (w, run, top), (-w, run, top))
    for s in (-1, 1):
        tri('concrete', (s * w, 0, low), (s * W, 0, top), (s * W, run, top)); tri('concrete', (s * w, 0, low), (s * W, run, top), (s * w, run, top))
        if landing: quad('concrete', (s * w, run, top), (s * W, run, top), (s * W, D, top), (s * w, D, top))
        face('concrete', np.array([P(s * w, 0, low), P(s * W, 0, -.05), P(s * W, 0, top)]), [(0, .1), (flare, .1), (flare, .3)])
        face('concrete', np.array([P(s * w, 0, low), P(s * w, 0, -.05), P(s * W, 0, -.05)]), [(0, .1), (0, .05), (flare, .05)])
    q = [(-w, run, top), (w, run, top), (w, D, top), (-w, D, top)]
    for k in ((0, 1, 2), (0, 2, 3)) if tactile and landing else (): face('warning', np.array([P(*q[i]) for i in k]), [(q[i][0] + w, q[i][1] - run) for i in k])
    return [front + along * u + inward * d for u, d in ((-W, -.03), (W, -.03), (W, D), (-W, D))]

def tactile_guide(paint, a, b, height, width=.4, phase=0.):
    """Guide strip from a to b: a 6 mm slab with four raised bars. height(x, z): sidewalk top. 30 triangles per piece."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); t = (b - a) / L; n = np.array([-t[1], t[0]])
    def P(s, d, h): q = a + t * s + n * d; return np.array([q[0], height(*q) + h, q[1]])
    def quad(pts, uv):
        nrm = np.cross(pts[1] - pts[0], pts[2] - pts[0]); nrm /= np.linalg.norm(nrm)
        for k in ((0, 1, 2), (0, 2, 3)): paint.parts[MATERIAL].append(np.column_stack((pts[list(k)], np.tile(nrm, (3, 1)), uv[list(k)])))
    def ridge(d0, d1, lo, hi, bev):
        for (da, ha), (db, hb) in (((d0, lo), (d0 + bev, hi)), ((d0 + bev, hi), (d1 - bev, hi)), ((d1 - bev, hi), (d1, lo))):
            pts = np.array([P(0, da, ha), P(0, db, hb), P(L, db, hb), P(L, da, ha)]); u = np.array([phase, phase, phase + L, phase + L]); v = np.clip(np.array([da, db, db, da]) + width / 2, 0, width)
            quad(pts, atlas_uv('guide', u, v))
    ridge(-width / 2, width / 2, -.004, .006, .003)
    for k in range(4): c = -width / 2 + .05 + .1 * k; ridge(c - .018, c + .018, .006, .011, .005)

# ---------------------------------------------------------------- packed tiles
class Tile:
    def __init__(self, assets, tile):
        self.out = Path(assets) / 'corridor'; self.id = tile; tx, tz = map(int, tile.split('_')); self.org = np.array([tx, tz], float) * SIZE; self.box = sh.box(*self.org, *self.org + SIZE)
        self.packets = {}
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                f = self.out / f'{tx+a}_{tz+b}.json'
                if f.exists(): self.packets[f'{tx+a}_{tz+b}'] = json.loads(f.read_bytes())
        self.packet = self.packets[tile]; self.path = self.out / f'{tile}.glb.gz'; self.doc, self.raw = read_glb(self.path)
        node = next(n for n in self.doc['nodes'] if n.get('name') == tile); self.scale, self.origin = np.asarray(node['scale'], float), np.asarray(node['translation'], float); self.prims = self.doc['meshes'][node['mesh']]['primitives']
    def ground(self, x, z):
        y = ground_at(self.packets, SIZE, STEP, x, z)
        if y is None: q = np.clip((x, z), self.org + .01, self.org + SIZE - .01); y = ground_at(self.packets, SIZE, STEP, *q)
        return y
    def name(self, part): return self.doc['materials'][part['material']]['name']
    def faces(self, part):
        v, ix = mesh_arrays(self.doc, self.raw, part, self.scale, self.origin); f = v[ix].astype(float); f[:, :, 0] += self.org[0]; f[:, :, 2] += self.org[1]; return f

def facets(T):
    """Terrain facets: a 16 m square is one facet when it is flat to 1 cm, otherwise two triangles."""
    out = []
    for i in range(SIZE // STEP):
        for j in range(SIZE // STEP):
            x, z = T.org + np.array([i, j]) * STEP; h = [T.packet['ground'][i + a][j + c] for a, c in ((0, 0), (1, 1), (1, 0), (0, 1))]; q = [(x, z), (x + STEP, z + STEP), (x + STEP, z), (x, z + STEP)]
            if abs(h[0] + h[1] - h[2] - h[3]) < .01: out.append(sh.box(x, z, x + STEP, z + STEP))
            else: out += [sh.Polygon([q[0], q[1], q[2]]), sh.Polygon([q[0], q[1], q[3]])]
    return out

def drape(T, ftree, area, height, paint):
    """Lay an outline on the terrain at a height above it; paint(polygon k x 6) receives each triangle."""
    for p in sh.get_parts(area):
        if p.geom_type != 'Polygon' or p.area < .01: continue
        for i in ftree.query(p, predicate='intersects'):
            for g in sh.get_parts(p.intersection(ftree.geometries[i])):
                if g.geom_type != 'Polygon' or g.area < 2e-4: continue
                for tri in triangles(g):
                    t = np.asarray(tri, float); (ax, az), (bx, bz) = t[1] - t[0], t[2] - t[0]
                    if abs(ax * bz - az * bx) < 1e-4: continue
                    if ax * bz - az * bx > 0: t = t[::-1]
                    q = np.array([(x, T.ground(x, z) + height, z) for x, z in t]); n = np.cross(q[1] - q[0], q[2] - q[0]); n = n / np.linalg.norm(n); paint(np.column_stack((q, np.tile(n if n[1] > .5 else (0, 1, 0), (3, 1)))))

def upright(T, area, low, high, paint, step=4.):
    """Outward faces around an outline between two heights above the terrain; none on the tile border, where the neighbour goes on."""
    lo, hi = T.org + .03, T.org + SIZE - .03; n_ = 0
    for p in sh.get_parts(area):
        if p.geom_type != 'Polygon': continue
        p = sh.orient_polygons(p)
        for ring in (p.exterior, *p.interiors):
            q = np.array(ring.coords); u = 0.
            for a, b in zip(q, q[1:]):
                L = float(np.linalg.norm(b - a)); border = ((a < lo) & (b < lo)).any() or ((a > hi) & (b > hi)).any()
                if L < .01: continue
                if not border:
                    t = (b - a) / L; nrm = np.array([t[1], 0, -t[0]]); k = max(1, math.ceil(L / step))   # right of a counter-clockwise ring in (x, z)
                    for i in range(k):
                        c, d = a + (b - a) * i / k, a + (b - a) * (i + 1) / k; hc, hd = T.ground(*c), T.ground(*d); v = np.array([(c[0], hc + low, c[1]), (d[0], hd + low, d[1]), (d[0], hd + high, d[1]), (c[0], hc + high, c[1])])
                        u0, u1, h = u + L * i / k, u + L * (i + 1) / k, high - low; w = np.array([(u0, 0), (u1, 0), (u1, h), (u0, h)])
                        if np.cross(v[1] - v[0], v[2] - v[0]) @ nrm < 0: v, w = v[::-1], w[::-1]
                        paint(np.column_stack((v, np.tile(nrm, (4, 1)))), w); n_ += 2
                u += L
    return n_

def solidpart(g): return sh.union_all([p for p in sh.get_parts(g) if p.geom_type == 'Polygon'], grid_size=.01)

def flat(g, tol=.01): return sh.set_precision(sh.make_valid(g), tol)

def union(faces):
    f = faces[:, :, [0, 2]]; a, b = f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]; f = f[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 2e-4]
    return sh.union_all(sh.make_valid(sh.set_precision(sh.polygons(f), .01)), grid_size=.01) if len(f) else sh.Polygon()

def garages(T):
    """Garage doors of the finished facades: (middle, outward direction, width), read from their cell of the facade atlas."""
    out = []
    for node in T.doc['nodes']:
        if not str(node.get('name', '')).startswith('buildings') or not node['name'].endswith('near') or 'mesh' not in node: continue
        for q in T.doc['meshes'][node['mesh']]['primitives']:
            if T.name(q) != 'building.facade': continue
            v, ix = mesh_arrays(T.doc, T.raw, q, np.asarray(node['scale'], float), np.asarray(node['translation'], float)); f = v[ix].astype(float); u, w = f[:, :, 6].mean(1) % 12.8, f[:, :, 7]
            f = f[(u > 6.4) & (u < 9.6) & (w.min(1) > 41.59) & (w.max(1) < 44.81)]
            if not len(f): continue
            p = f[:, :, [0, 2]] + T.org; n = f[:, :, [3, 5]].mean(1); ends = p[np.arange(len(p))[:, None], np.argsort((p * np.column_stack((-n[:, 1], n[:, 0]))[:, None]).sum(2), 1)[:, [0, 2]]]
            for g in sh.get_parts(sh.union_all(sh.buffer(sh.linestrings(ends), .03, cap_style='flat'))):
                c = np.array(g.centroid.coords[0]); k = int(np.argmin(np.linalg.norm(p.mean(1) - c, axis=1))); a, b, d, e = g.bounds; out.append((c, n[k] / max(np.linalg.norm(n[k]), 1e-6), math.hypot(d - a, e - b)))
    return out

def driveways(T, sink, ways, S, walk_polys, taken, stats):
    """Short sloping entries through the kerb in front of garage doors, on street types where photos show them."""
    if not any(t.get('driveways') for t in S.types) or not len(walk_polys): return []
    tree, done = sh.STRtree(walk_polys), []; strip = cells(ways, T.box, lambda w: w.road, lambda w: w.d1 + 9, True); index = sh.STRtree([c.flat for c in strip]); posts = [T.org + np.array(p['localPosition'])[[0, 2]] for p in T.packet['placements']]
    for c, n, width in sorted(garages(T), key=lambda g: tuple(g[0].round(2))):
        for k in sorted(index.query(sh.Point(c), predicate='intersects')):
            cell = strip[k]; w = cell.way
            if n @ cell.n > -.8: continue
            if rnd('driveway', *c.round(1)) > .5: break   # by eye, about half of the garage doors in the photos have a ramp
            s = float((c - cell.a) @ cell.t + cell.s0)
            if not S.get(w, cell.side, s).get('driveways') or not 3 < s < w.length - 3: break
            hw, flare, run = min(max(width, 1.8), 2.8) / 2, .35, .8; front = cell.a + cell.t * (s - cell.s0) + cell.n * w.road; W = hw + flare; q = lambda d0, d1: sh.Polygon([front + cell.t * u + cell.n * d for u, d in ((-W, d0), (W, d0), (W, d1), (-W, d1))]); foot = q(-.03, run)
            if not T.box.buffer(-.3).contains(foot) or any(foot.distance(f[0]) < .3 for f in taken + done) or any(foot.distance(sh.Point(v)) < .35 for v in posts): break
            walk = q(w.d0 - w.road + .03, run); hit = tree.query(walk, predicate='intersects')
            if not len(hit) or sh.union_all([walk_polys[i].buffer(0).intersection(walk) for i in hit]).area < .97 * walk.area: break
            kerb_ramp(sink, front, cell.t, cell.n, T.ground, width=2 * hw, flare=flare, run=run, landing=0, tactile=False); done.append((foot, front, cell.t, cell.n)); break
    stats['driveways'] = len(done); return done

def narrow_kerbs(T, sink, ways, S, buf, stats):
    """The kerb cap is drawn 0.3-0.4 m wide. Real stones show about 0.2 m: the inner part takes the sidewalk's surface, same plane."""
    strip = [c for c in cells([w for w in ways if w.road], T.box, lambda w: w.road + KERB, lambda w: w.d0 + .14, True, S) if c.len and 0 <= c.s0]; tree = sh.STRtree([c.flat for c in strip])
    for part in [p for p in T.prims if T.name(p) == 'road.curb']:
        f = T.faces(part); c = f[:, :, :3].mean(1); keep = np.ones(len(f), bool); add = []; tops = np.flatnonzero((f[:, :, 4].min(1) > .9) & (np.cross(f[:, 1, :3] - f[:, 0, :3], f[:, 2, :3] - f[:, 0, :3])[:, 1] > 0) & np.array([.1 < y - T.ground(x, z) < .26 for x, y, z in c], bool))
        for i in tops:
            rest, used = [f[i]], False
            for k in sorted(tree.query(sh.Polygon(f[i][:, [0, 2]]).buffer(.005))):
                nxt = []
                for p in rest:
                    hit, out = inside(p, strip[k].planes)
                    if hit is None or size(hit) < 1e-4: nxt.append(p); continue
                    restyle(sink, hit[:, :6], strip[k], S); used = True; nxt += out
                rest = nxt
            if used: keep[i] = False; add += [[p[0], p[k], p[k + 1]] for p in rest for k in range(1, len(p) - 1) if size(p[[0, k, k + 1]]) > 1e-6]
        if keep.all(): continue
        g = np.concatenate([f[keep], np.array(add).reshape(-1, 3, 8)]); stats['kerbTriangles'] += len(g) - len(f); g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor)

def painted_kerbs(T, sink, ways, S, buf, stats):
    """Red and white kerb blocks in front of some houses, top and front face; `paintedKerbs` of the street type is the share of [plain, tiled] house fronts that have them."""
    if not any(t.get('paintedKerbs') for t in S.types): return
    strip = [c for c in cells([w for w in ways if w.road and any(S.usual(w).get('paintedKerbs', (0,)))], T.box, lambda w: w.road - .06, lambda w: w.road + KERB + .01, True, S) if c.len]
    if not strip: return
    tree = sh.STRtree([c.flat for c in strip])
    for part in [p for p in T.prims if T.name(p) == 'road.curb']:
        f = T.faces(part); c = f[:, :, :3].mean(1); keep = np.ones(len(f), bool); add = []; g = np.cross(f[:, 1, :3] - f[:, 0, :3], f[:, 2, :3] - f[:, 0, :3]); good = (np.einsum('ij,ij->i', g, f[:, :, 3:6].mean(1)) > 0) & np.array([-.05 < y - T.ground(x, z) < .26 for x, y, z in c], bool)
        for i in np.flatnonzero(good):
            rest, used = [f[i]], False
            for k in sorted(tree.query(sh.LineString(f[i][:, [0, 2]]).buffer(.005))):
                cell, nxt = strip[k], []; w = cell.way
                for p in rest:
                    hit, out = inside(p, cell.planes)
                    if hit is None or size(hit) < 1e-5: nxt.append(p); continue
                    v = cell.s(hit); edges = np.array(lot_cuts(w, v.min(), v.max())); bits = []
                    for bit, _ in slices(hit, cell.s, edges):
                        m = float(cell.s(bit).mean()); rec = S.get(w, cell.side, m); q = round(m / 6); q += (m >= q * 6. + (rnd(w.id, q) - .5) * 2.4) - 1
                        if rec['type'] != 'lot_patchwork' or rnd(w.id, cell.side, 'kerb', q) > rec.get('paintedKerbs', (0, 0))[lot_row(w, cell.side, m) in ('checker', 'redtile')]: bits.append(bit); continue
                        flat_ = bit[:, 4].mean() > .6; h = cell.d(bit) - w.road if flat_ else np.array([y - T.ground(x, z) for x, y, z in bit[:, :3]]); sink.poly(MATERIAL, bit[:, :6], atlas_uv('stripe', cell.s(bit) / 2, np.clip(.06 + h, .02, .58))); used = True
                    nxt += out + bits
                rest = nxt
            if used: keep[i] = False; add += [[p[0], p[k], p[k + 1]] for p in rest for k in range(1, len(p) - 1) if size(p[[0, k, k + 1]]) > 1e-6]
        if keep.all(): continue
        g = np.concatenate([f[keep], np.array(add).reshape(-1, 3, 8)]); stats['kerbTriangles'] += len(g) - len(f); g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor)

def place_ramps(T, sink, ways, sections, walk_polys, others):
    """Ramps at mapped crossings inside documented sections, where the kerb and sidewalk are really there."""
    tree = sh.STRtree(walk_polys) if len(walk_polys) else None; posts = [T.org + np.array(p['localPosition'])[[0, 2]] for p in T.packet['placements']]; done = []
    for w in ways:
        if w.walk or not w.road: continue
        for s0 in w.crossings:
            for side in w.sides:
                rec = sections.get(w, side, s0)
                if not rec['ramps']: continue
                for shift in (0, 1.5, -1.5, 3, -3, 4.5, -4.5, 6, -6):
                    s = s0 + shift
                    if not 1.4 < s < w.length - 1.4: continue
                    c, t, n = w.at(s); n = n * side; front = c + n * w.road; u = (-1.32, 1.32); foot = sh.Polygon([front + t * a + n * b for a, b in ((u[0], -.03), (u[1], -.03), (u[1], 1.82), (u[0], 1.82))])
                    if not T.box.buffer(-.3).contains(foot): continue
                    if any(foot.distance(f) < 1 for f, *_ in done) or any(foot.distance(sh.Point(q)) < .35 for q in posts): continue
                    walk = foot.intersection(sh.Polygon([front + t * a + n * b for a, b in ((u[0], w.d0 - w.road + .03), (u[1], w.d0 - w.road + .03), (u[1], 1.82), (u[0], 1.82))]))
                    hit = tree.query(walk, predicate='intersects') if tree is not None else []
                    if not len(hit) or sh.union_all([walk_polys[i].buffer(0).intersection(walk) for i in hit]).area < .97 * walk.area: continue
                    if others is not None and sum(p.intersection(foot.buffer(-.06)).area for p in others.geometries[others.query(foot, predicate='intersects')]) > .02: continue   # a lawn, plaza or side road lies here
                    done.append((foot, front, t, n)); break
    for _, front, t, n in done: kerb_ramp(sink, front, t, n, T.ground)
    return done

def cut_out(poly, holes, tree):
    """Remove convex ramp footprints from a polygon."""
    parts = [poly]
    for i in tree.query(sh.box(poly[:, 0].min(), poly[:, 2].min(), poly[:, 0].max(), poly[:, 2].max()).buffer(.01)):
        planes = holes[i]; parts = [q for p in parts for q in inside(p, planes)[1]]
    return parts

def hole_planes(foot):
    q = np.array(sh.orient_polygons(foot).exterior.coords)[:-1]; out = []
    for a, b in zip(q, np.roll(q, -1, 0)): n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a); out.append((n[0], n[1], -n @ a))
    return out

def build(assets, tile, data):
    t0 = time.time(); T = Tile(assets, tile)
    if MARK in T.doc.get('extras', {}): return tile, 'already done'
    S = Sections(data); ways = streets(tile, S.ids); sink = Sink(); stats = collections.Counter(); data_buf = bytearray(T.raw)
    walk, solid, base, other = [], [], [], []; malls = [sh.LineString(w.p).buffer(w.d1, cap_style='flat') for w in ways if w.kind == 'pedestrian']; lane = sh.union_all(malls).intersection(T.box) if malls else None
    if lane is not None and lane.is_empty: lane = None
    for part in list(T.prims):
        name = T.name(part)
        if name == 'ground.sidewalk': walk.append(T.faces(part)); T.prims.remove(part)
        elif name in ('ground.brickPavers', 'road.tactile') and lane is not None and (on := (f := T.faces(part))[:, :, 4].mean(1) > -2).any() and (on := sh.contains_xy(lane, *f[:, :, [0, 2]].mean(1).T)).any():
            g = f[on]; top = np.array([[T.ground(x, z) + WALK_H for x, z in t] for t in g[:, :, [0, 2]]])   # a pedestrian street is one level from front to front
            if name == 'ground.brickPavers': g = g[g[:, :, 4].mean(1) > .75]; top = np.array([[T.ground(x, z) + WALK_H for x, z in t] for t in g[:, :, [0, 2]]]).reshape(-1, 3); g[:, :, 1] = top; walk.append(g); f = f[~on]
            else: g[:, :, 1] = np.minimum(g[:, :, 1], top + .012); f = np.concatenate([f[~on], g])
            if not len(f): T.prims.remove(part); continue
            h = f.copy(); h[:, :, 0] -= T.org[0]; h[:, :, 2] -= T.org[1]; append_geometry(T.doc, data_buf, part, h.reshape(-1, 8), T.origin, T.scale, add_accessor); solid.append(f[f[:, :, 4].mean(1) > .6])
        elif name.startswith(('ground.', 'road.', 'canal.', 'station.', 'tunnel.')) or name == 'water':
            if 'paint' in name or 'marking' in name: continue
            f = T.faces(part); c = f[:, :, :3].mean(1); up = f[:, :, 4].mean(1) > .6; f, c = f[up], c[up]
            g = np.array([T.ground(x, z) for x, _, z in c]); h = c[:, 1] - g
            if name == 'ground.pavement': base.append(f[np.abs(h + .09) < .06])
            else:
                solid.append(f[(h > -8) & (h < 1.2)])
                if name != 'road.curb': other.append(f[(h > -.5) & (h < 1.2)])
    walk = np.concatenate(walk) if walk else np.zeros((0, 3, 8)); up = walk[:, :, 4].mean(1) > .75; c = walk[:, :, :3].mean(1)
    level = np.array([up[i] and abs(c[i, 1] - T.ground(c[i, 0], c[i, 2])) < .4 for i in range(len(walk))], bool); street = walk[level]; stats['oldSidewalk'] = len(walk)
    # ramps first: they decide what is cut from the kerb and the sidewalk
    others = np.concatenate(other)[:, :, [0, 2]] if other else np.zeros((0, 3, 2)); others = sh.STRtree([p for p in sh.polygons(others) if p.is_valid and p.area > 1e-4]) if len(others) else None
    walk_polys = sh.polygons(street[:, :, [0, 2]]) if len(street) else np.array([])
    near = cells(ways, T.box, lambda w: w.d0 - .12, lambda w: w.d1 + .12, known=S)
    ramps = place_ramps(T, sink, ways, S, walk_polys, others); stats['ramps'] = len(ramps); ramps += driveways(T, sink, ways, S, walk_polys, ramps, stats); holes = [hole_planes(r[0]) for r in ramps]; hole_tree = sh.STRtree([r[0] for r in ramps]) if ramps else None
    if ramps:
        for part in list(T.prims):
            if T.name(part) != 'road.curb': continue
            f = T.faces(part); lo, hi = f[:, :, [0, 2]].min(1), f[:, :, [0, 2]].max(1); near_ramp = np.unique(hole_tree.query(sh.box(*(lo - .01).T, *(hi + .01).T))[0]); keep = np.ones(len(f), bool); add = []
            for i in near_ramp:
                if abs(f[i, :, 1].mean() - T.ground(*f[i, :, [0, 2]].mean(1))) > .5: continue
                bits = cut_out(f[i], holes, hole_tree); keep[i] = False; add += [[p[0], p[k], p[k + 1]] for p in bits for k in range(1, len(p) - 1) if size(p[[0, k, k + 1]]) > 1e-6]
            if keep.all(): continue
            g = np.concatenate([f[keep], np.array(add).reshape(-1, 3, 8)]); g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]
            append_geometry(T.doc, data_buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor); stats['kerbTriangles'] += len(g) - len(f)
    # existing sidewalk: same planes, new surface
    tree = sh.STRtree([c.flat for c in near])
    for tri in walk[~level]: world_fill(sink, tri[:, :6])
    for tri in street:
        for poly in (cut_out(tri[:, :6], holes, hole_tree) if ramps else [tri[:, :6]]):
            rest = [poly]
            for k in sorted(tree.query(sh.Polygon(poly[:, [0, 2]]).buffer(.01))):
                nxt = []
                for p in rest:
                    hit, out = inside(p, near[k].planes)
                    if hit is not None and size(hit) > 1e-5: restyle(sink, hit, near[k], S); nxt += out
                    else: nxt.append(p)
                rest = nxt
                if not rest: break
            for p in rest:
                if size(p) > 1e-5: world_fill(sink, p)
    T.raw = bytes(data_buf); narrow_kerbs(T, sink, ways, S, data_buf, stats); T.raw = bytes(data_buf); painted_kerbs(T, sink, ways, S, data_buf, stats); stats['sidewalkTriangles'] = len(sink.parts[MATERIAL]); frontages(T, sink, ways, S, street, solid, base, stats); roads(T, sink, ways, S, data_buf, stats); T.raw = bytes(data_buf); old_pavers(T, sink, data_buf, stats); paths(T, sink, ways, S, stats); bare_earth(T, sink, stats); planters(T, sink, stats); flush(T, sink, ways, S, data_buf, stats); guides(T, sink, ways, S, street, ramps, stats)
    if stats['guideM']: stats['guideM'] = round(stats['guideM'], 1)
    # write back
    mats = {m['name']: i for i, m in enumerate(T.doc['materials'])}; peak = collections.Counter(); added = 0
    for name, tris in sink.parts.items():
        if name not in mats: mats[name] = len(T.doc['materials']); T.doc['materials'].append(dict(name=name, pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.92)))
        g = np.array(tris).reshape(-1, 3, 8); g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]
        if not np.isfinite(g).all() or g[:, :, [0, 2]].min() < -.6 or g[:, :, [0, 2]].max() > SIZE + .6: raise ValueError(f'{tile} {name} outside the tile')
        old = next((p for p in T.prims if name in (GRASS, PATH, DIRT) and T.name(p) == name), None)
        if old is not None:   # no extra draw call for the verges
            f = T.faces(old); f[:, :, 0] -= T.org[0]; f[:, :, 2] -= T.org[1]; g2 = np.concatenate([f, g]); append_geometry(T.doc, data_buf, old, g2.reshape(-1, 8), T.origin, T.scale, add_accessor)
        else: part = dict(mode=4, material=mats[name]); append_geometry(T.doc, data_buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor); T.prims.append(part)
        stats[name] = len(g); added += len(g); peak.update(map(tuple, np.clip(g[:, :, [0, 2]].mean(1) // 80, 0, 7).astype(int)))
    T.doc.setdefault('extras', {})[MARK] = dict(stats); write_glb(T.path, T.doc, compact_views(T.doc, data_buf))
    return tile, dict(stats), dict(tris=added - stats['oldSidewalk'] + stats['kerbTriangles'] + stats['roadTriangles'] + stats['oldPavers'] + stats['flushTriangles'], peakCell=max(peak.values(), default=0), mb=round(T.path.stat().st_size / 1e6, 2), secs=round(time.time() - t0, 1))

def frontages(T, sink, ways, S, street, solid, base, stats):
    """Cover the bare terrain between the sidewalk and the building fronts at sidewalk height."""
    taken = union(np.concatenate([street, *solid])) if len(street) else sh.Polygon()
    lots = [sh.make_valid(sh.Polygon(r)) for c in T.packet['physics'] + [{'kind': 'building', 'footprintParts': T.packet.get('buildingOutlines', [])}] if c['kind'] in ('building', 'platform', 'pier') for r in c.get('footprintParts', [])]
    houses = sh.transform(sh.union_all(lots, grid_size=.01), lambda p: p + T.org) if lots else sh.Polygon()
    free = flat(union(np.concatenate(base)).intersection(T.box)) if base else sh.Polygon()
    free = flat(free.difference(taken).difference(houses.buffer(-.25, join_style='mitre')))
    quads = cells(ways, T.box, lambda w: w.d1 - .01, lambda w: w.d1 + FRONT, True, S); parts = [p for p in sh.get_parts(free) if p.geom_type == 'Polygon' and p.area > .05]
    if not parts: return
    ptree, done, laid, later = sh.STRtree(parts), [], [], []; front_of = houses.buffer(-.25, join_style='mitre'); sh.prepare(front_of); outer = sh.union_all([taken, houses]); sh.prepare(outer)
    index = sh.STRtree([q.flat for q in quads])
    for k, cell in enumerate(quads):
        area = cell.flat.intersection(T.box)
        if area.area < .05: continue
        hit = ptree.query(area, predicate='intersects')
        if not len(hit): continue
        g = solidpart(sh.union_all([solidpart(parts[i].intersection(area)) for i in hit], grid_size=.01))
        for j in index.query(area):
            if j < k: g = solidpart(sh.difference(g, quads[j].flat, grid_size=.01))
        w = cell.way; edge = sh.LineString([cell.a + cell.n * (w.d1 + .1) - cell.t * 8, cell.a + cell.n * (w.d1 + .1) + cell.t * (np.ptp(cell.s(np.insert(np.array(cell.flat.exterior.coords), 1, 0, 1))) + 16)]).buffer(.12)
        for p in sh.get_parts(g):
            if p.geom_type != 'Polygon' or p.area < .03: continue
            if not (p.intersects(edge) or p.touches(taken)): later.append((p, cell)); continue   # not open to its own street
            mid = float(cell.s(np.array([[p.representative_point().x, 0, p.representative_point().y]]))[0])
            if S.get(w, cell.side, mid)['frontage'] == 'none': continue
            done.append((p.simplify(.03), cell)); laid.append(p)
    while later and laid:   # wedges cut off by a neighbouring street's cell: keep those joined to ground that is already paved
        ltree = sh.STRtree(laid); add = [q for q in later if any(q[0].buffer(.02).intersection(laid[i]).area > .01 for i in ltree.query(q[0].buffer(.02), predicate='intersects'))]
        if not add: break
        later = [q for q in later if not any(q is a for a in add)]
        for p, cell in add:
            mid = float(cell.s(np.array([[p.representative_point().x, 0, p.representative_point().y]]))[0])
            if S.get(cell.way, cell.side, mid)['frontage'] != 'none': done.append((p.simplify(.03), cell)); laid.append(p)
    whole = sh.union_all(laid, grid_size=.01); sh.prepare(whole); stats['frontageM2'] = round(whole.area)
    fac = facets(T); ftree = sh.STRtree(fac)
    for p, cell in done:
        flatten = lambda g: (np.column_stack(((g - cell.a) @ cell.t + cell.s0, (g - cell.a) @ cell.n)))
        c = flatten(np.array(p.exterior.coords)); lo, hi = c.min(0), c.max(0); boxes = []
        for u0, u1, cuts in pattern_cuts(cell, S, lo[0], hi[0], hi[1]):
            e = [-1e3, *cuts, 1e3]
            for v0, v1 in zip(e, e[1:]):
                v0, v1 = max(v0, lo[1] - .1), min(v1, hi[1] + .1)
                if v1 > v0: boxes.append(sh.Polygon([cell.a + cell.t * (u - cell.s0) + cell.n * v for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]))
        for i in ftree.query(p, predicate='intersects'):
            piece = p.intersection(fac[i])
            for g in sh.intersection(np.array(boxes), piece):
                for part in sh.get_parts(g):
                    if part.geom_type != 'Polygon' or part.area < 2e-4: continue
                    for tri in triangles(part):
                        t = np.asarray(tri, float); (ax, az), (bx, bz) = t[1] - t[0], t[2] - t[0]
                        if abs(ax * bz - az * bx) < 1e-4: continue
                        if ax * bz - az * bx > 0: t = t[::-1]
                        q = np.array([(x, T.ground(x, z) + WALK_H, z) for x, z in t]); n = np.cross(q[1] - q[0], q[2] - q[0]); n = n / np.linalg.norm(n)
                        restyle(sink, np.column_stack((q, np.tile(n if n[1] > .5 else (0, 1, 0), (3, 1)))), cell, S, True)
    stats['frontageTriangles'] = len(sink.parts[MATERIAL]) - stats['sidewalkTriangles']
    # where the new surface ends in the open, close the step down to the terrain
    lo, hi = T.org + .05, T.org + SIZE - .05
    for p in sh.get_parts(whole):
        for ring in (p.exterior, *p.interiors):
            q = np.array(ring.coords); keep = [q[0]]
            for a, b in zip(q, q[1:]):
                L = np.linalg.norm(b - a)
                if L < .02: continue
                t = (b - a) / L; n = np.array([-t[1], t[0]]); m = (a + b) / 2; out = m + n * .06
                if whole.intersects(sh.Point(out)): n = -n; out = m + n * .06; a, b = b, a
                if (out < lo).any() or (out > hi).any() or whole.intersects(sh.Point(out)) or outer.intersects(sh.Point(out)): continue
                for i in range(k := max(1, math.ceil(L / 8))):
                    c, d = a + (b - a) * i / k, a + (b - a) * (i + 1) / k; hc, hd = T.ground(*c) + WALK_H, T.ground(*d) + WALK_H; nrm = np.array([n[0], 0, n[1]])
                    v = np.array([(c[0], hc, c[1]), (d[0], hd, d[1]), (d[0], hd - .3, d[1]), (c[0], hc - .3, c[1])])
                    if np.cross(v[1] - v[0], v[2] - v[0]) @ nrm < 0: v = v[::-1]
                    sink.poly(MATERIAL, np.column_stack((v, np.tile(nrm, (4, 1)))), atlas_uv('concrete', np.array([0, L / k, L / k, 0]), np.array([.1, .1, .4, .4]))); stats['edgeFaces'] += 2

def loose_kerbs(T, sink, strips_, buf, stats):
    """Drop upright kerb sheets inside a photo-checked carriageway that carry no raised surface: leftovers of the road cutting."""
    top = [np.array(v) for v in (sink.parts.get(MATERIAL),) if v]; kerbs = [(p, T.faces(p)) for p in T.prims if T.name(p) == 'road.curb']
    top += [f for _, f in kerbs] + [T.faces(p) for p in T.prims if T.name(p) in ('ground.brickPavers', GRASS, 'road.separator')] + [np.array(v) for v in (sink.parts.get(GRASS),) if v]
    top = np.concatenate(top); c = top[:, :, :3].mean(1); zone = sh.STRtree([c.flat for c in strips_]); near = np.zeros(len(top), bool); near[zone.query(sh.points(c[:, [0, 2]]), predicate='dwithin', distance=1.)[0]] = True
    top, c = top[near & (top[:, :, 4].mean(1) > .6)], c[near & (top[:, :, 4].mean(1) > .6)]; top = top[np.array([.05 < y - T.ground(x, z) < 1.2 for x, y, z in c], bool)] if len(c) else top; tops = sh.STRtree(flat(sh.polygons(top[:, :, [0, 2]])))
    def carried(q):   # a raised surface along at least a sixth of the sheet; a touch at one end does not count
        a, b = max(((q[i], q[j]) for i, j in ((0, 1), (1, 2), (0, 2))), key=lambda e: np.hypot(*(e[1] - e[0]))); line = sh.LineString([a, b]); hit = tops.query(line, predicate='dwithin', distance=.08)
        return len(hit) and sh.union_all(sh.buffer(tops.geometries[hit], .08)).intersection(line).length > line.length / 6
    for part, f in kerbs:
        m = f[:, :, :3].mean(1); keep = np.ones(len(f), bool); stand = np.flatnonzero(np.abs(f[:, :, 4].mean(1)) < .3)
        for i, k in zip(*zone.query(sh.points(m[stand][:, [0, 2]]), predicate='within')):
            i = stand[i]; cell = strips_[k]
            if keep[i] and abs(cell.d(f[i]).mean()) < cell.way.road - .5 and f[i, :, 1].max() - T.ground(m[i, 0], m[i, 2]) < .35 and not carried(f[i][:, [0, 2]]): keep[i] = False
        if keep.all(): continue
        g = f[keep]; stats['kerbTriangles'] += len(g) - len(f); stats['looseKerbs'] += int((~keep).sum())
        if not len(g): T.prims.remove(part); continue
        g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor)

def roads(T, sink, ways, S, buf, stats):
    """Repave carriageways of photo-checked road sections. Same planes as before; only the finish and its UVs change."""
    for w in ways:   # the usual carriageway of a street type, where no section says otherwise
        if w.road and w.id not in S.roads and (kind := S.usual(w).get('road')): S.roads[w.id] = [(0, math.inf, dict(type=kind))]
    listed = [w for w in ways if w.id in S.roads and w.road]
    if not listed: return
    strips_ = [c for c in cells(listed, T.box, lambda w: 0, lambda w: w.road + .7) if c.s0 <= c.way.length]; tree = sh.STRtree([c.flat for c in strips_])
    T.raw = bytes(buf); loose_kerbs(T, sink, [c for c in strips_ if any(r.get('id') for _, _, r in S.roads[c.way.id])], buf, stats); T.raw = bytes(buf)
    for part in [p for p in T.prims if T.name(p) == 'road.tactile']:   # mapped tactile lines ran across the carriageway as a 16 cm ledge
        f = T.faces(part); clear = sh.STRtree([c.flat for c in strips_ if any(r.get('id') for _, _, r in S.roads[c.way.id])]); q = f[:, :, [0, 2]].mean(1); hit = np.zeros(len(f), bool); hit[clear.query(sh.points(q), predicate='intersects')[0]] = True; hit &= np.array([abs(y - T.ground(x, z)) < .4 for x, y, z in f[:, :, :3].mean(1)])
        if not hit.any(): continue
        keep = f[~hit]; parts_ = []
        for tri in f[hit]:
            rest = [tri]
            for k in clear.query(sh.LineString(tri[:, [0, 2]])): rest = [o for p in rest for o in inside(p, hole_planes(clear.geometries[k]))[1]]
            parts_ += [[p[0], p[k], p[k + 1]] for p in rest for k in range(1, len(p) - 1) if size(p[[0, k, k + 1]]) > 1e-6]
        keep = np.concatenate([keep, np.array(parts_).reshape(-1, 3, 8)]); stats['roadTriangles'] += len(keep) - len(f)
        if not len(keep): T.prims.remove(part); continue
        keep[:, :, 0] -= T.org[0]; keep[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, keep.reshape(-1, 8), T.origin, T.scale, add_accessor)
    for part in [p for p in T.prims if T.name(p) in ('road.asphalt', 'road.trunk')]:
        f = T.faces(part); lo, hi = f[:, :, [0, 2]].min(1), f[:, :, [0, 2]].max(1); near = np.unique(tree.query(sh.box(*lo.T, *hi.T))[0]); keep = np.ones(len(f), bool); add = []
        for i in near:
            c = f[i].mean(0)
            if f[i, :, 4].mean() < .6 or abs(c[1] - T.ground(c[0], c[2])) > .5: continue
            rest, used = [f[i]], False
            for k in sorted(tree.query(sh.Polygon(f[i][:, [0, 2]]).buffer(.01))):
                cell, nxt = strips_[k], []
                for p in rest:
                    hit, out = inside(p, cell.planes)
                    if hit is None or size(hit) < 1e-5: nxt.append(p); continue
                    nxt += out; ends = sorted({v for a, b, _ in S.roads[cell.way.id] for v in (a, b) if 0 < v < cell.way.length})
                    for bit, _ in slices(hit, cell.s, np.array(ends)) if ends else [(hit, 0)]:
                        m = float(np.clip(cell.s(bit).mean(), 0, cell.way.length))
                        rec = next((r for a, b, r in S.roads[cell.way.id] if a <= m <= b), None)
                        if rec is None: nxt.append(bit); continue
                        used = True; d = cell.d(bit) * cell.side; n = round(cell.way.road / 1.75); sink.poly(ROAD_TYPES[rec['type']], bit[:, :6], np.column_stack((d + (1.75 if n > 2 and n % 2 else 0), cell.s(bit))))
                rest = nxt
            if used: keep[i] = False; add += [[p[0], p[k], p[k + 1]] for p in rest for k in range(1, len(p) - 1) if size(p[[0, k, k + 1]]) > 1e-6]
        if keep.all(): continue
        g = np.concatenate([f[keep], np.array(add).reshape(-1, 3, 8)]); stats['roadTriangles'] += len(g) - len(f)
        if not len(g): T.prims.remove(part); continue
        g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor)

def old_pavers(T, sink, buf, stats):
    """Mapped brick footways overlap the sidewalk within a few centimetres and showed through it as saw teeth.
    Where the sidewalk is photo-checked, the brick below or beside it at the same level goes."""
    if not sink.checked: return
    area = sh.union_all(flat(sh.polygons([sh.linearrings(q) for q in sink.checked if len(q) > 2])), grid_size=.01)
    w = np.array(sink.parts[MATERIAL])[:, :, :8]; w = w[w[:, :, 4].min(1) > .6]; w = sh.polygons(w[:, :, [0, 2]]); near = area.buffer(4); sh.prepare(near)   # corner pieces next to a checked strip lie under the same bricks
    area = flat(sh.union_all([area, *w[sh.area(w) > 1e-5][sh.intersects(near, w[sh.area(w) > 1e-5])]], grid_size=.01)); sh.prepare(area)
    for part in [p for p in T.prims if T.name(p) == 'ground.brickPavers']:
        f = T.faces(part); keep = np.ones(len(f), bool); add = []
        for i, t in enumerate(f):
            c = t.mean(0); tri = sh.Polygon(t[:, [0, 2]])
            if abs(c[1] - T.ground(c[0], c[2]) - WALK_H) > .12 or tri.area < 1e-4 or not area.intersects(tri): continue
            rest = tri.difference(area)
            if rest.area > tri.area - 1e-4: continue
            keep[i] = False; a = t[0, [0, 2]]; M = np.linalg.inv(np.column_stack((t[1, [0, 2]] - a, t[2, [0, 2]] - a)))
            for g in sh.get_parts(rest):
                if g.geom_type != 'Polygon' or g.area < 1e-3: continue
                for q in triangles(g):
                    q = np.asarray(q, float); w = (q - a) @ M.T; v = t[0] + w[:, :1] * (t[1] - t[0]) + w[:, 1:] * (t[2] - t[0]); n = np.cross(v[1, :3] - v[0, :3], v[2, :3] - v[0, :3])
                    if np.linalg.norm(n) < 1e-5: continue
                    add.append(v if n @ v[0, 3:6] > 0 else v[::-1])
        if keep.all(): continue
        g = np.concatenate([f[keep], np.array(add).reshape(-1, 3, 8)]); stats['oldPavers'] += len(g) - len(f)
        if not len(g): T.prims.remove(part); continue
        g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor)

def grown(T, g, by):
    """Continue an outline past the tile border, so that insets do not pull it away from the seam."""
    out = [g]; (x0, z0), (x1, z1) = T.org, T.org + SIZE
    for band, dx, dz in ((sh.box(x0, z0, x0 + .06, z1), -1, 0), (sh.box(x1 - .06, z0, x1, z1), 1, 0), (sh.box(x0, z0, x1, z0 + .06), 0, -1), (sh.box(x0, z1 - .06, x1, z1), 0, 1)):
        for p in sh.get_parts(g.intersection(band)):
            if p.geom_type == 'Polygon': a, b, c, d = p.bounds; out.append(sh.box(min(a, a + dx * by), min(b, b + dz * by), max(c, c + dx * by), max(d, d + dz * by)))
    return sh.union_all(out, grid_size=.01)

def paths(T, sink, ways, S, stats):
    """Asphalt cycle and foot path laid 2 cm proud of a lawn."""
    todo = [(w, side, a, b, r['path']) for w in ways for side in w.sides for a, b, r in S.by.get((w.id, side), ()) if r['type'] == 'lawn' and r.get('path')]
    if not todo: return
    turf = [sh.Polygon(q) for q in sink.lawn]
    for part in T.prims:
        if T.name(part) != GRASS: continue
        f = T.faces(part); c = f[:, :, :3].mean(1); near = np.array([abs(y - T.ground(x, z)) < .4 for x, y, z in c]) & (f[:, :, 4].mean(1) > .75); turf += list(sh.polygons(f[near][:, :, [0, 2]]))
    turf = flat(sh.union_all(flat(np.array(turf, object)), grid_size=.01)); line = []
    for w, side, a, b, o in todo:
        s = np.r_[max(a, 0), w.s[(w.s > a) & (w.s < b)], min(b, w.length)]; q = [w.at(v) for v in s]; line.append(sh.LineString([p + n * side * o['offsetM'] for p, _, n in q]).buffer(o['widthM'] / 2, cap_style='flat', join_style='round'))
    # neighbouring ways meet end to end: close the wedge between their path pieces
    area = sh.union_all(line, grid_size=.01).buffer(1.2).buffer(-1.2).intersection(turf.buffer(.05)).intersection(T.box); area = flat(area.simplify(.02)); ftree = sh.STRtree(facets(T))
    drape(T, ftree, area, WALK_H + .02, lambda p: sink.poly(PATH, p, p[:, [0, 2]])); upright(T, area, WALK_H - .03, WALK_H + .02, lambda p, uv: sink.poly(MATERIAL, p, atlas_uv('concrete', uv[:, 0], uv[:, 1] + .1))); stats['pathM2'] = round(area.area)

def bare_earth(T, sink, stats):
    """Worn patches in lawns whose photos show bare earth; `bare` is the share of 6 m squares that have one."""
    if not sink.bare: return
    turf = flat(sh.union_all(flat(np.array([sh.Polygon(q) for q, _ in sink.bare], object)), grid_size=.01)); share = max(b for _, b in sink.bare); x0, z0, x1, z1 = turf.bounds; spots = []
    for i in range(math.floor(x0 / 6), math.ceil(x1 / 6) + 1):
        for j in range(math.floor(z0 / 6), math.ceil(z1 / 6) + 1):
            if rnd('bare', i, j) > share: continue
            c = np.array([i + rnd('bx', i, j), j + rnd('bz', i, j)]) * 6; r = .6 + 1.3 * rnd('br', i, j); spots.append(sh.Polygon([c + np.array([math.cos(a), math.sin(a)]) * r * (.6 + .7 * rnd('b', i, j, k)) for k, a in enumerate(np.arange(11) * math.tau / 11)]))
    area = flat(sh.union_all(spots).intersection(turf.buffer(-.04)).intersection(T.box)) if spots else sh.Polygon(); drape(T, sh.STRtree(facets(T)), area, WALK_H + .018, lambda p: sink.poly(DIRT, p, p[:, [0, 2]])); stats['bareM2'] = round(area.area)

def shrubs(T, area, base, paint):
    """Low planting as one lumpy surface on a 0.9 m grid; heights depend on world position only, so tiles meet."""
    g = .9; H = lambda i, j: .14 + .42 * rnd('shrub', i, j); edge = area.boundary; sh.prepare(area)
    def lift(x, z):
        i, j = math.floor(x / g), math.floor(z / g); u, v = x / g - i, z / g - j; h = (H(i, j) * (1 - u) + H(i + 1, j) * u) * (1 - v) + (H(i, j + 1) * (1 - u) + H(i + 1, j + 1) * u) * v
        return h * min(1, edge.distance(sh.Point(x, z)) / .3)
    x0, z0, x1, z1 = area.bounds
    for i in range(math.floor(x0 / g), math.ceil(x1 / g)):
        for j in range(math.floor(z0 / g), math.ceil(z1 / g)):
            q = [(i * g, j * g), (i * g + g, j * g), (i * g + g, j * g + g), (i * g, j * g + g)]
            if not area.intersects(sh.Polygon(q)): continue
            for t in ((0, 1, 2), (0, 2, 3)):
                for p in sh.get_parts(sh.Polygon([q[k] for k in t]).intersection(area)):
                    if p.geom_type != 'Polygon' or p.area < 1e-3: continue
                    for tri in triangles(p):
                        v = np.array([(x, T.ground(x, z) + base + lift(x, z), z) for x, z in np.asarray(tri, float)]); n = np.cross(v[1] - v[0], v[2] - v[0]); L = np.linalg.norm(n)
                        if L < 1e-5: continue
                        if n[1] < 0: v = v[::-1]
                        e = .15; ns = np.array([(-(lift(x + e, z) - lift(x - e, z)) / (2 * e), 1, -(lift(x, z + e) - lift(x, z - e)) / (2 * e)) for x, _, z in v]); paint(np.column_stack((v, ns / np.linalg.norm(ns, axis=1, keepdims=True))))

def planters(T, sink, stats):
    """Raised beds with painted walls on strips of type planter: kerb ledge, wall, concrete rim and planted soil."""
    group = collections.defaultdict(list)
    for q, rec in sink.beds: o = rec.get('planter', {}); group[o.get('setbackM', .45), o.get('heightM', .6), o.get('wall', 'stripe')].append(sh.Polygon(q))
    if not group: return
    ftree, phys = sh.STRtree(facets(T)), []
    for (back, high, wall), polys in sorted(group.items()):
        g = grown(T, flat(sh.union_all(flat(np.array(polys, object)), grid_size=.01)).buffer(.02), 3.).buffer(-back - .02, join_style='mitre'); g = g.buffer(-.55).buffer(.55, join_style='round', quad_segs=3).simplify(.03); top = WALK_H + high
        g = sh.union_all([p for p in sh.get_parts(g) if p.geom_type == 'Polygon' and p.area > 4]); bed = flat(g.buffer(-.17, join_style='mitre').intersection(T.box)); body = flat(g.intersection(T.box)); rim = flat(body.difference(bed)); m = ROWS['stripe'][2]
        def face(p, uv):
            if wall == 'concrete': sink.poly(MATERIAL, p, atlas_uv('cracked', uv[:, 0], uv[:, 1] + .2)); return
            v = m - np.clip(uv[:, 1] / high * m, 0, m); u = uv[:, 0]
            if wall == 'red': u = .03 + .14 * (u - u.min()) / max(np.ptp(u), 1e-6)
            sink.poly(MATERIAL, p, atlas_uv('stripe', u, v))
        upright(T, body, WALK_H, top, face, 3.2); drape(T, ftree, rim, top, lambda p: fill(sink, p, 'concrete', p[:, 0], p[:, 2])); 
        for p in sh.get_parts(bed):
            if p.geom_type == 'Polygon' and p.area > .2: shrubs(T, p, top - .02, lambda v: sink.poly(SHRUB, v, v[:, [0, 2]]))
        stats['planterM2'] += round(body.area)
        for p in sh.get_parts(body):
            if p.geom_type != 'Polygon': continue
            q = np.array(p.exterior.simplify(.12).coords)
            for a, b in zip(q, q[1:]):
                L = float(np.linalg.norm(b - a)); c = (a + b) / 2 - T.org
                if L < .3 or (np.abs(c) < .05).any() or (np.abs(c - SIZE) < .05).any(): continue
                k = max(1, math.ceil(L / 12))
                for i in range(k):
                    e = a + (b - a) * (i + .5) / k; y = T.ground(*e); name = f'planter-{T.id}-{len(phys)}'; yaw = math.atan2(b[0] - a[0], b[1] - a[1])
                    phys.append(dict(id=f'col-{name}', feature=name, kind='wall', localCenter=[round(e[0] - T.org[0], 3), round(y + WALK_H + high / 2, 3), round(e[1] - T.org[1], 3)], halfExtents=[.12, round(high / 2, 3), round(L / k / 2, 3)], rotationYXZ=[0., round(yaw, 4), 0.]))
    T.packet['physics'] += phys; save_packet(T); stats['planterColliders'] = len(phys)

def flush(T, sink, ways, S, buf, stats):
    """Stretches paved through at one level: median islands go on a crossing, or a street mouth joins the sidewalk paving."""
    if not S.flush: return
    by = {w.id: w for w in ways}; ftree = sh.STRtree(facets(T)); lanes = [w for w in ways if w.kind == 'pedestrian']; moved = False
    for rec in S.flush:
        w = by.get(str(rec['way'])); a, b = rec.get('from', 0), rec['to']
        if w is None: continue
        c, t, n = w.at((a + b) / 2); L, (d0, d1) = (b - a) / 2, rec['across']; quad = np.array([c + t * u + n * v for u, v in ((-L, d0), (L, d0), (L, d1), (-L, d1))]); rect = sh.Polygon(quad)
        if not rect.intersects(T.box): continue
        T.raw = bytes(buf); planes = hole_planes(rect); road = rec['type'] in ROAD_TYPES; gone, have, high, low = [], [], [], []; edge = rect.buffer(.3)
        def sweep(f, name):
            """Split triangles at the outline; returns the faces that stay, or None when nothing changes."""
            lo, hi = f[:, :, [0, 2]].min(1), f[:, :, [0, 2]].max(1); x0, z0, x1, z1 = edge.bounds; near = np.flatnonzero((hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 1] > z0) & (lo[:, 1] < z1)); keep = np.ones(len(f), bool); add = []; paint = 'paint' in name or 'marking' in name
            for i in near:
                m = f[i].mean(0); h = m[1] - T.ground(m[0], m[2])
                if not -.4 < h < .6: continue
                up = f[i, :, 4].mean() > .6; hit, out = inside(f[i], planes); flat_road = up and h < .06 and name.startswith('road.')
                if up and not paint and any(size(q) > 1e-5 for q in out): (low if flat_road else high).extend(sh.Polygon(q[:, [0, 2]]) for q in out if size(q) > 1e-5)
                if hit is None or size(hit) < 1e-6: continue
                if road and flat_road:
                    if not paint: have.append(sh.Polygon(hit[:, [0, 2]]))
                    continue
                if up and not paint: gone.append(sh.Polygon(hit[:, [0, 2]]))
                keep[i] = False; add += [[p[0], p[k], p[k + 1]] for p in out for k in range(1, len(p) - 1) if size(p[[0, k, k + 1]]) > 1e-6]
            return None if keep.all() else np.concatenate([f[keep], np.array(add).reshape(-1, 3, 8)])
        for name in [k for k in sink.parts if k.startswith(('ground.', 'road.'))]:
            if len(sink.parts[name]) and (g := sweep(np.array(sink.parts[name]), name)) is not None: sink.parts[name] = list(g)
        for part in list(T.prims):
            name = T.name(part)
            if name == 'ground.pavement' or not name.startswith(('ground.', 'road.')): continue
            f = T.faces(part); g = sweep(f, name)
            if g is None: continue
            stats['flushTriangles'] += len(g) - len(f)
            if not len(g): T.prims.remove(part); continue
            g[:, :, 0] -= T.org[0]; g[:, :, 2] -= T.org[1]; append_geometry(T.doc, buf, part, g.reshape(-1, 8), T.origin, T.scale, add_accessor)
        join = lambda v: sh.union_all(flat(np.array(v, object)), grid_size=.01) if len(v) else sh.Polygon()
        area = flat(join(gone).buffer(.06).buffer(-.05).intersection(rect).intersection(T.box).difference(join(have))); stats['flushM2'] += round(area.area); high, low = join(high), join(low)
        if road:
            shift = 1.75 if (k := round(w.road / 1.75)) > 2 and k % 2 else 0
            drape(T, ftree, area, .006, lambda p: sink.poly(ROAD_TYPES[rec['type']], p, np.column_stack(((p[:, [0, 2]] - c) @ n + shift, (p[:, [0, 2]] - c) @ t + (a + b) / 2))))
        else:   # carriageway lane of a crossed pedestrian street keeps its own row, the rest follows the slab courses of that street
            spec = TYPES[rec['type']]; row = spec[-1][0]; cross = min(lanes, key=lambda v: sh.LineString(v.p).distance(rect), default=None); axis = t; inner = sh.Polygon()
            if cross is not None and (line := sh.LineString(cross.p)).distance(rect) < 1:
                q = line.project(sh.Point(quad[0] / 2 + quad[3] / 2)); axis = cross.at(min(max(q, .1), cross.length - .1))[1]; kind = TYPES[S.get(cross, 1, q)['type']] or [('concrete', None)]
                if len(kind) > 1: inner = line.buffer(kind[0][1], cap_style='flat'); drape(T, ftree, flat(area.intersection(inner)), WALK_H, lambda p: fill(sink, p, kind[0][0], (p[:, [0, 2]] - cross.p[0]) @ axis, (p[:, [0, 2]] - cross.p[0]) @ np.array([-axis[1], axis[0]])))
            drape(T, ftree, flat(area.difference(inner)), WALK_H, lambda p: fill(sink, p, row, (p[:, [0, 2]] - c) @ axis, (p[:, [0, 2]] - c) @ np.array([-axis[1], axis[0]])))
        # borders: a kerb face where the raised island goes on, a short ramp where the carriageway goes on
        for i in range(4):
            p, q = quad[i], quad[(i + 1) % 4]; u = (q - p) / np.linalg.norm(q - p); m = np.array([-u[1], u[0]]); m = m if (c - p) @ m < 0 else -m   # m points out of the stretch
            side = sh.LineString([p + m * .08, q + m * .08]); other = (high if road else low.difference(high.buffer(.02))).buffer(.03)
            for g in sh.get_parts(side.intersection(other).intersection(T.box)):
                if g.geom_type != 'LineString' or g.length < .15: continue
                e = np.array(g.coords)[[0, -1]] - m * .08; y = lambda v, h: (v[0], T.ground(*v) + h, v[1]); ln = g.length
                if road: v = np.array([y(e[0], -.03), y(e[1], -.03), y(e[1], WALK_H), y(e[0], WALK_H)]); nrm = np.array([-m[0], 0, -m[1]]); uv = (np.array([0, ln, ln, 0]), np.array([.05, .05, .25, .25])); kind = 'slab'
                elif i % 2 == 0: continue
                else: r = m * 1.2; v = np.array([y(e[0], WALK_H), y(e[1], WALK_H), y(e[1] + r, .014), y(e[0] + r, .014)]); nrm = np.cross(v[1] - v[0], v[3] - v[0]); nrm = nrm / np.linalg.norm(nrm) * np.sign(nrm[1]); uv = (np.array([0, ln, ln, 0]), np.array([0, 0, 1.2, 1.2])); kind = 'slab'
                if np.cross(v[1] - v[0], v[2] - v[0]) @ nrm < 0: v, uv = v[::-1], (uv[0][::-1], uv[1][::-1])
                fill(sink, np.column_stack((v, np.tile(nrm, (4, 1)))), kind, *uv)
        if road: continue
        for lane in T.packet['lanes']:   # vehicles ride up with the paving
            if lane['kind'] == 'sidewalk': continue
            pts = np.array(lane['localCenterline']); xz = sh.LineString(pts[:, [0, 2]] + T.org)
            if not xz.intersects(rect): continue
            marks = sorted({round(xz.project(sh.Point(v)), 3) for v in xz.coords} | {round(xz.project(sh.Point(v)) + e, 3) for g in sh.get_parts(xz.intersection(rect.exterior)) for v in g.coords for e in (-1.2, 0, 1.2)}); old = np.array([xz.project(sh.Point(v)) for v in xz.coords]); new = []
            for s in marks:
                if not 0 <= s <= xz.length: continue
                v = xz.interpolate(s); new.append([round(v.x - T.org[0], 2), round(float(np.interp(s, old, pts[:, 1])) + WALK_H * max(0, 1 - rect.distance(v) / 1.2), 2), round(v.y - T.org[1], 2)])
            lane['localCenterline'] = new; moved = True
    if moved: save_packet(T)

def save_packet(T): f = T.out / f'{T.id}.json'; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(T.packet, ensure_ascii=False, separators=(',', ':'))); tmp.replace(f)

def guides(T, sink, ways, S, street, ramps, stats):
    """Guide strips on sections with guide=true, kept off ramps and corners."""
    from roadside_fixtures import SurfaceIndex
    index = None
    for w in ways:
        for side in w.sides:
            for a, b, rec in S.by.get((w.id, side), ()):
                if not rec.get('guide') or w.walk: continue
                if index is None: index = SurfaceIndex(); f = street[:, :, :3].copy(); f[:, :, [0, 2]] -= T.org; index.add(f); index.finalize()
                def top(x, z): h = index.heights(np.array([x, z]) - T.org); return max(h, default=None)
                off = w.d0 + rec.get('guideOffsetM', 1.9)
                for i in range(math.floor(max(a, 0) / 3.2), math.ceil(min(b, w.length) / 3.2)):
                    s0, s1 = max(i * 3.2, a, .6), min((i + 1) * 3.2, b, w.length - .6)
                    if s1 - s0 < .3: continue
                    (p, t, n), (q, _, m) = w.at(s0), w.at(s1 - 1e-6); p, q = p + n * side * off, q + m * side * off
                    if not T.box.covers(sh.LineString([p, q])):   # each tile lays its own part
                        cut = T.box.intersection(sh.LineString([p, q]))
                        if cut.is_empty or cut.length < .02: continue
                        c = np.array(cut.coords); s0 += np.linalg.norm(c[0] - p); p, q = c[0], c[-1]
                    if any(r[0].distance(sh.LineString([p, q])) < .25 for r in ramps): continue
                    nn = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p); inner = [T.box.exterior.distance(sh.Point(v)) < .25 for v in (p, q)]
                    probe = [v + nn * d for v, e in zip((p, q), inner) for d in (-.2, .2) if not e]
                    if any(top(*v) is None for v in probe): continue
                    height = lambda x, z: v if (v := top(x, z)) is not None else T.ground(x, z) + WALK_H
                    tactile_guide(sink, p, q, height, phase=s0); stats['guideM'] += round(float(np.linalg.norm(q - p)), 2)

def job(a): return build(*a)

def apply(assets, tiles, sections, workers=2):
    """Demo and integration entry point: restyle packed tiles in place and update the tile index once."""
    data = json.loads(Path(sections).read_text()) if not isinstance(sections, dict) else sections; Sections(data); idx = Path(assets) / 'corridor/index.json'
    with ProcessPoolExecutor(workers) as ex: out = list(ex.map(job, [(assets, t, data) for t in tiles]))   # tiles only read their neighbours' ground heights
    m = json.loads(idx.read_bytes())
    for r in out:
        print(*r, flush=True)
        if len(r) == 3: e = m['tiles'][r[0]]; e['triangles'] += r[2]['tris']; e['peakCellTriangles'] += r[2]['peakCell']
    idx.write_text(json.dumps(m, ensure_ascii=False, separators=(',', ':'))); return out

def locate(x, z, data=None, look=None):
    """Which section does a point or photo belong to? With look (compass degrees) the point is a camera on the street
    and the side it looks at is returned; without it, the nearest sidewalk or footpath."""
    tile = f'{math.floor(x / SIZE)}_{math.floor(z / SIZE)}'; best = None; view = None if look is None else np.array([math.sin(math.radians(look)), -math.cos(math.radians(look))])
    for w in streets(tile):
        if view is not None and w.walk: continue
        for i in range(len(w.t)):
            v = np.array((x, z)) - w.p[i]; s = float(np.clip(v @ w.t[i], 0, w.s[i + 1] - w.s[i])); d = float(np.linalg.norm(v - w.t[i] * s)); side = 1 if (view if view is not None else v) @ w.n[i] >= 0 else -1
            gap = d if w.walk or view is not None else abs(d - (w.d0 + w.d1) / 2)
            if best is None or gap < best[0]: best = (gap, dict(tile=tile, way=w.id, name=w.tags.get('name'), highway=w.kind, side='both' if w.walk else 'right' if side > 0 else 'left', metre=round(float(w.s[i]) + s, 1), wayLengthM=round(float(w.length), 1), distanceToCentreM=round(d, 1)))
    if best is None: return None
    r = best[1]
    if data: rec = Sections(data).get(next(w for w in streets(tile) if w.id == r['way']), -1 if r['side'] == 'left' else 1, r['metre']); r['type'], r['section'] = rec['type'], rec['id']
    return r

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True); here = Path(__file__).parent / 'paving-sections.json'
    p = sub.add_parser('apply'); p.add_argument('assets'); p.add_argument('tiles', nargs='+'); p.add_argument('--sections', default=here)
    p = sub.add_parser('locate'); p.add_argument('x', type=float); p.add_argument('z', type=float); p.add_argument('--look', type=float, help='compass direction the photo looks at'); p.add_argument('--sections', default=here)
    p = sub.add_parser('check'); p.add_argument('file'); a = ap.parse_args()
    if a.cmd == 'apply': apply(a.assets, a.tiles, a.sections)
    elif a.cmd == 'locate': f = Path(a.sections); print(json.dumps(locate(a.x, a.z, json.loads(f.read_text()) if f.exists() else None, a.look), ensure_ascii=False))
    else: bad = check(json.loads(Path(a.file).read_text())); print('\n'.join(bad) or 'ok'); sys.exit(bool(bad))
