"""Demo placement: detections and OSM records -> clear pole sites and walls in packed tiles."""
import collections, json, math, sys
import xml.etree.ElementTree as ET
from pathlib import Path
R = Path('/opt/bogota/project'); HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(R / 'src/tools/corridor'), str(R / 'src/prep/corridor')]
import numpy as np, shapely as sh
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, write_glb
from regulatory_signage import Paint, normal2, unit
from roadside_fixtures import SurfaceIndex, read_glb
from route_grade import ground_at
SIZE, STEP = 640, 16; KX = 111320 * math.cos(math.radians(4.6368)); KZ = 110574
PLATE_Y = 3.42          # in the plain band between shop fascias and first-floor windows of the facade textures
FEATURES = HERE.parent.parent / 'survey/features.json'
ROADS = {'road.asphalt', 'road.trunk', 'road.concrete', 'road.concrete.worn', 'road.concrete.red', 'road.busway', 'road.cycleway', 'bridge.deck'}
sys.path.insert(0, '/opt/bogota/kit/areas'); import areas
WALK = {'ground.walks', 'ground.sidewalk', 'ground.brickPavers', 'ground.pavement', 'ground.grass'}
BLOCK = {'station.floor', 'station.glass', 'bridge.footdeck', 'road.separator', 'canal.water', 'water', 'water.channel', 'tunnel.floor', 'tunnel.busway'}
RING = sorted(((i * .25, j * .25) for i in range(-20, 21) for j in range(-20, 21) if i * i + j * j <= 400), key=lambda p: (p[0] ** 2 + p[1] ** 2, p))


class Tile:
    def __init__(self, folder, tile):
        self.id, self.path = tile, folder / f'{tile}.glb.gz'; tx, tz = map(int, tile.split('_')); self.org = np.array([tx * SIZE, tz * SIZE], float)
        self.packet = json.loads((folder / f'{tile}.json').read_bytes()); self.doc, self.raw = read_glb(self.path); node = next(n for n in self.doc['nodes'] if n.get('name') == tile)
        self.scale, self.origin = np.asarray(node['scale'], float), np.asarray(node['translation'], float); self.parts = self.doc['meshes'][node['mesh']]['primitives']
        self.road, self.walk, self.block, self.build = (SurfaceIndex() for _ in range(4)); walls = []
        near = [p for n in self.doc['nodes'] if str(n.get('name', '')).endswith(' near') for p in self.doc['meshes'][n['mesh']]['primitives']]   # 3D buildings, same scale and origin
        for part in self.parts + near:
            name = self.doc['materials'][part['material']]['name']; group = self.road if name in ROADS else self.walk if name in WALK else self.block if name in BLOCK else self.build if name.startswith('building.') else None
            if group is None: continue
            v, ix = mesh_arrays(self.doc, self.raw, part, self.scale, self.origin); f = v[ix][:, :, :3].astype(float); group.add(f)
            if group is self.build:
                n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]); L = np.linalg.norm(n, axis=1); ok = (L > 1e-6) & (np.abs(n[:, 1]) < .02 * L); walls.append((f[ok], (n[ok] / L[ok, None])[:, [0, 2]]))
        for s in (self.road, self.walk, self.block, self.build): s.finalize()
        self.walls = [np.concatenate(q) for q in zip(*walls)] if walls else (np.empty((0, 3, 3)), np.empty((0, 2)))
        self.foot = [sh.Polygon(r).buffer(0) for c in self.packet['physics'] + [{'kind': 'building', 'footprintParts': self.packet.get('buildingOutlines', [])}] if c['kind'] == 'building' for r in c.get('footprintParts', [])]; self.tree = sh.STRtree(self.foot)
        a, d, e, o = [], [], [], []
        for l in self.packet['lanes']:
            if l['kind'] not in ('traffic-lane', 'bus-lane') or l.get('underground'): continue
            q = np.asarray(l['localCenterline'], float)[:, [0, 2]]; g = np.linalg.norm(np.diff(q, axis=0), axis=1); s = np.r_[0, np.cumsum(g)]
            for i in np.flatnonzero(g > .05): a.append(q[i]); d.append((q[i + 1] - q[i])); e.append(s[-1] - s[i + 1]); o.append(l['kind'] == 'bus-lane')
        self.a, self.d, self.end, self.bus = np.array(a), np.array(d), np.array(e), np.array(o); self.len = np.linalg.norm(self.d, axis=1)
        self.poles = [np.array([p['localPosition'][0], p['localPosition'][2]]) for p in self.packet['placements'] if p['asset'] in ('utility.pole', 'signal.parametric')]
        self.signals = [np.array([p['localPosition'][0], p['localPosition'][2]]) for p in self.packet['placements'] if p['asset'] == 'signal.parametric']; self.done = []
    def overpass(self, p, road):
        """True when a deck within 5 m stands above traffic and would hide or hit an overhead panel."""
        f = self.block.nearby(p, 5); return bool(len(f)) and bool((f[:, :, 1].max(1) > road + 3).any())
    def ground(self, p): return ground_at({self.id: self.packet}, SIZE, STEP, *(self.org + p))
    def lanes_near(self, p, radius):
        t = np.clip(((p - self.a) * self.d).sum(1) / self.len ** 2, 0, 1); gap = np.linalg.norm(self.a + self.d * t[:, None] - p, axis=1); u = self.d / self.len[:, None]
        side = ((p - self.a) * np.column_stack((-u[:, 1], u[:, 0]))).sum(1); i = np.flatnonzero((gap < radius) & ~self.bus); return [(gap[k], u[k], side[k] > 0, self.end[k] + self.len[k] * (1 - t[k])) for k in i]
    def lane_gap(self, p): t = np.clip(((p - self.a) * self.d).sum(1) / self.len ** 2, 0, 1); return np.linalg.norm(self.a + self.d * t[:, None] - p, axis=1).min()
    def facing(self, p, ends=False):
        """Travel direction of the traffic a sign here addresses: the nearest lane that keeps the sign on its right."""
        c = [q for q in self.lanes_near(p, 9.) if q[2]] or self.lanes_near(p, 9.)
        return None if not c else min(c, key=lambda q: (q[3] if ends and q[3] < 25 else 99 if ends else 0, q[0]))[1]
    def clear(self, p, half, max_gap=3.5, lane=2.0):
        """Ground height at p when a pole and its panel fit there, else None."""
        if not (1 < p[0] < SIZE - 1 and 1 < p[1] < SIZE - 1) or self.lane_gap(p) < max(lane, half + 1.3): return None
        r = self.road.nearest(p, max_gap)[0]
        if not half + .3 <= r <= max_gap: return None
        if self.build.nearest(p, half + .15)[0] < half + .06 or self.block.nearest(p, .7)[0] < .6 or len(self.tree.query(sh.Point(p).buffer(half + .06), predicate='intersects')): return None
        if any(np.hypot(*(q - p)) < .8 for q in self.poles) or any(np.hypot(*(q - p)) < 1.2 for q in self.done): return None
        y = self.ground(p); h = self.walk.heights(p); h = h[np.abs(h - y) < .65] if y is not None else []
        return float(h.max()) if len(h) else None
    def site(self, p, half, reach=5., **kw):
        for o in RING:
            if o[0] ** 2 + o[1] ** 2 > reach ** 2: return None
            q = p + o; y = self.clear(q, half, **kw)
            if y is not None: return q, y
    def collider(self, key, p, base, half=.04, height=2.6):
        self.done.append(p); self.packet['physics'].append({'id': key, 'feature': key, 'kind': 'fixture', 'localCenter': [round(float(p[0]), 3), round(base + height / 2, 3), round(float(p[1]), 3)], 'halfExtents': [half, height / 2, half], 'rotationYXZ': [0, 0, 0]})


def osm(tile, org):
    root = ET.parse(R / f'osm/candelaria_{tile}.osm').getroot(); at, tags, ways = {}, {}, []
    for n in root.iter('node'):
        at[n.get('id')] = np.array([(float(n.get('lon')) + 74.0793) * KX, (4.6368 - float(n.get('lat'))) * KZ]) - org; t = {k.get('k'): k.get('v') for k in n.findall('tag')}
        if t: tags[n.get('id')] = t
    for w in root.iter('way'):
        t = {k.get('k'): k.get('v') for k in w.findall('tag')}
        if t.get('highway') in ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'residential', 'living_street', 'unclassified', 'pedestrian') or t.get('highway', '').endswith('_link'):
            ways.append((w.get('id'), t, [r.get('ref') for r in w.findall('nd') if r.get('ref') in at]))
    return at, tags, [w for w in ways if len(w[2]) > 1]


def junctions(at, ways):
    """node -> {street name: (unit direction, one-way)} where two named streets really share a node."""
    out = collections.defaultdict(dict)
    for _, t, refs in ways:
        if 'name' not in t or t['name'] == 'TransMilenio' or t.get('bridge') == 'yes' or t.get('tunnel') == 'yes' or t['highway'].endswith('_link'): continue
        for i, r in enumerate(refs):
            a, b = refs[max(0, i - 1)], refs[min(len(refs) - 1, i + 1)]; v = at[b] - at[a]
            if np.hypot(*v) > .1: out[r].setdefault(t['name'], (v / np.hypot(*v), t.get('oneway') in ('yes', '1'), 0 < i < len(refs) - 1))
    return {k: v for k, v in out.items() if len(v) == 2 and abs(np.dot(*[d[0] for d in v.values()])) < .8}


def wall_runs(T, j, radius, up):
    """Straight wall runs near point j, sliced `up` metres above the ground there."""
    f, n = T.walls; near = (np.abs(f[:, :, [0, 2]].mean(1) - j) < radius + 8).all(1); y = T.ground(j) + up; f, n = f[near], n[near]; runs = collections.defaultdict(list)
    for t, m in zip(f, n):
        h = t[:, 1] - y; p = [t[a][[0, 2]] + (t[b] - t[a])[[0, 2]] * h[a] / (h[a] - h[b]) for a, b in ((0, 1), (1, 2), (2, 0)) if h[a] * h[b] < 0]
        if len(p) == 2: d = np.array([-m[1], m[0]]); runs[tuple(np.round(m, 2)), round(float(m @ p[0]), 1)].append((*sorted((float(d @ p[0]), float(d @ p[1]))), m, float(m @ p[0])))
    for q in runs.values():
        q.sort(key=lambda s: s[:2]); lo, hi, m, c = q[0]
        for s in (*q[1:], (1e9, 1e9, m, c)):
            if s[0] > hi + .05:
                d = np.array([-m[1], m[0]]); yield d * lo + m * c, d * hi + m * c, m; lo, hi, m, c = s
            else: hi = max(hi, s[1])


def apply(assets_dir, tiles, walls=.7, two_dates=True):
    """Add signs to packed tiles of a game copy. `walls` is the share of junctions given a corner plate;
    `two_dates=False` also trusts detections from a single day."""
    import part as S
    folder = Path(assets_dir).resolve() / 'corridor'
    if str(folder).startswith(str(R)) or 'scratchpad/stage_game' in str(folder): raise ValueError('work on a copy of the game')
    features = json.loads(FEATURES.read_bytes()) if FEATURES.exists() else {}; index = json.loads((folder / 'index.json').read_bytes()); report = []
    for tile in tiles:
        T = Tile(folder, tile)
        if S.MARK in T.doc.get('extras', {}): report.append(dict(tile=tile, skipped='already has signs')); continue
        paint, log, skipped = Paint(), [], collections.Counter(); at, tags, ways = osm(tile, T.org); J = junctions(at, ways); size = lambda: sum(len(v) for v in paint.parts.values())
        def note(kind, p, before, **kw): log.append(dict(kind=kind, x=round(float(T.org[0] + p[0]), 2), z=round(float(T.org[1] + p[1]), 2), triangles=size() - before, **kw))
        # 1. detections seen on two different dates, merged into posts
        rows = []
        for i, v, x, z, first, last in sorted(areas.features(tile, features.get(tile, []), 'signs'), key=lambda r: str(r[0])):
            t = v[5:] if v.startswith('area:') else S.OBJECT_VALUES.get(v)
            if t is None: continue
            if two_dates and first[:10] == last[:10]: skipped['one date only'] += 1; continue
            rows.append((t, np.array([x, z]) - T.org, str(i), last))
        rows.sort(key=lambda r: (r[3], r[2]), reverse=True); posts = []
        for r in rows:
            near = next((g for g in posts if np.hypot(*(g[0][1] - r[1])) < 2.2), None)
            if near is None:
                if any(np.hypot(*(q[1] - r[1])) < 7 and q[0] == r[0] for g in posts for q in g): skipped['duplicate'] += 1
                else: posts.append([r])
            elif len(near) < 2 and r[0] not in [q[0] for q in near] and 'street_post' not in (r[0], near[0][0]) and not (r[0].startswith('speed') and any(q[0].startswith('speed') for q in near)): near.append(r)
            else: skipped['duplicate'] += 1
        order = lambda n: (0 if S.FACES[n]['shape'] in ('diamond', 'pentagon') else 2 if n == 'here_left' else 1, n)
        for g in posts:
            p = np.mean([r[1] for r in g], axis=0); names = [r[0] for r in g]; before = size()
            if 'street_post' in names:
                q = T.site(p, .45); f = q and T.facing(q[0]); near = min(J, key=lambda k: np.hypot(*(at[k] - p)), default=None)
                if not q or f is None or near is None or np.hypot(*(at[near] - p)) > 35 or not all(S.writable(n, 'post') for n in J[near]): skipped['street post without junction or site'] += 1; continue
                lines = []
                for n, (d, one, _) in sorted(J[near].items(), key=lambda s: -abs(s[1][0] @ f)):
                    if not lines: lines.append((n, 'up'))
                    else: lines.append((n, 'right' if not one or d @ normal2(f) > 0 else 'left'))
                S.street_post(paint, q[0], q[1], f, lines); T.collider(f'sign-post-{g[0][2]}', *q); note('street_post', q[0], before, to=[round(float(v), 3) for v in f], rows=lines, junction=near, features=[r[2] for r in g]); continue
            names.sort(key=order); half = max(S.FACES[n]['sizeCm'][0] for n in names) / 200; q = T.site(p, half)
            if not q: skipped['no clear site within 5 m'] += 1; continue
            f = T.facing(q[0], names[0] in ('stop', 'yield'))
            if f is None: skipped['no lane nearby'] += 1; continue
            if names[0].startswith('one_way'):      # read from the crossing street: arrow follows the lane
                right = normal2(f); view = right if (min(T.lanes_near(q[0], 9.), key=lambda s: s[0])[2]) else -right; names = ['one_way_right' if normal2(view) @ f > 0 else 'one_way_left']; f = view
            S.sign(paint, *q, f, *names, plate='EN ESTA|CUADRA' if names == ['no_parking'] and int(g[0][2]) % 3 == 0 else None); T.collider(f'sign-{g[0][2]}', *q)
            note('+'.join(names), q[0], before, to=[round(float(v), 3) for v in f], moved=round(float(np.hypot(*(q[0] - p))), 2), features=[r[2] for r in g])
        # 2. OSM stop, give-way and bus-stop nodes not already covered
        for k, t in sorted(tags.items()):
            kind = {'stop': 'stop', 'give_way': 'yield', 'bus_stop': 'bus_stop'}.get(t.get('highway')); p = at[k]
            if not kind or not (0 < p[0] < SIZE and 0 < p[1] < SIZE): continue
            if kind != 'bus_stop':
                way = next((w for w in ways if k in w[2]), None)
                if way is None or t.get('direction') not in ('forward', 'backward', None): continue
                i = way[2].index(k); f = unit(at[way[2][min(i + 1, len(way[2]) - 1)]] - at[way[2][max(i - 1, 0)]]); f = -f if t.get('direction') == 'backward' else f
                if t.get('direction') is None and way[1].get('oneway') != 'yes': skipped['OSM stop without direction'] += 1; continue
                if any(kind in l['kind'] and np.hypot(l['x'] - T.org[0] - p[0], l['z'] - T.org[1] - p[1]) < 14 for l in log): continue
                q = T.site(p + normal2(f) * 4.2, .34, 3.)
            else: q = T.site(p, .3); f = q and T.facing(q[0])
            if not q or f is None: skipped[f'OSM {kind}: no clear site'] += 1; continue
            before = size(); S.bus_stop(paint, *q, f) if kind == 'bus_stop' else S.sign(paint, *q, f, kind); T.collider(f'sign-osm-{k}', *q); note(kind, q[0], before, to=[round(float(v), 3) for v in f], osm=k)
        # 3. overhead direction signs: OSM destinations beside a direction sign detected on two dates
        seen = [np.array(r[2:4]) - T.org for r in features.get(tile, []) if r[1] in ('information--general-directions--g1', 'object--traffic-sign--direction-front') and r[4][:10] != r[5][:10]]
        hung = []
        for wid, t, refs in sorted(ways, key=lambda w: w[0]):
            dest = [s.strip() for k in ('destination:street', 'destination') for s in t.get(k, '').split(';') if s.strip()][:2]; p = at[refs[0]]; d = at[refs[1]] - p
            if not dest or not (0 < p[0] < SIZE and 0 < p[1] < SIZE): continue
            f = unit(d); dest = [s.replace('Avenida ', 'Av ') for s in dest]
            if not any(np.hypot(*(s - p)) < 60 for s in seen): skipped['destination without a detected sign'] += 1; continue
            if any(np.hypot(*(h - p)) < 45 for h in hung) or not all(c == ' ' or c in S.A['glyphs']['post'] for s in dest for c in s): continue
            for back in range(0, 40, 3):
                q = T.site(p - f * back + normal2(f) * 6, .35, 4.5, max_gap=5.); 
                if not q: continue
                w = max(3.0, max(S.text_width(s, 'post', .28) for s in dest) + 1.05); side = -normal2(f); span = sh.LineString([q[0] + side * .3, q[0] + side * (max(5.2, w / 2 + .8) + w / 2)]).buffer(.6)
                if len(T.tree.query(span, predicate='intersects')) or any(np.hypot(*(s - q[0])) < 9 for s in T.signals): continue
                ys = [h for u in np.linspace(1, 8, 8) for h in T.road.heights(q[0] + side * u)]; g0 = q[1]
                if not ys or max(ys) - g0 > 1.5 or any(len(T.block.heights(q[0] + side * u)) for u in np.linspace(0, 8, 9)): continue
                if any(len(T.block.nearby(q[0] + side * 4 - f * u, 3)) and T.block.nearest(q[0] + side * 4 - f * u, 5)[0] < 5 and T.overpass(q[0] + side * 4 - f * u, max(ys)) for u in range(-4, 41, 4)): continue
                before = size(); arrow = 'up-right' if t['highway'].endswith('_link') else 'up'; S.overhead(paint, *q, max(ys), f, [(s, arrow) for s in dest]); T.collider(f'sign-overhead-{wid}', *q, .14, 7.5); hung.append(p); note('overhead', q[0], before, to=[round(float(v), 3) for v in f], rows=dest, way=wid); break
            else: skipped['overhead: no clear site'] += 1
        # 4. corner plates on real walls at real junctions
        for k, streets in sorted(J.items()):
            j = at[k]
            if not (12 < j[0] < SIZE - 12 and 12 < j[1] < SIZE - 12) or int(k) * 2654435761 % 1000 >= walls * 1000: continue
            if not all(S.split_name(n) and S.writable(n) for n in streets): skipped['junction name without a number'] += 1; continue
            if len({S.split_name(n)[0].replace('AV ', '') for n in streets}) < 2: skipped['junction of two streets of one kind, name doubtful'] += 1; continue
            if any(l['kind'] == 'wall_plate' and np.hypot(l['x'] - T.org[0] - j[0], l['z'] - T.org[1] - j[1]) < 22 and set(l['rows']) == set(streets) for l in log): continue
            best = None
            for a, b, m in wall_runs(T, j, 20, PLATE_Y):
                L = np.hypot(*(b - a))
                if L < 1.6: continue
                for e, o in ((a, b), (b, a)):
                    gap = np.hypot(*(e - j)); u = (o - e) / L; c = e + u * .6
                    if 3 < gap < 20 and (j - c) @ m > 1.5 and (best is None or gap < best[0]) and not len(T.tree.query(sh.LineString([c + m * .12, c + m * 1.6]), predicate='intersects')) and T.road.nearest(c, 9)[0] < 9: best = gap, c, m
            if not best: skipped['junction without a corner wall'] += 1; continue
            _, c, m = best; along = np.array([-m[1], m[0]]); first, second = sorted(streets, key=lambda n: -abs(streets[n][0] @ along)); before = size()
            y = T.ground(c + m * .5) + PLATE_Y; S.wall_plate(paint, c + m * .0, y, m, first, second); note('wall_plate', c, before, to=[round(float(-v), 3) for v in m], rows=[first, second], node=k)
        tris = np.asarray(paint.parts[S.MATERIAL]).reshape(-1, 3, 8); data = bytearray(T.raw); pts = tris.reshape(-1, 8)
        if not np.isfinite(pts).all() or pts[:, [0, 2]].min() < 0 or pts[:, [0, 2]].max() > SIZE: raise ValueError(f'{tile}: signs outside the tile')
        T.doc['materials'].append({'name': S.MATERIAL, 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0, 'roughnessFactor': .55}})
        part = dict(mode=4, material=len(T.doc['materials']) - 1); append_geometry(T.doc, data, part, pts, T.origin, T.scale, add_accessor); T.parts.append(part)
        T.doc.setdefault('extras', {})[S.MARK] = dict(count=len(log), triangles=len(tris)); write_glb(T.path, T.doc, compact_views(T.doc, data)); (folder / f'{tile}.json').write_text(json.dumps(T.packet, ensure_ascii=False, separators=(',', ':')))
        cell = collections.Counter(map(tuple, np.clip(tris[:, :, [0, 2]].mean(1) // 80, 0, 7).astype(int))); e = index['tiles'][tile]; e['triangles'] += len(tris); e['draws'] += 1; e['peakCellTriangles'] += max(cell.values())
        report.append(dict(tile=tile, placed=dict(collections.Counter(l['kind'] for l in log)), triangles=len(tris), peakCell=max(cell.values()), skipped=dict(skipped), log=log))
    (folder / 'index.json').write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':'))); return report
