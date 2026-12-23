"""What is modelled near a point? usage: where.py X Z [RADIUS=40]   (world metres)
Lists building lots (id, floors, look), detected signs and objects (feature ids, dates) and the street section, for use in areas/data."""
import sys, json, math
sys.dont_write_bytecode = True; S = '/opt/bogota/kit/'; sys.path[:0] = [S + 'blocks', S + 'areas', S + 'parts/shopfronts', '/opt/bogota/project/src/tools/corridor']
import shapely as sh, numpy as np, city_kit as cb
kit = cb.kit; x, z = map(float, sys.argv[1:3]); r = float(sys.argv[3]) if len(sys.argv) > 3 else 40; p = sh.Point(x, z); tile = f'{math.floor(x / 640)}_{math.floor(z / 640)}'
L = cb.lots_in(S + 'citydata/const/CONST.gpkg', (x - r, z - r, x + r, z + r)); rows = []
for lot, f in L.items():
    g = sh.union_all([sh.make_valid(q) for a in f.values() for q in a]); d = g.distance(p)
    if d <= r:
        c = g.centroid; K = kit.look(lot, kit.district_of(c.x, c.y), max(f)); rows.append((d, lot, max(f), round(g.area), round(c.x), round(c.y), K['up'], 'override' if lot in kit.LOTS else ''))
print('tile', tile, 'district', kit.district_of(x, z)); print('LOTS  distance  lot  floors  area_m2  centre_x  centre_z  wall')
for q in sorted(rows): print(' ', round(q[0], 1), *q[1:])
print('DETECTED  distance  feature_id  type  x  z  first..last')
for i, v, a, b, f, l in sorted(json.load(open(S + 'survey/features.json')).get(tile, []), key=lambda q: math.hypot(q[2] - x, q[3] - z)):
    d = math.hypot(a - x, b - z)
    if d > r: break
    if any(k in v for k in ('sign', 'regulatory', 'warning', 'information', 'trash', 'bench', 'hydrant', 'rack', 'manhole', 'basin', 'junction', 'banner', 'bollard')): print(' ', round(d, 1), i, v, round(a, 1), round(b, 1), f[:10], '..', l[:10])
