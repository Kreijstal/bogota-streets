"""First-generation buildings of a packed tile, by footprint, and which of their triangles belong to each."""
import sys, collections, json
sys.dont_write_bytecode = True; sys.path[:0] = [str(__import__('pathlib').Path(__file__).parent), '/opt/bogota/project/src/tools/corridor']
from pathlib import Path
import numpy as np, shapely as sh
from intersection_surfaces import mesh_arrays
from roadside_fixtures import read_glb
WALLS = {'building.house', 'building.brick', 'building.concrete'}; SPECIAL = {'building.sandstone', 'building.university'}
TRIM = {'ground.brickPavers', 'road.curb', 'station.floor', 'road.separator', 'road.tactile'}   # also used for parapets and clay-tile roofs
def tagged(files, org, size):
    """OpenStreetMap buildings with a surveyed floor count: [(way id, world polygon, floors)] touching the tile."""
    import xml.etree.ElementTree as ET
    out = {}
    for f in files:
        root = ET.parse(f).getroot(); at = {n.get('id'): ((float(n.get('lon')) + 74.0793) * 111320 * np.cos(np.radians(4.6368)), (4.6368 - float(n.get('lat'))) * 110574) for n in root.iter('node')}
        for w in root.iter('way'):
            tag = {t.get('k'): t.get('v') for t in w.iter('tag')}
            try: n = int(float(tag.get('building:levels', '')))
            except ValueError: continue
            q = [at[x.get('ref')] for x in w.iter('nd') if x.get('ref') in at]
            if 'building' in tag and len(q) > 3 and 0 < n < 80:
                g = sh.make_valid(sh.Polygon(q))
                if g.intersects(sh.box(*org, *(np.asarray(org) + size))): out[w.get('id')] = (g, n)
    return [(k, *v) for k, v in sorted(out.items())]

def stock(doc, raw, node, packet, ground):
    """Every older building: those with a collision footprint, then those only visible as a roof.
    -> [dict(ids, foot, special, keep, tris)], {primitive index: building number per triangle, -1 = none}"""
    s, o = np.array(node['scale'], float), np.array(node.get('translation', [0, 0, 0]), float); B, own, T, trim = [], {}, {}, {}
    for c in packet['physics']:
        if c['kind'] == 'building' and c.get('footprintParts'):
            f = sh.union_all([sh.make_valid(sh.Polygon(r)) for r in c['footprintParts']], grid_size=.01)
            B.append(dict(id=c['id'], foot=f, special=False, tris=0, keep='bldg-' not in c['id'], top=-1e9))
    for k, p in enumerate(doc['meshes'][node['mesh']]['primitives']):
        name = doc['materials'][p['material']]['name']
        if name in WALLS | SPECIAL | {'building.roof'}: v, ix = mesh_arrays(doc, raw, p, s, o); T[k] = name, v[ix]
        elif name in TRIM:
            v, ix = mesh_arrays(doc, raw, p, s, o); t = v[ix]; m = t[:, :, :3].mean(1)
            trim[k] = t, np.array([y > ground(x, z) + 2.2 for x, y, z in m], bool) if len(t) else np.zeros(0, bool)
    wall = np.concatenate([t[np.abs(t[:, :, 4]).max(1) < .3] for _, t in T.values()]) if T else np.zeros((0, 3, 8)); wt = sh.STRtree(sh.points(wall[:, :, [0, 2]].mean(1))); wtop = wall[:, :, 1].max(1)
    known = sh.union_all([b['foot'] for b in B], grid_size=.01).buffer(.45) if B else sh.Polygon(); sh.prepare(known); roofs = []
    for name, t in T.values():
        up = t[t[:, :, 4].mean(1) > .3][:, :, [0, 2]]
        if len(up):
            e, g = up[:, 1] - up[:, 0], up[:, 2] - up[:, 0]; up = up[np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) > .01]
            roofs += [r for r in sh.make_valid(sh.polygons(up)) if not known.contains(sh.centroid(r))]
    for t, high in trim.values():      # roofs in a trim material count only when building walls rise to them
        up = t[high]; up = up[up[:, :, 4].mean(1) > .3]
        if not len(up): continue
        p = up[:, :, [0, 2]]; e, g = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; ok = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) > .01; up = up[ok]
        for poly, tri in zip(sh.make_valid(sh.polygons(p[ok])), up):
            if known.contains(sh.centroid(poly)): continue
            near = wt.query(poly, predicate='dwithin', distance=.6)
            if len(near) and np.abs(wtop[near] - tri[:, 1].min()).min() < 1.2: roofs.append(poly)
    if roofs:
        for g in sh.get_parts(sh.union_all(sh.set_precision(np.array(roofs, object), .01), grid_size=.01).buffer(.02, join_style='mitre')):
            if g.area > 6: B.append(dict(id=None, foot=g, special=False, tris=0, keep=False, top=-1e9))
    if B:
        tree = sh.STRtree([b['foot'] for b in B])
        for k, (name, t) in T.items():
            own[k] = np.full(len(t), -1); q, b = tree.query_nearest(sh.points(t[:, :, [0, 2]].mean(1)), max_distance=.45, all_matches=False); own[k][q] = b
            for i, n in zip(*np.unique(b, return_counts=True)): B[i]['tris'] += int(n); B[i]['special'] |= name in SPECIAL
            w = np.abs(t[:, :, 4]).max(1) < .3; np.maximum.at(tops := np.full(len(B), -1e9), b, np.where(w[q], t[q][:, :, 1].max(1), -1e9))
            for i in np.unique(b): B[i]['top'] = max(B[i]['top'], float(tops[i]))
        for k, (t, high) in trim.items():
            own[k] = np.full(len(t), -1); q, b = tree.query_nearest(sh.points(t[:, :, [0, 2]].mean(1)), max_distance=.7, all_matches=False); own[k][q] = np.where(high[q], b, -1); T[k] = 'trim', t
        H = [[] for _ in B]                 # each building's own roof height, not that of a taller neighbour it touches
        for k, (name, t) in T.items():
            up = (t[:, :, 4].mean(1) > .3) & (own[k] >= 0); q = t[up]; a = np.linalg.norm(np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]), axis=1)
            for i, y, w in zip(own[k][up], q[:, :, 1].mean(1), a): H[i].append((y, w))
        for b, h in zip(B, H):
            if h: h.sort(); c = np.cumsum([w for _, w in h]); b['top'] = float(h[int(np.searchsorted(c, c[-1] / 2))][0])
    return B, own, T
