"""Keep doors and shopfronts on the ground floor. usage: facade_rows.py GAME_ASSETS TILE...
Wall textures hold eight 3.2 m storeys. Row 0 is shops and doors; the house texture also has doors in rows 2, 4 and 6.
Texture V must fall as a wall rises (images load unflipped); the first building generator had it rising, so those walls were upside down.
Walls taller than the texture, and houses above their second storey, used to repeat those rows high up."""
import sys, json, collections
sys.dont_write_bytecode = True
sys.path.insert(0, '/opt/bogota/project/src/tools/corridor')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from intersection_surfaces import compact_views, mesh_arrays
from lane_finish import append_geometry
from pack_tiles import add_accessor, write_glb
from roadside_fixtures import read_glb
H = 3.2

def target(name, row):
    """Texture row to show for a storey; row 0 and the buried skirt stay as they are."""
    if row < 1: return row
    if name == 'building.house': return (row - 1) % 8 + 1 if row % 2 else (row + 1 - 1) % 8 + 1
    return (row - 1) % 7 + 1

def cut(poly, v, above):
    """Clip a polygon at texture height v. Edges are interpolated in one fixed direction so neighbours meet exactly."""
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        ina, inb = (a[7] >= v, b[7] >= v) if above else (a[7] <= v, b[7] <= v)
        if ina: out.append(a)
        if (a[7] < v) != (b[7] < v) and a[7] != v and b[7] != v:
            lo, hi = (a, b) if tuple(a) < tuple(b) else (b, a); p = lo + (hi - lo) * ((v - lo[7]) / (hi[7] - lo[7])); p[7] = v; out.append(p)
    return out

def remap(name, tri):
    """(n,3,8) wall triangles -> triangles whose storeys use allowed rows, and how many were changed."""
    tri = tri.copy(); dy = tri[:, :, 1] - tri[:, :1, 1]; k = np.abs(dy).argmax(1); i = np.arange(len(tri)); wall = np.abs(tri[:, :, 4]).max(1) < .3
    rises = wall & (np.abs(dy[i, k]) > .02) & ((tri[i, k, 7] - tri[i, 0, 7]) * dy[i, k] > 0)
    tri[~rises, :, 7] *= -1                       # column 7 is now height above the street for every wall
    e = 1e-3; lo = np.floor(tri[:, :, 7].min(1) / H + e).astype(int); hi = np.ceil(tri[:, :, 7].max(1) / H - e).astype(int) - 1
    top = max(int(hi.max(initial=0)), 0) + 1; shift = np.array([target(name, r) - r for r in range(top + 1)])
    need = np.array([u and h >= 1 and shift[max(l, 0):h + 1].any() for l, h, u in zip(lo, hi, wall)], bool)
    new = []
    for t, l, h in zip(tri[need], lo[need], hi[need]):
        l = max(int(l), 0); rows = [(l, l)]
        for r in range(l + 1, int(h) + 1):
            rows[-1:] = [(rows[-1][0], r)] if shift[r] == shift[r - 1] else [rows[-1], (r, r)]
        for i, (a, b) in enumerate(rows):
            p = list(t)
            if i: p = cut(p, a * H, True)
            if i < len(rows) - 1 and p: p = cut(p, (b + 1) * H, False)
            if len(p) < 3: continue
            p = np.array(p); p[:, 7] += shift[a] * H
            new += [p[[0, k, k + 1]] for k in range(1, len(p) - 1)]
    keep = tri[~need]
    if new:
        new = np.array(new); area = np.linalg.norm(np.cross(new[:, 1, :3] - new[:, 0, :3], new[:, 2, :3] - new[:, 0, :3]), axis=1); new = new[area > 1e-5]
    out = np.concatenate((keep, new)) if len(new) else keep; out[:, :, 7] *= -1
    return out, int((need | rises).sum()), int(rises.sum())

def run(job):
    assets, tile = job; path = Path(assets) / f'corridor/{tile}.glb.gz'; doc, raw = read_glb(path); data = bytearray(raw); changed = flipped = before = after = 0
    for n in doc['nodes']:
        if 'mesh' not in n: continue
        s, o = np.asarray(n.get('scale', [1, 1, 1]), float), np.asarray(n.get('translation', [0, 0, 0]), float)
        for p in doc['meshes'][n['mesh']]['primitives']:
            name = doc['materials'][p['material']]['name']
            if name not in ('building.house', 'building.brick', 'building.concrete', 'building.university') or 'COLOR_0' in p['attributes']: continue
            v, ix = mesh_arrays(doc, raw, p, s, o); tri = v[ix]; out, k, f = remap(name, tri); flipped += f
            if not k: continue
            a = lambda t: np.linalg.norm(np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]), axis=1).sum() / 2
            assert abs(a(tri) - a(out)) < max(.5, 1e-4 * a(tri)), (tile, name, a(tri), a(out))
            append_geometry(doc, data, p, out.reshape(-1, 8), o, s, add_accessor); changed += k; before += len(tri); after += len(out)
    if changed: write_glb(path, doc, compact_views(doc, data))
    return tile, changed, after - before, flipped

def safe(j):
    try: return run(j)
    except Exception as e: return j[1], 'FAILED', f'{type(e).__name__}: {e}'

if __name__ == '__main__':
    assert [target('building.house', r) for r in range(12)] == [0, 1, 3, 3, 5, 5, 7, 7, 1, 1, 3, 3], [target('building.house', r) for r in range(12)]
    assert [target('building.brick', r) for r in range(17)] == [0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2]
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(safe, [(sys.argv[1], t) for t in sys.argv[2:]]))
    bad = [r for r in R if r[1] == 'FAILED']; print(len(R), 'tiles; walls changed', sum(r[1] for r in R if r not in bad), 'of them upside down', sum(r[3] for r in R if r not in bad), 'triangles added', sum(r[2] for r in R if r not in bad), 'failed', bad[:5]); sys.exit(bool(bad))
