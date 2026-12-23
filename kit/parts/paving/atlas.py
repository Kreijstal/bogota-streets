"""Bake the Bogotá sidewalk atlas: one albedo and one normal map that hold every sidewalk surface.

U repeats every 3.2 m along the kerb. Each surface is a row; V inside a row runs away from the kerb and
the row's height is one repeat in metres. Rows carry a wrapped gutter so mip levels do not mix surfaces.
Everything is procedural (module sizes: Cartilla de Andenes, standards/registry.json). usage: atlas.py [OUT_DIR]
"""
import math, sys
from pathlib import Path
import numpy as np
from PIL import Image

W, H, U_M, GUT = 1024, 4096, 3.2, 12
# name: (pixels across, metres across)
ROWS = {'concrete': (384, 3.2), 'cracked': (512, 3.2), 'slab': (256, 1.6), 'a25_grey': (360, 1.6), 'band': (96, .4),
        'warning': (96, .4), 'guide': (96, .4), 'a25_clay': (384, 1.6), 'a25_clay_hb': (288, 1.6), 'clay_square': (360, 2.4),
        'redtile': (192, .8), 'checker': (192, .8),
        'a25_buff': (192, .8), 'stripe': (72, .6), 'mixed': (256, 1.6)}
assert sum(p + 2 * GUT for p, _ in ROWS.values()) == H

def layout():
    out, y = {}, 0
    for n, (p, m) in ROWS.items(): out[n] = ((y + GUT) / H, p / H, m); y += p + 2 * GUT
    return out

def noise(rng, shape, metres, scale, slope=1.6):
    """Periodic noise with features near `scale` metres, unit variance."""
    fy = np.fft.fftfreq(shape[0], metres[0] / shape[0])[:, None]; fx = np.fft.fftfreq(shape[1], metres[1] / shape[1])[None]
    f = np.hypot(fx, fy) * scale; g = np.fft.fft2(rng.normal(size=shape)) / (1 + f ** 2) ** slope
    g[0, 0] = 0; n = np.fft.ifft2(g).real; return n / n.std()

def smooth(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def grid(x, y, w, h, bond=0.):
    """Rectangular modules; returns (id_x, id_y, distance to the nearest joint)."""
    j = np.floor(y / h + 1e-9).astype(int); xx = x + (j % 2) * bond * w; i = np.floor(xx / w + 1e-9).astype(int)
    lx, ly = xx - i * w, y - j * h; return i, j, np.minimum.reduce([lx, w - lx, ly, h - ly])

def herringbone(x, y, s):
    i, j = np.floor(x / s + 1e-9).astype(int), np.floor(y / s + 1e-9).astype(int); b = (i - j) % 4; v = b >= 2
    oi, oj = i - (b == 1), j - (b == 2); lx, ly = x - oi * s, y - oj * s
    return oi, oj, np.minimum.reduce([lx, ly, np.where(v, s, 2 * s) - lx, np.where(v, 2 * s, s) - ly])

def bake_row(name, seed):
    px, m = ROWS[name]; shape = (px * 2, W * 2); rng = np.random.default_rng(seed)
    y, x = np.meshgrid((np.arange(shape[0]) + .5) * m / shape[0], (np.arange(shape[1]) + .5) * U_M / shape[1], indexing='ij')
    N = lambda s, k=1.6: noise(rng, shape, (m, U_M), s, k)
    fine, mid, broad = N(.006, 1.), N(.06), N(.5, 2.)
    def tone(i, j, nx, ny, amount): t = rng.normal(0, amount, (ny, nx)); return t[j % ny, i % nx]
    def paver(i, j, edge, nx, ny, color, var, joint=.003, bevel=.007, mortar=(98, 93, 84)):
        f = smooth(edge, joint / 2, joint / 2 + bevel); t = tone(i, j, nx, ny, var)
        c = np.array(color, float) * (1 + t[..., None] + .035 * mid[..., None] + .03 * broad[..., None]) + 4 * fine[..., None]
        c = np.array(mortar) * (1 + .1 * mid[..., None]) * (1 - f[..., None]) + c * f[..., None]
        return c, .005 * f + .0006 * t / max(var, 1e-6) * f + .0002 * fine
    n = lambda w: round(U_M / w); k = lambda h: round(m / h)
    if name in ('concrete', 'cracked'):
        old = name == 'cracked'; i, j, e = grid(x, y, 1.6, 3.2); ex = np.minimum(x % 1.6, 1.6 - x % 1.6)
        base = np.array((146, 140, 134) if old else (158, 153, 147), float); t = tone(i, 0 * j, 2, 1, .045 if old else .02)
        c = base * (1 + t[..., None] + (.075 if old else .04) * broad[..., None] + (.05 if old else .03) * mid[..., None]) + (6 if old else 4.5) * fine[..., None]
        z = .0011 * mid * (1 if old else .4) + .0003 * fine; f = smooth(ex, .003, .011); z = z + .005 * f; c = c * (.5 + .5 * f[..., None]) * (.9 + .1 * smooth(ex, .0, .05))[..., None]
        if old:
            # cracks follow the borders between warped cells of a periodic point set
            pts = rng.uniform(0, 1, (9, 2)) * (U_M, m); w = [N(.35, 3.) * .07 + N(.08, 3.) * .009 for _ in (0, 1)]; wx, wy = x + w[0], y + w[1]; d = []
            for a, b in pts:
                dx = (wx - a + U_M / 2) % U_M - U_M / 2; dy = (wy - b + m / 2) % m - m / 2; d.append(np.hypot(dx, dy))
            d = np.sort(np.array(d), 0); gap = d[1] - d[0]; seen = smooth(N(.7, 2.), -.35, .25); width = .012 + .012 * smooth(broad, .2, 1.6)
            crack = (1 - smooth(gap, width * .35, width)) * seen; c = c * (1 - .62 * crack[..., None]); z = z - .006 * crack
            moss = (1 - smooth(gap, .0, .07)) * seen * smooth(N(.3), .2, 1.4) + (1 - smooth(ex, 0, .07)) * smooth(N(.4), .1, 1.2)
            moss = np.clip(moss, 0, 1)[..., None] * .55; c = c * (1 - moss) + np.array((92, 98, 62)) * moss
            patch = ((x > 1.95) & (x < 2.85) & (y > 1.0) & (y < 1.85)); ed = np.minimum.reduce([abs(x - 1.95), abs(x - 2.85), abs(y - 1.0), abs(y - 1.85)])
            c = np.where(patch[..., None], np.array((133, 131, 126)) * (1 + .05 * mid[..., None]) + 4 * fine[..., None], c); c = c * (.72 + .28 * smooth(np.where(patch, ed, 1), .0, .008))[..., None]
        else:   # broom finish
            z = z + .00025 * np.sin(math.tau * 80 * x / U_M + 1.2 * mid)
    elif name == 'slab':
        i, j, e = grid(x, y, .4, .4); c, z = paver(i, j, e, 8, 4, (130, 126, 121), .07, .004, .006)
    elif name == 'a25_grey':
        i, j, e = grid(x, y, .2, .1, .5); c, z = paver(i, j, e, 16, 16, (143, 142, 136), .06)
    elif name == 'a25_clay':
        i, j, e = grid(x, y, .2, .1, .5); c, z = paver(i, j, e, 16, 16, (158, 114, 99), .09, mortar=(104, 90, 82))
    elif name == 'a25_buff':
        i, j, e = grid(x, y, .2, .1, .5); c, z = paver(i, j, e, 16, 8, (150, 123, 111), .08, mortar=(104, 93, 85))
    elif name == 'stripe':   # painted planter wall: red, blue and white upright stripes, 0.2 m each, worn paint
        i, j, e = grid(x, y, .2, m); c = np.array([(158, 98, 88), (156, 168, 174), (158, 98, 88), (186, 182, 174)], float)[i % 4]
        c = c * (1 + .05 * mid[..., None] + .05 * broad[..., None]) + 4 * fine[..., None]; worn = smooth(N(.05) + .5 * N(.4), .6, 1.9)[..., None] * .75; c = c * (1 - worn) + np.array((134, 128, 120)) * worn; z = .0006 * mid
    elif name == 'a25_clay_hb':
        i, j, e = herringbone(x, y, .1); c, z = paver(i, j, e, 32, 16, (158, 112, 97), .08, mortar=(104, 90, 82))
    elif name == 'mixed':   # Carrera 7: stone slabs 0.4 m wide and 0.4 to 0.6 m long in broken courses; dark blue-grey and buff in equal parts, some mid grey, a few orange
        r = np.random.default_rng(3763); cuts = [np.cumsum([0, *r.permutation([.4, .6, .4, .6, .4, .4, .4])]) + o for o in (0, .2, .1, .3)]; j = np.floor(y / .4).astype(int) % 4; i, e = np.zeros_like(j), np.zeros_like(x)
        for q in range(4):
            u = (x[j == q] - cuts[q][0]) % U_M; b = cuts[q] - cuts[q][0]; k_ = np.clip(np.searchsorted(b, u, 'right') - 1, 0, 6); i[j == q] = k_; e[j == q] = np.minimum(u - b[k_], b[k_ + 1] - u)
        ly = y % .4; e = np.minimum(e, np.minimum(ly, .4 - ly)); kinds = np.array([(98, 98, 103), (170, 153, 122), (122, 118, 113), (168, 130, 94)], float); pick = r.permutation([0] * 11 + [1] * 11 + [2] * 4 + [3] * 2).reshape(4, 7)
        c0, z = paver(i, j, e, 7, 4, (100, 100, 100), .06, .005, .005, (84, 80, 75)); c = c0 * kinds[pick[j, i]] / 100; c = c * (1 - .1 * smooth(N(.02, 1.2), .8, 2.)[..., None]) * (1 - .1 * smooth(N(.4), .3, 1.8)[..., None])
    elif name == 'band':
        i, j, e = grid(x, y, .8, .4); c, z = paver(i, j, e, 4, 1, (124, 124, 121), .04, .004, .006)
    elif name == 'clay_square':
        i, j, e = grid(x, y, .2, .2); c, z = paver(i, j, e, 16, 12, (164, 114, 97), .085, .005, .005, (128, 104, 86))
        conc = (x < .2) | (y < .2); ce = np.minimum(np.where(x < .2, np.minimum(x, .2 - x), 9), np.where(y < .2, np.minimum(y, .2 - y), 9)); f = smooth(ce, 0, .008)
        cc = (np.array((142, 138, 128)) * (1 + .06 * mid[..., None]) + 7 * fine[..., None]) * (.6 + .4 * f[..., None])
        c = np.where(conc[..., None], cc, c); z = np.where(conc, .005 * f + .0004 * fine, z)
    elif name == 'redtile':
        i, j, e = grid(x, y, .2, .2); c, z = paver(i, j, e, 16, 4, (148, 112, 103), .075, .005, .004, (126, 116, 108)); g = smooth(N(.45), -.1, 1.6)[..., None]; c = c * (1 - .2 * g) + np.array((112, 104, 96)) * .2 * g; worn = smooth(N(.09), .9, 2.)[..., None] * .5; c = c * (1 - worn) + np.array((150, 140, 132)) * worn
    elif name == 'checker':   # squares set on the diagonal, 0.28 m side
        a, b = (x + y) / .4, (x - y) / .4; i, j = np.floor(a).astype(int), np.floor(b).astype(int); fa, fb = a - i, b - j
        e = np.minimum.reduce([fa, 1 - fa, fb, 1 - fb]) * .4 / math.sqrt(2); odd = (i + j) % 2 == 1
        c1, z = paver(i % 16, j % 16, e, 16, 16, (154, 104, 93), .07, .004, .004, (134, 124, 115)); c2, _ = paver(i % 16, j % 16, e, 16, 16, (188, 177, 165), .05, .004, .004, (134, 124, 115))
        c = np.where(odd[..., None], c1, c2); g = smooth(N(.4), 0, 1.8)[..., None]; c = c * (1 - .22 * g) + np.array((112, 104, 96)) * .22 * g
    else:
        i, j, e = grid(x, y, .4, .4); c, z = paver(i, j, e, 8, 1, (203, 172, 104), .035, .004, .006)
        if name == 'warning':   # truncated domes on a 66.7 mm grid
            p = .4 / 6; r = np.hypot(x % p - p / 2, y % p - p / 2); d = 1 - smooth(r, .010, .0185)
        else:                   # four guidance bars along the walking direction
            p = .1; d = 1 - smooth(np.abs(y % p - p / 2), .011, .018); d = d * smooth(e, .012, .02)
        z = z + .0045 * d; c = c * (.86 + .16 * d[..., None])
    dirt = smooth(N(.35), .8, 2.6)[..., None]; c = c * (1 - .16 * dirt)
    px2 = U_M / shape[1]; py2 = m / shape[0]
    nx = -(np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * px2); ny = -(np.roll(z, -1, 0) - np.roll(z, 1, 0)) / (2 * py2)
    nv = np.stack([nx, ny, np.ones_like(nx)], -1); nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
    half = lambda a: a.reshape(px, 2, W, 2, 3).mean((1, 3))
    lin = half((np.clip(c, 0, 255) / 255) ** 2.2) ** (1 / 2.2) * 255; nv = half(nv); nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
    return lin, (nv + 1) * 127.5

def bake(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); A, B = np.zeros((H, W, 3)), np.zeros((H, W, 3)); y = 0
    for s, (n, (p, _)) in enumerate(ROWS.items()):
        a, b = bake_row(n, 539307005 + s)
        for dst, src in ((A, a), (B, b)): dst[y:y + p + 2 * GUT] = np.concatenate([src[-GUT:], src, src[:GUT]])
        y += p + 2 * GUT
    Image.fromarray(np.uint8(np.clip(A, 0, 255))).save(out / 'bogota_walks_albedo.jpg', quality=90, subsampling=0)
    Image.fromarray(np.uint8(np.clip(B.round(), 0, 255))).save(out / 'bogota_walks_normal.jpg', quality=90, subsampling=0)

def bake_kerb(out, n=512, m=3.):
    """Plain precast concrete for road.curb, 3 m repeat, no joints (kerb caps use plan coordinates)."""
    rng = np.random.default_rng(1020018); N = lambda s, k=1.6: noise(rng, (n, n), (m, m), s, k)
    c = np.array((158, 155, 147)) * (1 + .05 * N(.5, 2.) + .05 * N(.07) - .10 * smooth(N(.3), .7, 2.4))[..., None] + 5 * N(.008, 1.)[..., None]
    Image.fromarray(np.uint8(np.clip(c, 0, 255))).save(Path(out) / 'bogota_kerb_albedo.jpg', quality=90, subsampling=0)

def save(out, name, c): Image.fromarray(np.uint8(np.clip(c, 0, 255))).save(Path(out) / name, quality=90, subsampling=0)

def cracks(N, x, y, m, rng, count, warp, width, keep):
    """Thin cracks along the borders of warped cells, only where `keep` noise is high. Periodic over m."""
    pts = rng.uniform(0, m, (count, 2)); wx, wy = x + warp * N(.8, 2.6) + .012 * N(.07), y + warp * N(.8, 2.6) + .012 * N(.07)
    d = np.sort(np.array([np.hypot((wx - a + m / 2) % m - m / 2, (wy - b + m / 2) % m - m / 2) for a, b in pts]), 0); return (1 - smooth(d[1] - d[0], width * .4, width)) * smooth(N(1.6, 2.4), keep, keep + .5)

def bake_asphalt(out, n=1024, m=10.):
    """Worn grey asphalt, 10 x 10 m repeat: fine stone, tyre wear, a few thin cracks and two cut-and-filled patches."""
    rng = np.random.default_rng(30190512); N = lambda s, k=1.6: noise(rng, (n, n), (m, m), s, k); y, x = np.meshgrid((np.arange(n) + .5) * m / n, (np.arange(n) + .5) * m / n, indexing='ij')
    t = 1 + .035 * N(1.4, 2.) + .025 * N(.12) - .06 * smooth(N(.6), 1., 2.6); c = np.array((85, 80, 77)) * t[..., None] + 4.5 * N(.012, 1.)[..., None]
    c = c * (1 - .34 * cracks(N, x, y, m, rng, 7, .14, .032, .1))[..., None]
    for a, b, w, h, k in ((6.4, 6.9, 1.4, 2.4, 1.05),):
        q = np.minimum.reduce([x - a, a + w - x, y - b, b + h - y]) + .012 * N(.15); c = np.where((q > 0)[..., None], c * k, c) * (1 - .22 * np.exp(-(q / .018) ** 2))[..., None]
    save(out, 'bogota_asphalt_albedo.jpg', c)

def bake_grass(out):
    """The game's own grass picture in the greener, duller tone measured in the photos."""
    a = np.asarray(Image.open(Path(__file__).resolve().parent / 'textures/source_grass.jpg').convert('RGB'), float); save(out, 'bogota_grass_albedo.jpg', a * (1.13, 1.2, 1.8))

def bake_kerb_worn(out, n=1024, m=3.):
    """Dirty precast kerb, 3 m repeat: grime, tyre rubber, chips that show darker stone."""
    rng = np.random.default_rng(1020019); N = lambda s, k=1.6: noise(rng, (n, n), (m, m), s, k)
    c = np.array((101, 95, 88)) * (1 + .07 * N(.4, 2.) + .05 * N(.06) - .16 * smooth(N(.22), .4, 1.8))[..., None] + 6 * N(.008, 1.)[..., None]
    chip = smooth(N(.05, 2.2), 1.5, 1.8); save(out, 'bogota_kerb_worn_albedo.jpg', c * (1 - .2 * chip)[..., None])

def bake_road(out, n=1024, m=7.):
    """Cast concrete carriageway, 7 x 7 m repeat: 3.5 m slabs with sealed joints, tyre wear, stains and a few cracks."""
    rng = np.random.default_rng(20261223); N = lambda s, k=1.6: noise(rng, (n, n), (m, m), s, k); y, x = np.meshgrid((np.arange(n) + .5) * m / n, (np.arange(n) + .5) * m / n, indexing='ij')
    i, j, e = grid(x, y, 3.5, 3.5); t = np.array([(.03, -.045), (-.03, .02)])[j % 2, i % 2]; mid, fine, broad = N(.08), N(.012, 1.), N(1.2, 2.)
    c = np.array((160, 155, 154)) * (1 + t + .022 * broad + .025 * mid - .05 * smooth(N(.5), .8, 2.6))[..., None] + 5 * fine[..., None]
    lane = np.abs((x % 3.5) - 1.75); c = c * (1 - .055 * np.exp(-((lane - .85) / .28) ** 2))[..., None]
    wob = e + .002 * N(.1); c = c * (.52 + .48 * smooth(wob, .003, .010))[..., None] * (.96 + .04 * smooth(e, .02, .16))[..., None]
    c = c * (1 - .32 * cracks(N, x, y, m, rng, 3, .1, .026, .3))[..., None]
    Image.fromarray(np.uint8(np.clip(c, 0, 255))).save(Path(out) / 'bogota_road_slab_albedo.jpg', quality=90, subsampling=0)

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'textures'; bake(out); bake_kerb(out); bake_road(out); bake_asphalt(out); bake_kerb_worn(out); bake_grass(out)
    sys.exit()
