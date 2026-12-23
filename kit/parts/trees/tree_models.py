"""Tree family: a procedurally painted atlas, low-triangle near models and rendered far cards.
Everything is generated here from fixed seeds; no photograph is used. All meshes are arrays of (n, 3, 11):
position, normal, uv, colour (linear multiplier, also carries baked shade)."""
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

ATLAS = 1024; CELL = 256; FAR_W, FAR_H = 128, 256
LEAF = {'broad': 0, 'ash': 1, 'feather': 2, 'weep': 3, 'needle': 4, 'bloom': 5, 'frond': 6, 'blade': 7}
# 16 slots of 128 x 256 in the lower half of the atlas
KINDS = ('shrub', 'round_s', 'round', 'spread', 'feathery', 'weeping', 'cypress', 'araucaria', 'pine', 'chicala', 'yucca', 'phoenix', 'waxpalm')
SLOT = {k: i for i, k in enumerate(KINDS)}; SLOT.update(bark=13, palmbark=14, pit=15)


def slot_box(i): return (i % 8 * FAR_W, 512 + i // 8 * FAR_H, FAR_W, FAR_H)
def leaf_uv(name, u, v):
    c = LEAF[name]; e = 3
    return ((c % 4) * CELL + e + u * (CELL - 2 * e)) / ATLAS, (c // 4 * CELL + e + v * (CELL - 2 * e)) / ATLAS
def slot_uv(name, u, v):
    x, y, w, h = slot_box(SLOT[name]); return (x + 2 + u * (w - 4)) / ATLAS, (y + 2 + v * (h - 4)) / ATLAS


# ---------------------------------------------------------------- texture
class Sheet:
    """Premultiplied painter at 4x with leaves drawn back to front."""
    S = 4
    def __init__(s, seed): s.im = Image.new('RGBA', (CELL * s.S,) * 2, (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im); s.r = np.random.default_rng(seed)
    def leaf(s, x, y, a, L, W, col, fold=.16, tip=.62):
        t = np.linspace(0, 1, 9); w = W * np.sin(np.pi * t ** tip) ** .9; c, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        mid = np.array([x, y]) + np.outer(t * L, c) + np.outer(np.sin(t * math.pi) * L * .06, n); k = CELL * s.S
        for side, f in ((1, 1 + fold), (-1, 1 - fold)):
            q = np.vstack((mid, (mid + side * w[:, None] * n)[::-1])) * k
            s.d.polygon([tuple(p) for p in q], fill=tuple(int(min(255, v * f)) for v in col) + (255,))
        s.d.line([tuple(p * k) for p in mid], fill=tuple(int(min(255, v * 1.22 + 6)) for v in col) + (255,), width=max(1, int(W * k * .09)))
    def twig(s, pts, w, col): s.d.line([tuple(np.asarray(p) * CELL * s.S) for p in pts], fill=col + (255,), width=max(1, int(w * CELL * s.S)), joint='curve')
    def done(s): return s.im.resize((CELL, CELL), Image.LANCZOS)


def tone(r, base, spread=.16, dark=1.):
    v = dark * (1 + r.uniform(-spread, spread)); return tuple(np.clip(np.array(base) * v * (1 + r.uniform(-.06, .06, 3)), 0, 255))


def paint_leaves():
    out = []
    # broad: glossy oval leaves on short twigs, dense
    s = Sheet(11); r = s.r
    for k in range(560):
        d = 1 - k / 560; rad = .445 * math.sqrt(r.random()); a = r.uniform(0, 2 * math.pi)
        lob = 1 + .10 * math.sin(a * 5 + 1) + .05 * math.sin(a * 11); x, y = .5 + rad * lob * math.cos(a), .5 + rad * lob * math.sin(a)
        s.leaf(x, y, a + r.normal(0, .75), r.uniform(.060, .088), r.uniform(.015, .023), tone(r, (52, 70, 34), .24, .62 + .55 * (1 - d)))
    out.append(s.done())
    # ash: pinnate leaves hanging from a few twigs, more open
    s = Sheet(12); r = s.r
    for k in range(170):
        a = r.uniform(0, 2 * math.pi); rad = .345 * r.random() ** .58; x, y = .5 + rad * math.cos(a), .5 + rad * math.sin(a); g = a + r.normal(0, .8); L = r.uniform(.085, .115); dk = .62 + .5 * k / 170
        c = tone(r, (58, 77, 36), .17, dk); s.twig([(x, y), (x + L * math.cos(g), y + L * math.sin(g))], .003, (92, 92, 52))
        for i in range(5):
            t = .25 + i * .18; px, py = x + L * t * math.cos(g), y + L * t * math.sin(g)
            for sd in (-1, 1): s.leaf(px, py, g + sd * 1.0, .042, .0092, c)
        s.leaf(x + L * math.cos(g), y + L * math.sin(g), g, .042, .0092, c)
    out.append(s.done())
    # feather: fine sickle leaves in loose tufts (acacia, eucalyptus)
    s = Sheet(13); r = s.r
    for k in range(46):
        a = r.uniform(0, 2 * math.pi); rad = .33 * math.sqrt(r.random()); x, y = .5 + rad * math.cos(a), .5 + rad * math.sin(a); dk = .64 + .5 * k / 46
        for i in range(17):
            g = a + r.normal(0, 1.0); s.leaf(x + r.normal(0, .022), y + r.normal(0, .022), g, r.uniform(.07, .135), r.uniform(.0048, .0075), tone(r, (74, 86, 56), .15, dk))
    out.append(s.done())
    # weep: hanging strands, v runs downwards
    s = Sheet(14); r = s.r
    for k in range(40):
        x = .5 + r.uniform(-.42, .42); y0 = r.uniform(.02, .26) + abs(x - .5) * .3; n = int(r.uniform(13, 26)); dk = .62 + .5 * k / 40; px, py = x, y0; sway = r.normal(0, .003)
        for i in range(n):
            q = (px + sway + r.normal(0, .002), py + .029)
            if q[1] > .94: break
            s.twig([(px, py), q], .0035, (104, 104, 62))
            for sd in (-1, 1): s.leaf(*q, math.pi / 2 + sd * r.uniform(.35, .75), r.uniform(.042, .064), .0068, tone(r, (68, 86, 42), .16, dk))
            px, py = q
    out.append(s.done())
    # needle: flat cypress or pine spray, v runs from tip (0) to stem (1)
    s = Sheet(15); r = s.r
    for k in (0, 8, 1, 7, 2, 6, 3, 5, 4):
        g = -math.pi / 2 + (k - 4) * .25 + r.normal(0, .04); L = .84 - .075 * abs(k - 4); b = np.array([.5, .95]); dk = .66 + .07 * (k % 5)
        for i in range(30):
            t = .1 + .9 * i / 29; p = b + L * t * np.array([math.cos(g), math.sin(g)]) + (0, .05 * t * t * abs(k - 4) / 4)
            for sd in (-1, 1):
                for w in (.5, .9): s.leaf(*p, g + sd * w + r.normal(0, .1), (.105 - .055 * t) * r.uniform(.8, 1.2), .0072, tone(r, (60, 71, 49), .16, dk + .25 * t))
    out.append(s.done())
    # bloom: chicala foliage with yellow bells
    s = Sheet(16); r = s.r
    for k in range(330):
        rad = .43 * math.sqrt(r.random()); a = r.uniform(0, 2 * math.pi); x, y = .5 + rad * math.cos(a), .5 + rad * math.sin(a)
        s.leaf(x, y, a + r.normal(0, .8), r.uniform(.055, .085), r.uniform(.010, .016), tone(r, (78, 92, 48), .16, .64 + .45 * k / 330))
        if k > 120 and k % 48 == 0:
            for i in range(13): s.leaf(x + r.normal(0, .020), y + r.normal(0, .020), r.uniform(0, 6.3), .031, .012, tone(r, (226, 178, 34), .1), .08, .8)
    out.append(s.done())
    # frond: one pinnate palm leaf seen from above; u across, v from base (1) to tip (0)
    s = Sheet(17); r = s.r
    for i in range(62):
        t = i / 61; y = .97 - .90 * t; L = .46 * math.sin(math.pi * (.10 + .87 * t)) ** .62
        for sd in (-1, 1): s.leaf(.5, y, -math.pi / 2 + sd * (1.12 - .42 * t) + r.normal(0, .05), L * r.uniform(.92, 1.04), .0092, tone(r, (86, 102, 56), .12, 1 if sd > 0 else .84), .14, .5)
    s.twig([(.5, .99), (.5, .07)], .011, (146, 142, 84)); out.append(s.done())
    # blade: a fan of stiff yucca leaves from the bottom centre
    s = Sheet(18); r = s.r; order = r.permutation(27)
    for j, k in enumerate(order):
        g = -math.pi / 2 + (k - 13) * .118 + r.normal(0, .02); s.leaf(.5, .93, g, min(.86, .46 / max(.2, abs(math.cos(g)))) * r.uniform(.86, 1), .0185, tone(r, (88, 103, 68), .14, .66 + .4 * j / 27), .2, .42)
    out.append(s.done())
    return out


def noise(r, w, h, cells):
    n = np.zeros((h, w)); amp = 1
    for c in cells: n += amp * np.asarray(Image.fromarray(r.random((max(2, int(c[1])), max(2, int(c[0])))).astype(np.float32)).resize((w, h), Image.BICUBIC)); amp *= .6
    return (n - n.mean()) / n.std()


def paint_trunks():
    r = np.random.default_rng(21); out = {}
    n = noise(r, FAR_W, FAR_H, [(9, 5), (26, 14), (60, 40)]); g = np.clip(1 + .17 * n, .45, 1.5)
    out['bark'] = np.clip(np.array([76, 66, 54]) * g[..., None], 0, 255)
    y = np.arange(FAR_H)[:, None]; ring = .80 + .28 * (((y + 3 * np.sin(np.arange(FAR_W)[None] * 2 * math.pi / FAR_W)) % 16) / 16); n = noise(r, FAR_W, FAR_H, [(20, 30), (60, 90)])
    out['palmbark'] = np.clip(np.array([134, 122, 102]) * (ring * (1 + .09 * n))[..., None], 0, 255)
    # pit: top half soil with leaf litter, next quarter concrete, last quarter painted steel
    n = noise(r, FAR_W, 128, [(8, 8), (40, 40), (100, 100)]); soil = np.array([82, 66, 48]) * np.clip(1 + .2 * n, .4, 1.6)[..., None]
    im = Image.fromarray(np.clip(soil, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for _ in range(120):
        x, y = r.integers(0, FAR_W), r.integers(0, 128); a = r.uniform(0, 6.3); d.line([x, y, x + 4 * math.cos(a), y + 4 * math.sin(a)], fill=[(122, 100, 58), (86, 98, 48), (104, 78, 46)][r.integers(3)], width=2)
    conc = np.array([128, 124, 117]) * np.clip(1 + .06 * noise(r, FAR_W, 64, [(20, 10), (90, 50)]), .7, 1.2)[..., None]; steel = np.array([120, 126, 130]) * np.clip(1 + .04 * noise(r, FAR_W, 64, [(20, 10), (90, 50)]), .7, 1.2)[..., None]
    out['pit'] = np.vstack((np.asarray(im, float), conc, steel)); return out


def linear(c): c = np.asarray(c, float) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055) * 255


def bleed(rgba):
    """Spread leaf colour into transparent texels so filtering never adds a dark rim."""
    a = rgba[..., 3:] / 255; rgb = rgba[..., :3] * (a > .5); w = (a > .5).astype(float); base = rgb.sum((0, 1)) / max(1, w.sum()); acc, tot = rgb.copy(), w.copy()
    for k in (1, 2, 4, 8, 16):
        f = lambda x: uniform_filter(x, (2 * k + 1, 2 * k + 1, 1), mode='constant')
        b, t = f(rgb), f(w); fill = (tot < .01) & (t > .004); acc = np.where(fill, b / np.maximum(t, 1e-6), acc); tot = np.where(fill, 1, tot)
    acc = np.where(tot < .01, base, acc); return np.dstack((np.where(a > .5, rgba[..., :3], acc), rgba[..., 3]))


# ---------------------------------------------------------------- meshes
class Mesh:
    def __init__(s): s.t = []
    def tri(s, p, n, uv, c): s.t.append(np.column_stack((p, n, uv, np.broadcast_to(c, (3, 3)))))
    def quad(s, p, n, uv, c):
        n = np.broadcast_to(n, (4, 3)); c = np.broadcast_to(c, (4, 3))
        for i in ((0, 1, 2), (0, 2, 3)): i = list(i); s.tri(np.asarray(p)[i], n[i], np.asarray(uv)[i], c[i])
    def array(s): return np.array(s.t)


def unit(v): v = np.asarray(v, float); return v / max(1e-9, np.linalg.norm(v))
def frame(d):
    d = unit(d); a = unit(np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))); return a, np.cross(d, a)


def limb(m, pts, radii, sides, bark='bark', vscale=.35, shade=(1, 1)):
    """Closed-sided tapered tube along pts, outward winding, smooth normals."""
    pts = np.asarray(pts, float); rings = []; v = 0
    a, b = frame(pts[1] - pts[0])
    for i, p in enumerate(pts):
        d = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); a = unit(a - d * (a @ d)); b = np.cross(d, a)
        if i: v += np.linalg.norm(p - pts[i - 1]) * vscale
        w = [math.cos(2 * math.pi * k / sides) * a + math.sin(2 * math.pi * k / sides) * b for k in range(sides + 1)]
        rings.append(([p + radii[i] * q for q in w], w, v, shade[0] + (shade[1] - shade[0]) * i / (len(pts) - 1)))
    for (p0, n0, v0, c0), (p1, n1, v1, c1) in zip(rings, rings[1:]):
        for k in range(sides):
            # keep each strip inside the atlas slot
            lo, hi = v0 % 1, min(1, v0 % 1 + (v1 - v0)); u0, u1 = k / sides, (k + 1) / sides
            m.quad([p0[k], p0[k + 1], p1[k + 1], p1[k]], [n0[k], n0[k + 1], n1[k + 1], n1[k]], [slot_uv(bark, u0, 1 - lo), slot_uv(bark, u1, 1 - lo), slot_uv(bark, u1, 1 - hi), slot_uv(bark, u0, 1 - hi)], [[c0] * 3, [c0] * 3, [c1] * 3, [c1] * 3])


def card(m, leaf, c, right, up, normal, shade, bulge=0.):
    """One leaf card. The runtime draws both faces and keeps the crown normal on each."""
    c, right, up = (np.asarray(v, float) for v in (c, right, up)); f = unit(np.cross(right, up)); f = f if f @ normal >= 0 else -f
    P = [c - right - up, c + right - up, c + right + up, c - right + up]; UV = [leaf_uv(leaf, *q) for q in ((0, 1), (1, 1), (1, 0), (0, 0))]
    if f @ np.cross(right, up) < 0: P = [P[i] for i in (1, 0, 3, 2)]; UV = [UV[i] for i in (1, 0, 3, 2)]
    N = [unit(normal * 1.1 + unit(p - c) * .55) for p in P]
    if not bulge: m.quad(P, N, UV, shade); return
    q = c + f * bulge; uv = tuple(np.mean(UV, 0))
    for i in range(4): j = (i + 1) % 4; m.tri([P[i], P[j], q], [N[i], N[j], unit(normal)], [UV[i], UV[j], uv], np.asarray(shade) * np.array([[1], [1], [1.05]]))


def crown(m, r, leaf, centre, radii, cards, size, *, inner=.45, low=-.75, droop=0., bulge=.28, squash=1., roots=()):
    """Spread cards evenly over an ellipsoid with a Fibonacci sequence, then jitter and shade by depth."""
    centre, radii = np.asarray(centre, float), np.asarray(radii, float); ga = math.pi * (3 - math.sqrt(5)); ph = r.uniform(0, 6.3)
    for k in range(cards):
        y = 1 - (1 - low) * (k + .5) / cards; w = math.sqrt(max(0, 1 - y * y)); a = ph + k * ga + r.normal(0, .12); d = np.array([w * math.cos(a), y, w * math.sin(a)])
        deep = 1 if k % 4 else inner; s = size * r.uniform(.84, 1.16) * (1.05 if deep == 1 else 1.2); reach = deep * r.uniform(.86, 1.04)
        p = centre + d * np.maximum(radii * .18, radii - s * .62) * reach; face = unit(d + r.normal(0, .34, 3) + (0, .12, 0)); u, v = frame(face); t = r.uniform(0, 6.3)
        rt, up = math.cos(t) * u + math.sin(t) * v, -math.sin(t) * u + math.cos(t) * v
        if droop: up = np.array([0, 1, 0]); rt = unit(np.cross(up, (d[0], 0, d[2]) if w > .1 else (1, 0, 0))); p = p - (0, s * droop, 0)
        light = (.44 + .46 * (y + 1) / 2 + .12 * r.random()) * (1 if deep == 1 else .74) * 1.12
        card(m, leaf, p, rt * s, up * s * squash, unit(d + (0, .35, 0)), (light, light, light * r.uniform(.92, 1.03)), bulge * s)


def trunk(m, r, h, rad, fork, tips, sides=6, lean=.02, boughs=3):
    """Main stem to the fork, then limbs that bend outwards into the crown."""
    top = np.array([r.normal(0, lean) * h, fork, r.normal(0, lean) * h]); mid = top * .5 + (r.normal(0, lean) * h * .5, 0, r.normal(0, lean) * h * .5)
    limb(m, [(0, -.25, 0), (0, .12, 0), mid, top], [rad * 1.5, rad * 1.08, rad * .9, rad * .74], sides, shade=(.8, .9))
    for i, tip in enumerate(tips):
        tip = np.asarray(tip, float); knee = top + (tip - top) * .45 + (0, -.10 * np.linalg.norm(tip[[0, 2]]) * boughs / 3 + .02 * h, 0)
        limb(m, [top - (0, rad * .6, 0), knee, tip], [rad * .56, rad * .36, rad * .12], 4 if i < 3 else 3, shade=(.86, .62))


def tips(r, n, y, rad, dy=.0): a0 = r.uniform(0, 6.3); return [(rad * math.cos(a0 + 2 * math.pi * i / n + r.normal(0, .16)), y + dy * (i % 2) + r.normal(0, .1), rad * math.sin(a0 + 2 * math.pi * i / n + r.normal(0, .16))) for i in range(n)]


def near_model(kind):
    """Nominal metres. Returns triangles, nominal height, nominal crown radius and the height where the crown begins."""
    m, r = Mesh(), np.random.default_rng(100 + SLOT[kind])
    if kind == 'shrub':
        H, R, base = 2., 1.05, .1
        for t in tips(r, 3, 1.1, .45): limb(m, [(t[0] * .15, -.12, t[2] * .15), t], [.045, .02], 3, shade=(.8, .6))
        crown(m, r, 'broad', (0, 1.04, 0), (1.08, .98, 1.08), 15, .58, low=-.8, bulge=.3)
    elif kind == 'round_s':
        H, R, base = 4.2, 1.5, 1.45; trunk(m, r, H, .075, 1.45, tips(r, 3, 2.6, .7), 5); 
        for i, (x, z, y, q) in enumerate(((.55, .2, 2.5, .95), (-.5, .45, 2.75, .9), (-.05, -.6, 2.35, .9), (.05, .05, 3.4, .95))): crown(m, r, 'broad', (x, y, z), (q, q * .85, q), 6, .66, low=-.7, inner=.75)
    elif kind == 'round':
        H, R, base = 9.5, 3.7, 2.6; trunk(m, r, H, .21, 2.7, tips(r, 5, 5.6, 1.9, .8)); 
        for i in range(5):
            a = 2 * math.pi * i / 5 + r.normal(0, .2); q = r.uniform(1.75, 2.15); crown(m, r, 'broad', (math.cos(a) * q, 4.55 + r.uniform(-.7, .9), math.sin(a) * q), (1.85, 2.0, 1.85), 7, 1.25, low=-.9, inner=.75)
        crown(m, r, 'broad', (.2, 7.5, -.1), (2.4, 1.95, 2.4), 12, 1.3, low=-.35, inner=.7)
    elif kind == 'spread':
        H, R, base = 13., 4.8, 4.2; T = tips(r, 5, 8.2, 2.7, 1.2); trunk(m, r, H, .27, 4.4, T)
        for i, t in enumerate(T): crown(m, r, 'ash', (t[0] * 1.02, t[1] - .75 + .5 * (i % 2), t[2] * 1.02), (2.4, 2.75, 2.4), 7, 1.7, low=-.92, inner=.75)
        crown(m, r, 'ash', (0, 10.4, 0), (2.9, 2.6, 2.9), 12, 1.65, low=-.2, inner=.6)
    elif kind == 'feathery':
        H, R, base = 13., 3.9, 4.5; T = [(1.7, 7.0, .5), (-1.5, 8.6, 1.0), (.4, 10.2, -1.6), (-.6, 6.6, -1.8), (.3, 11.3, .4)]; trunk(m, r, H, .21, 4.4, T, lean=.025)
        for t, q in zip(T, (2.05, 2.0, 1.9, 1.8, 1.75)): crown(m, r, 'feather', (t[0] * 1.15, t[1], t[2] * 1.15), (q, q * .74, q), 8, 1.35, low=-.55, inner=.6)
    elif kind == 'weeping':
        H, R, base = 6.5, 2.8, 1.9; trunk(m, r, H, .16, 2.2, tips(r, 5, 4.6, 1.5, .5)); crown(m, r, 'broad', (0, 4.75, 0), (1.9, 1.6, 1.9), 9, 1.05, low=.1)
        for k in range(20):
            a = 2 * math.pi * k / 20 + r.normal(0, .12); q = (2.15, 1.45)[k % 2]; o = np.array([math.cos(a), 0, math.sin(a)]); s = r.uniform(.95, 1.2); l = r.uniform(.70, .92) + .1 * (k % 2)
            card(m, 'weep', o * q + (0, 3.75 + .55 * (k % 2), 0), np.cross((0, 1, 0), o) * s * .8, unit((o[0] * -.16, 1, o[2] * -.16)) * s * 1.25, unit(o + (0, .35, 0)), [l] * 3)
    elif kind == 'cypress':
        H, R, base = 11., 2.0, .7; limb(m, [(0, -.25, 0), (0, 2.5, 0), (0, 9.5, 0)], [.24, .17, .05], 5, shade=(.75, .5))
        for i in range(9):
            t = i / 8; y = 1.5 + 8.5 * t; q = 1.55 * (1 - t) ** .7 + .25; n = 6 if i < 4 else (5 if i < 7 else 3)
            for k in range(n):
                a = 2 * math.pi * (k + .5 * (i % 2)) / n + r.normal(0, .16); o = np.array([math.cos(a), 0, math.sin(a)]); s = (1.28 - .52 * t) * r.uniform(.9, 1.12); l = .60 + .32 * t + r.uniform(-.07, .08)
                card(m, 'needle', o * q * .60 + (0, y + r.normal(0, .15), 0), np.cross((0, 1, 0), o) * s * .86, unit((o[0] * .30, 1, o[2] * .30)) * s * 1.18, unit(o + (0, .3, 0)), [l] * 3, .18 * s)
    elif kind == 'araucaria':
        H, R, base = 10., 2.2, 1.6; limb(m, [(0, -.25, 0), (0, 3, 0), (0, 9.8, 0)], [.19, .14, .03], 6, shade=(.85, .7))
        for i in range(9):
            t = i / 8; y = 1.9 + 7.7 * t; q = 2.15 * (1 - t) ** .8 + .25; n = 6 if i < 6 else 4
            for k in range(n):
                a = 2 * math.pi * (k + .5 * (i % 2)) / n + r.normal(0, .06); o = np.array([math.cos(a), .16, math.sin(a)]); side = np.cross((0, 1, 0), o); l = .72 + .28 * t
                
                roll = (.62, -.62)[k % 2] + r.normal(0, .08); nrm = unit(np.cross(side, o)); side2 = side * math.cos(roll) + (nrm if nrm[1] > 0 else -nrm) * math.sin(roll)
                card(m, 'needle', o * q * .52 + (0, y - .05 * q, 0), side2 * max(.42, q * .36), unit(o) * q * .52, unit(np.array([o[0] * .5, 1, o[2] * .5])), [l] * 3)
    elif kind == 'pine':
        H, R, base = 13., 3.3, 3.6; limb(m, [(0, -.25, 0), (.1, 4, 0), (.05, 8.5, .1), (0, 12, 0)], [.30, .22, .13, .04], 6, shade=(.85, .55)); g = 0
        for i in range(8):
            y = 4.4 + i * 1.05; g += 2.4; q = 2.35 * (1 - i / 8) ** .55; o = np.array([math.cos(g) * q, y + .5, math.sin(g) * q])
            if i < 6: limb(m, [(.05, y, 0), o], [.075, .03], 3, shade=(.6, .5))
            crown(m, r, 'needle', o * (.86, 1, .86), (1.65, .95, 1.65), 5, 1.12, low=-.35, inner=.8, bulge=.22)
        crown(m, r, 'needle', (0, 12.1, 0), (1.0, 1.0, 1.0), 4, .92, low=-.1)
    elif kind == 'chicala':
        H, R, base = 4.5, 1.75, 1.2
        for t in tips(r, 4, 2.9, .85, .4): limb(m, [(t[0] * .1, -.15, t[2] * .1), (t[0] * .35, 1.3, t[2] * .35), t], [.06, .045, .015], 4, shade=(.9, .65))
        crown(m, r, 'bloom', (0, 2.95, 0), (1.8, 1.55, 1.8), 24, .80, low=-.8)
    elif kind == 'yucca':
        H, R, base = 4., 1.35, .8
        for i, (x, z, y) in enumerate(((.12, .05, 3.25), (-.62, .28, 2.45), (.42, -.58, 1.75))):
            limb(m, [(x * .15, -.15, z * .15), (x * .7, y * .5, z * .7), (x, y, z)], [.13 - .02 * i, .085, .075], 5, 'palmbark', shade=(.85, .8)); q = (.82, .76, .70)[i]
            for lev, (n, el, l) in enumerate(((5, -.12, .68), (5, .55, .92), (2, 1.25, 1.02))):
                for k in range(n):
                    a = 2 * math.pi * (k + .5 * lev) / n + i; o = np.array([math.cos(a) * math.cos(el), math.sin(el), math.sin(a) * math.cos(el)]); side = np.array([-math.sin(a), 0, math.cos(a)])
                    card(m, 'blade', np.array([x, y, z]) + o * q * .44, side * q * .52, o * q * .5, unit(np.array([o[0], .8, o[2]])), [l] * 3)
    else:
        if kind == 'phoenix': H, R, base, stem, n, L, rad = 5.2, 3.0, 1.9, 2.5, 26, 3.1, .30
        else: H, R, base, stem, n, L, rad = 11., 2.6, 7.7, 9.0, 16, 2.8, .16
        limb(m, [(0, -.25, 0), (0, stem * .5, 0), (0, stem, 0)], [rad * 1.12, rad * .92, rad], 7, 'palmbark', vscale=.30 if kind == 'phoenix' else .11, shade=(.85, .95))
        for k in range(n):
            a = k * 2.39996 + r.normal(0, .05); t = k / (n - 1); el = 1.18 - 1.50 * t; o = np.array([math.cos(a), 0, math.sin(a)]); side = np.array([-o[2], 0, o[0]]); q = L * (.84 + .16 * math.sin(math.pi * t)); l = 1.02 - .34 * t
            p = np.array([0, stem - .05, 0]) + o * rad * .5; ang = el; P = [p]; W = [.62, .80, .66]
            for i in range(2): P.append(P[-1] + q * (.52, .48)[i] * (o * math.cos(ang) + np.array([0, math.sin(ang), 0]))); ang -= .85 + .2 * t
            for i in range(2):
                # a shallow V section would double the triangles; the texture shades the two halves instead
                d = unit(P[i + 1] - P[i]); nn = unit(np.cross(side, d)); nn = nn if nn[1] > 0 else -nn; nn = unit(nn + (0, .4, 0)); w0, w1 = W[i] * q * .24, W[i + 1] * q * .24
                pp = [P[i] - side * w0, P[i] + side * w0, P[i + 1] + side * w1, P[i + 1] - side * w1]; v0, v1 = 1 - i * .5, .5 - i * .5; uv = [leaf_uv('frond', .5 - .5, v0), leaf_uv('frond', 1, v0), leaf_uv('frond', 1, v1), leaf_uv('frond', 0, v1)]
                if np.cross(pp[1] - pp[0], pp[2] - pp[0]) @ nn < 0: pp = [pp[j] for j in (1, 0, 3, 2)]; uv = [uv[j] for j in (1, 0, 3, 2)]
                m.quad(pp, nn, uv, [l * (.9 + .1 * i)] * 3)
    a = m.array(); return a, float(a[..., 1].max()), float(np.percentile(np.hypot(a[..., 0], a[..., 2]), 96)), base


def pit_model(guard):
    """1.3 m square opening in the paving: concrete frame flush with the slab, soil, and optionally two steel hoops."""
    m = Mesh(); o, i, y, s = .72, .58, .06, .0; c = [(-1, -1), (-1, 1), (1, 1), (1, -1)]
    def uv(lo, hi, p): return slot_uv('pit', .04 + .92 * p[0], lo + (hi - lo) * p[1])
    for k in range(4):
        a, b = np.array(c[k], float), np.array(c[(k + 1) % 4], float); P = lambda q, r, h: (q[0] * r, h, q[1] * r); n = unit(np.array([a[0] + b[0], 0, a[1] + b[1]])); Q = [(0, 1), (1, 1), (1, 0), (0, 0)]; con = [uv(.53, .72, q) for q in Q]
        m.quad([P(a, o, y), P(b, o, y), P(b, i, y), P(a, i, y)], (0, 1, 0), con, [1.] * 3); m.quad([P(a, o, -.16), P(b, o, -.16), P(b, o, y), P(a, o, y)], n, con, [.85] * 3); m.quad([P(b, i, s), P(a, i, s), P(a, i, y), P(b, i, y)], -n, con, [.7] * 3)
    m.quad([(q[0] * i, s, q[1] * i) for q in c], (0, 1, 0), [uv(.02, .48, q) for q in ((0, 0), (0, 1), (1, 1), (1, 0))], [1.] * 3)
    if guard:
        for z in (-.66, .66):
            pts = [(-.42, -.1, z), (-.42, .52, z), (-.25, .70, z), (.25, .70, z), (.42, .52, z), (.42, -.1, z)]; k0 = len(m.t); limb(m, pts, [.026] * 6, 4, 'pit')
            for t in m.t[k0:]: t[:, 6:8] = slot_uv('pit', .5, .9)
    return m.array()


# ---------------------------------------------------------------- far cards and overdraw
SUN = np.array([.45, .75, .48]) / np.linalg.norm([.45, .75, .48])
def raster(tris, atlas, box, w, h, view=0., lit=False, unsorted=False):
    """Orthographic side view. Returns linear rgb, coverage, and shaded layers per pixel before depth sorting."""
    c, s = math.cos(view), math.sin(view); P = tris[:, :, :3] @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); x0, y0, x1, y1 = box
    X = (P[:, :, 0] - x0) / (x1 - x0) * w; Y = (y1 - P[:, :, 1]) / (y1 - y0) * h; D = P[:, :, 2]; Z = np.full((h, w), -1e9); C = np.zeros((h, w, 3)); A = np.zeros((h, w)); layers = np.zeros((h, w)); touched = np.zeros((h, w)); size = atlas.shape[0]
    order = np.arange(len(tris)) if unsorted else np.argsort(-D.mean(1))   # nearest first: what a depth-sorted draw would shade
    for i in order:
        x, y = X[i], Y[i]; ax, bx = int(max(0, math.floor(x.min()))), int(min(w, math.ceil(x.max()) + 1)); ay, by = int(max(0, math.floor(y.min()))), int(min(h, math.ceil(y.max()) + 1)); den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if ax >= bx or ay >= by or abs(den) < 1e-9: continue
        gx, gy = np.meshgrid(np.arange(ax, bx) + .5, np.arange(ay, by) + .5); l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den; l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den; L = np.stack((l0, l1, 1 - l0 - l1), 2); ok = (L >= 0).all(2)
        z = L @ D[i]; T = L @ tris[i]; px = atlas[np.clip((T[..., 7] * size).astype(int), 0, size - 1), np.clip((T[..., 6] * size).astype(int), 0, size - 1)]; sl = np.s_[ay:by, ax:bx]
        early = ok & (z > Z[sl]); touched[sl] += early; hit = early & (px[..., 3] > .5); layers[sl] += hit; rgb = px[..., :3] * T[..., 8:11]
        if lit: n = T[..., 3:6]; n = n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True)) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); rgb = rgb * (.55 + .25 * n[..., 1:2] + .85 * np.clip(n @ SUN, 0, 1)[..., None])
        Z[sl] = np.where(hit, z, Z[sl]); C[sl] = np.where(hit[..., None], rgb, C[sl]); A[sl] = np.where(hit, 1, A[sl])
    return C, A, layers, touched


def far_box(H, R): return (-R * 1.12, -.02 * H, R * 1.12, H * 1.04)


def build():
    """Paint the atlas, build all near models, then render each far card from its own near model."""
    img = np.zeros((ATLAS, ATLAS, 4)); 
    for i, im in enumerate(paint_leaves()): y, x = i // 4 * CELL, i % 4 * CELL; img[y:y + CELL, x:x + CELL] = bleed(np.asarray(im, float))
    for k, a in paint_trunks().items(): x, y, w, h = slot_box(SLOT[k]); img[y:y + h, x:x + w, :3] = a; img[y:y + h, x:x + w, 3] = 255
    lin = np.dstack((linear(img[..., :3]), img[..., 3] / 255)); models = {k: near_model(k) for k in KINDS}
    for k, (t, H, R, _) in models.items():
        n = 4; C, A, _, _ = raster(t, lin, far_box(H, R), FAR_W * n, FAR_H * n, .4); C = (C * A[..., None]).reshape(FAR_H, n, FAR_W, n, 3).mean((1, 3)); A = A.reshape(FAR_H, n, FAR_W, n).mean((1, 3)); x, y, w, h = slot_box(SLOT[k])
        c = bleed(np.dstack((srgb(C / np.maximum(A, 1e-3)[..., None]), np.clip(A * 1.25, 0, 1) * 255))); c[[0, 1, -1]] = c[[2, 2, -2]]; c[[0, 1], :, 3] = 0; c[:, [0, 1, -2, -1], 3] = 0; img[y:y + h, x:x + w] = c
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), models
