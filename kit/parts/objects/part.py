"""Street objects of Bogotá: litter bins, waste containers, benches, hydrants, bollards, hoops, covers, drains,
bus shelters, SITP posts, cabinets and planters. All of them share one material and one texture (one draw per tile).

    KINDS[kind](paint, (x, z), ground, yaw=0, seed=0, far=False)

paint needs only `.parts` (material -> list of triangle arrays, 3 x [x y z nx ny nz u v]), as regulatory_signage.Paint.
ground is the height of the surface the object stands on. Local +z is the front: at yaw 0 it faces world +Z, positive yaw
turns it towards +X. Kerbside objects expect the front to face the road. solids(kind, ...) gives the collision boxes.
demo: part.py ASSETS_DIR TILE...
"""
import collections, itertools, json, math, sys, zlib
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; R = Path('/opt/bogota/project')
sys.path[:0] = [str(HERE), str(R / 'src/tools/corridor'), str(R / 'src/prep/corridor')]
import numpy as np
from atlas import uv as cell_uv
MAT, MARK = 'street.objects', 'streetObjects'
UV = {}

class Kit:
    """Local frame plus a few outward-facing primitives, all textured from the atlas."""
    def __init__(self, paint, at, ground, yaw=0., far=False):
        self.out = paint.parts[MAT]; self.o = np.array([at[0], ground, at[1]], float); c, s = math.cos(yaw), math.sin(yaw)
        self.m = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); self.far = far      # rows are the images of local x, y, z

    def tris(self, p, uv, region, n=None):
        """p: (k,3,3) local corners, counter-clockwise from outside. uv: (k,3,2) in 0..1 of the region, v down."""
        p, uv = np.asarray(p, float).reshape(-1, 3, 3), np.asarray(uv, float).reshape(-1, 3, 2)
        f = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); L = np.linalg.norm(f, axis=1); ok = L > 1e-9
        if n is None: n = np.repeat((f / np.maximum(L, 1e-12)[:, None])[:, None], 3, 1)
        a, b, c, d = UV.setdefault(region, cell_uv(region)); t = np.array([a, b]) + np.clip(uv, 0, 1) * [c - a, d - b]
        self.out.append(np.concatenate([p @ self.m + self.o, np.asarray(n, float).reshape(-1, 3, 3) @ self.m, t], 2)[ok])

    def quad(self, a, b, c, d, region, uv=((0, 1), (1, 1), (1, 0), (0, 0))):
        """a b c d counter-clockwise from outside, starting bottom left."""
        self.tris([[a, b, c], [a, c, d]], [[uv[0], uv[1], uv[2]], [uv[0], uv[2], uv[3]]], region)

    def prism(self, lo, hi, region, faces=None, bottom=False, top=True):
        """Eight-corner solid. lo, hi: rings of 4 points going (-x+z) (+x+z) (+x-z) (-x-z). faces: region per side."""
        faces = faces or {}
        for i in range(4):
            j = (i + 1) % 4; self.quad(lo[i], lo[j], hi[j], hi[i], faces.get('front right back left'.split()[i], region))
        if top: self.quad(*hi, faces.get('top', region))
        if bottom: self.quad(lo[3], lo[2], lo[1], lo[0], faces.get('bottom', region))

    def box(self, c, size, region, taper=(1, 1), **k):
        (x, y, z), (w, h, d) = c, size
        ring = lambda y, a, b: [(x - a, y, z + b), (x + a, y, z + b), (x + a, y, z - b), (x - a, y, z - b)]
        self.prism(ring(y, w / 2, d / 2), ring(y + h, w / 2 * taper[0], d / 2 * taper[1]), region, **k)

    def loft(self, rings, region, vs=None, cap=None, sides_u=1, flat=False):
        """Skin through rings (k,n,3), each counter-clockwise from above. Ends are open unless cap names a region."""
        r = np.asarray(rings, float); k, n = r.shape[:2]; vs = np.linspace(1, 0, k) if vs is None else np.asarray(vs, float)
        du = np.roll(r, -1, 1) - np.roll(r, 1, 1)
        for i in range(k - 1):
            a, b = r[i], r[i + 1]; j = np.roll(np.arange(n), -1); u = np.arange(n) / n * sides_u % 1; w = u + sides_u / n
            p = np.stack([a, a[j], b[j], b], 1); t = np.stack([np.column_stack([u, np.full(n, vs[i])]), np.column_stack([w, np.full(n, vs[i])]), np.column_stack([w, np.full(n, vs[i + 1])]), np.column_stack([u, np.full(n, vs[i + 1])])], 1)
            q = None
            if not flat:
                up = b - a; na, nb = np.cross(du[i] if np.abs(du[i]).max() > 1e-6 else du[i + 1], up), np.cross(du[i + 1] if np.abs(du[i + 1]).max() > 1e-6 else du[i], up)
                na, nb = (v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None] for v in (na, nb)); q = np.stack([na, na[j], nb[j], nb], 1)
            for s in ((0, 1, 2), (0, 2, 3)): self.tris(p[:, s], t[:, s], region, None if q is None else q[:, s])
        if cap: self.disc(r[-1], cap)

    def disc(self, ring, region, down=False):
        r = np.asarray(ring, float); c = r.mean(0); n = len(r); j = np.roll(np.arange(n), -1); s = np.abs(r - c)[:, [0, 2]].max()
        t = lambda p: (p - c)[:, [0, 2]] / (2 * s) + .5
        p = np.stack([np.tile(c, (n, 1)), r, r[j]], 1)
        if down: p = p[:, ::-1]
        self.tris(p, np.stack([t(p[:, i]) for i in range(3)], 1), region)

    def turn(self, profile, sides, region, at=(0, 0), cap=None, squash=1., vs=None, sides_u=1, down=True):
        """Lathe (height, radius) steps about the vertical, outside upwards; radius falling or height falling keeps the winding."""
        a = np.arange(sides) * math.tau / sides; ring = lambda y, r: np.column_stack([at[0] + r * np.cos(a), np.full(sides, y), at[1] - r * np.sin(a) * squash])
        self.loft([ring(*s) for s in profile], region, vs, cap, sides_u)

    def tube(self, path, r, sides, region, ends=False):
        """Round bar along a path in one plane or straight."""
        p = np.asarray(path, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
        q = np.cross(t[0], t[-1]) if len(p) > 2 else np.zeros(3)
        if np.linalg.norm(q) < 1e-3: q = np.cross(p[len(p) // 2] - p[0], p[-1] - p[0]) if len(p) > 2 else q
        if np.linalg.norm(q) < 1e-3: q = np.cross(t[0], [0, 1, 0] if abs(t[0][1]) < .9 else [1, 0, 0])
        q /= np.linalg.norm(q); a = np.arange(sides) * math.tau / sides
        rings = [c + r * (np.cos(a)[:, None] * q + np.sin(a)[:, None] * np.cross(d, q)) for c, d in zip(p, t)]
        self.loft(rings, region)
        if ends:
            for ring, d in ((rings[0], -t[0]), (rings[-1], t[-1])):
                pts = ring if (d is not None and np.dot(np.cross(ring[1] - ring[0], ring[2] - ring[0]), d) > 0) else ring[::-1]
                n = len(pts); self.tris([[pts[0], pts[i], pts[i + 1]] for i in range(1, n - 1)], np.full((n - 2, 3, 2), .5), region)

def rounded(w, d, y, n=3, r=.09, at=(0, 0)):
    """Rounded rectangle, counter-clockwise seen from above."""
    out = []; r = min(r, w / 2 - 1e-3, d / 2 - 1e-3)
    for cx, cz, a0 in ((1, -1, 0), (-1, -1, 1), (-1, 1, 2), (1, 1, 3)):
        for i in range(n): a = (a0 + i / (n - 1)) * math.pi / 2; out.append((at[0] + cx * (w / 2 - r) + r * math.cos(a), y, at[1] + cz * (d / 2 - r) - r * math.sin(a)))
    return np.array(out)

# ---- litter bins -------------------------------------------------------------------------------------------------
def drum(k, x, bottom, top, r, skin, n):
    """Open steel drum with a rolled rim and a dark liner inside."""
    k.turn([(bottom, r), (top, r)], n, skin, (x, 0), vs=(1, 0))
    k.turn([(top, r + .006), (top + .012, r - .004), (top - .07, r - .02)], n, 'zinc' if skin == 'perforated' else 'charcoal', (x, 0), cap='black')
    a = np.arange(n) * math.tau / n; k.disc(np.column_stack([x + r * np.cos(a), np.full(n, bottom), -r * np.sin(a)]), 'black', down=True)

def bin_single(paint, at, ground, yaw=0., seed=0, far=False):
    """Perforated steel drum between two posts (dark painted sheet for one in four seeds)."""
    k = Kit(paint, at, ground, yaw, far); dark = seed % 4 == 3; n = 8 if far else 12; post = 'charcoal' if dark else 'steel'
    drum(k, 0, .31, 1.04, .215, 'charcoal' if dark else 'perforated', n)
    for s in (-1, 1):
        if dark: k.box((s * .262, -.03, 0), (.05, .96, .075), 'iron')
        else: k.turn([(-.03, .03), (.93, .03)], 5 if far else 6, 'steel', (s * .262, 0), cap='steel')
        if not far: k.box((s * .226, .74, 0), (.03, .05, .04), post, bottom=True)
    k.box((0, .2, 0), (.49, .045, .045), post, bottom=not far)

def bin_twin(paint, at, ground, yaw=0., seed=0, far=False):
    """Two perforated drums under domed lids, NO RECICLABLES and RECICLABLES bands (hoods lost on one in five)."""
    k = Kit(paint, at, ground, yaw, far); n = 8 if far else 12; flip = 1 if seed // 5 % 2 else -1; lids = seed % 5 != 4; h = 1.36 if lids else 1.0
    for s in (-1, 1):
        x = s * .275; drum(k, x, .32, 1.02, .2, 'perforated', n)
        for half in (0, 1):        # printed band: lettering across the front and back, plain colour at the sides
            m = 3 if far else 5; mid = math.pi * (half + .5) + math.pi; r = .212 if not far else .222; skin = 'label_black' if s == flip else 'label_white'
            for a, us in ((np.linspace(mid - .9, mid + .9, m + 1), np.linspace(0, 1, m + 1)), (np.linspace(mid + .9, mid + math.pi - .9, 3 if far else 4), None)):
                lo = [(x + r * math.cos(t), .81, -r * math.sin(t)) for t in a]; hi = [(p[0], .9, p[2]) for p in lo]
                for i in range(len(a) - 1): u, w = (us[i], us[i + 1]) if us is not None else (0, .02); k.quad(lo[i], lo[i + 1], hi[i + 1], hi[i], skin, ((u, 1), (w, 1), (w, 0), (u, 0))); g = .19 / r; k.quad(hi[i], hi[i + 1], (x + (hi[i + 1][0] - x) * g, .9, hi[i + 1][2] * g), (x + (hi[i][0] - x) * g, .9, hi[i][2] * g), skin, ((0, 1), (.02, 1), (.02, .9), (0, .9)))
        if lids:
            k.turn([(1.31, .17), (1.33, .238), (1.375, .16), (1.395, .01)], n, 'zinc', (x, 0))
            a = np.arange(n) * math.tau / n; k.disc(np.column_stack([x + .17 * np.cos(a), np.full(n, 1.31), -.17 * np.sin(a)]), 'zinc', down=True)
    for x in (-.545, 0, .545): k.turn([(-.03, .022), (h, .022)], 4 if far else 6, 'steel', (x, 0), cap='steel')
    k.box((0, .22, 0), (1.09, .035, .035), 'steel', bottom=not far)
    if lids: k.box((0, 1.315, 0), (1.09, .022, .03), 'steel', bottom=True)

def bin_hood(paint, at, ground, yaw=0., seed=0, far=False, pole_radius=None):
    """Dark moulded bin with a hood and a slot. On its own flanged post, or strapped to a pole at the origin if pole_radius is given."""
    k = Kit(paint, at, ground, yaw, far); z = .16 if pole_radius is None else pole_radius + .16; n = 2 if far else 3; f = lambda w, d, y, dz=0: rounded(w, d, y, n, .075, (0, z + dz))
    k.loft([f(.38, .25, .36), f(.4, .27, .39), f(.47, .32, 1.0)], 'plastic', cap='black'); k.disc(f(.38, .25, .36), 'plastic', down=True)
    for s in (-1, 1): k.box((s * .215, .98, z), (.045, .17, .27), 'plastic')              # sides of the slot
    k.box((0, .98, z - .13), (.4, .17, .05), 'plastic')
    k.loft([f(.49, .35, 1.13, .01), f(.485, .345, 1.17, .01), f(.38, .24, 1.235, -.01)], 'plastic', cap='plastic'); k.disc(f(.49, .35, 1.13, .01), 'black', down=True)
    for s in (-1, 1) if not far else (): k.box((s * .12, .42, z + .148), (.02, .52, .016), 'charcoal', taper=(1, 1))
    k.quad((-.055, .74, z + .1615), (.055, .74, z + .1615), (.055, .83, z + .167), (-.055, .83, z + .167), 'label_white')
    if pole_radius is None:
        k.box((0, .1, -.02), (.09, 1.02, .07), 'zinc'); k.box((0, 0, 0), (.3, .016, .3), 'iron'); k.box((0, .016, -.01), (.24, .24, .2), 'iron', taper=(.4, .4))
    else:
        for y in (.55, .92): k.turn([(y, pole_radius + .012), (y + .035, pole_radius + .012)], 6 if far else 10, 'steel')
        k.box((0, .5, z - .16), (.1, .5, .06), 'iron', bottom=True)

def container(paint, at, ground, yaw=0., seed=0, far=False):
    """Kerbside roll-top waste container, 3.2 m3 class: ribbed dark body, curved lid, end arms and red-white corner chevrons."""
    k = Kit(paint, at, ground, yaw, far); W, D = 1.78, 1.12; ring = lambda y, w, d: [(-w / 2, y, d / 2), (w / 2, y, d / 2), (w / 2, y, -d / 2), (-w / 2, y, -d / 2)]
    k.box((0, 0, 0), (1.5, .1, .86), 'black', top=False)
    k.prism(ring(.09, 1.6, .94), ring(.98, W, D), 'plastic', bottom=True); k.box((0, .98, 0), (W + .07, .06, D + .07), 'charcoal', bottom=True)
    a = np.linspace(0, math.pi, 5 if far else 7); arc = [(.02 + D / 2 * math.cos(t) * 1.0, 1.04 + .42 * math.sin(t) ** .8) for t in a]; w = W / 2 - .02
    for i, ((z0, y0), (z1, y1)) in enumerate(itertools.pairwise(arc)):
        k.quad((-w, y0, z0), (w, y0, z0), (w, y1, z1), (-w, y1, z1), 'plastic', ((0, .9), (1, .9), (1, .1), (0, .1)))
        for s in (-1, 1): p = [(s * w, 1.04, .02), (s * w, y0, z0), (s * w, y1, z1)]; k.tris([p if s < 0 else p[::-1]], np.full((1, 3, 2), .5), 'plastic')
    for s in (-1, 1):
        k.box((s * (W / 2 + .045), .28, 0), (.05, 1.02, .13), 'zinc', bottom=True)
        for f in (-1, 1):          # retro-reflective plates, a few mm proud of the body, following its slope
            x0, x1 = s * .8 - .07 - s * .07, s * .8 + .07 - s * .07; lo, hi = .5115 + .008, .5408 + .008
            p = [(x0, .5, f * lo), (x1, .5, f * lo), (x1, .79, f * hi), (x0, .79, f * hi)]
            k.quad(*(p if f > 0 else [p[1], p[0], p[3], p[2]]), 'chevron')
        for x in (-.45, .45) if not far and s > 0 else (): k.prism([(x - .025, .2, .506), (x + .025, .2, .506), (x + .025, .2, .47), (x - .025, .2, .47)], [(x - .025, .92, .579), (x + .025, .92, .579), (x + .025, .92, .54), (x - .025, .92, .54)], 'plastic')
    if not far: k.box((0, 1.1, D / 2 + .005), (.7, .035, .05), 'zinc', bottom=True)

# ---- benches -----------------------------------------------------------------------------------------------------
def bench_back(paint, at, ground, yaw=0., seed=0, far=False):
    """Precast concrete bench: long seat slab, shorter back slab on two blades."""
    k = Kit(paint, at, ground, yaw, far); m = 'concrete' if seed % 3 else 'stone'
    for s in (-1, 1): k.box((s * .62, -.03, 0), (.14, .42, .38), 'stone', top=False); k.box((s * .42, .45, -.19), (.09, .19, .05), 'stone', top=False)
    k.box((0, .39, .01), (1.86, .075, .47), m, bottom=True); lo, hi = .58, .88
    k.prism([(-.7, lo, -.165), (.7, lo, -.165), (.7, lo, -.225), (-.7, lo, -.225)], [(-.7, hi, -.215), (.7, hi, -.215), (.7, hi, -.275), (-.7, hi, -.275)], m, bottom=True)

def bench_slab(paint, at, ground, yaw=0., seed=0, far=False):
    """Backless precast concrete bench."""
    k = Kit(paint, at, ground, yaw, far); m = 'concrete' if seed % 2 else 'stone'
    for s in (-1, 1): k.box((s * .6, -.03, 0), (.16, .42, .36), m, top=False)
    k.box((0, .39, 0), (1.75, .08, .45), m, bottom=True)

def bench_iron(paint, at, ground, yaw=0., seed=0, far=False):
    """Traditional plaza bench: scrolled iron ends and timber slats."""
    k = Kit(paint, at, ground, yaw, far); n = 3 if far else 4
    slats = [(z, .44 - .02 * (i % 2), 0) for i, z in enumerate((.22, .1, -.02, -.14))] + [(-.215 - .045 * i, .55 + .105 * i, 1) for i in range(4)]
    for z, y, up in slats: k.box((0, y, z), (1.6, .07 if up else .028, .028 if up else .09), 'wood', bottom=True)
    for s in (-1, 1):
        x = s * .8
        k.tube([(x, -.02, .27), (x, .2, .15), (x, .41, .24)], .017, n, 'iron'); k.tube([(x, -.02, -.3), (x, .2, -.14), (x, .43, -.17), (x, .92, -.38)], .017, n, 'iron')
        k.tube([(x, .4, .25), (x, .58, .3), (x, .66, .2), (x, .62, -.05), (x, .6, -.24)], .016, n, 'iron'); k.box((x, .385, .03), (.03, .03, .42), 'iron', bottom=True)
        if not far: k.tube([(x, .4, .12), (x, .3, .02), (x, .2, .08), (x, .24, .16)], .011, 3, 'iron')

# ---- hydrant and bollards ----------------------------------------------------------------------------------------
def _project_hydrant(sides):
    """Run the project's own hydrant code (unal_sidewalk.Model.hardware) at the origin and keep its triangles."""
    import unal_sidewalk as us
    class Site:
        poles = []
        position = staticmethod(lambda offset, z: (0., 0.)); level = staticmethod(lambda z: 0.)
    class Hydrant(us.Model):
        def turn(self, material, tint, origin, profile, n=16, axis=1): super().turn(material, tint, origin, profile, max(5, round(n * sides)), axis)
    m = Hydrant(Site, 1); m.hardware(); t = np.concatenate([np.asarray(p).reshape(-1, 3, 11) for p in m.parts.values()])
    red, spread = t[:, 0, 8] > .5, t[:, :, 8].max(1); return t[:, :, :6], np.where(red & (spread > .5), 'red', 'iron')
_HYDRANT = {}
def hydrant(paint, at, ground, yaw=0., seed=0, far=False):
    """The hydrant already modelled at Universidad Nacional, with fewer sides."""
    if far not in _HYDRANT: _HYDRANT[far] = _project_hydrant(.3 if far else .5)
    v, skin = _HYDRANT[far]; k = Kit(paint, at, ground, yaw, far)
    for s in ('red', 'iron'):
        q = v[skin == s]; k.tris(q[:, :, :3], np.stack([np.arctan2(q[:, :, 2], q[:, :, 0]) / math.tau + .5, 1 - q[:, :, 1] / .8], 2), s, q[:, :, 3:])

def bollard_steel(paint, at, ground, yaw=0., seed=0, far=False):
    """Steel bollard; profile of the one in unal_plaza.py."""
    k = Kit(paint, at, ground, yaw, far); n = 6 if far else 8; m = 'zinc' if seed % 3 == 0 else 'iron'
    k.turn([(-.015, .084), (.051, .084), (.08, .069), (.72, .058), (.78, .037)], n, m, cap=m)
    if not far: k.turn([(.63, .056), (.632, .066), (.665, .066), (.667, .055)], n, 'steel')

def bollard_concrete(paint, at, ground, yaw=0., seed=0, far=False):
    """Short concrete bollard with a groove and a domed top; one in four carries painted stripes."""
    k = Kit(paint, at, ground, yaw, far); n = 7 if far else 10; m = 'hazard' if seed % 4 == 3 else 'concrete'
    k.turn([(-.02, .125), (.38, .115)], n, m); k.turn([(.38, .115), (.4, .098), (.42, .115), (.47, .1), (.505, .055)], n, 'concrete' if m == 'hazard' else m, cap='concrete')

def hoop(paint, at, ground, yaw=0., seed=0, far=False):
    """Bent tube arch, 0.62 x 0.8 m, in the local x-y plane. Used as cycle stand and, in pairs, beside tree pits."""
    k = Kit(paint, at, ground, yaw, far); m = 'iron' if seed % 5 else 'steel'; a = np.linspace(math.pi, 0, 5 if far else 8); r = .29
    p = [(-.31, -.03, 0)] + [(r * math.cos(t), .5 + .3 * math.sin(t), 0) for t in a] + [(.31, -.03, 0)]
    k.tube(p, .0275, 4 if far else 6, m)
    if not far:
        for s in (-1, 1): k.box((s * .308, 0, 0), (.12, .01, .12), 'concrete')

# ---- covers and drains: a real rim 14 mm proud of the paving, nothing cut into the road ----------------------------
def _round_cover(k, r, face, side):
    n = 12 if k.far else 20; k.turn([(-.01, r + .035), (.006, r + .022), (.014, r)], n, side, vs=(1, .6, .2)); a = np.arange(n) * math.tau / n
    k.disc(np.column_stack([r * np.cos(a), np.full(n, .014), -r * np.sin(a)]), face)
def manhole_iron(paint, at, ground, yaw=0., seed=0, far=False): _round_cover(Kit(paint, at, ground, yaw, far), .36, 'manhole', 'iron')
def manhole_concrete(paint, at, ground, yaw=0., seed=0, far=False): _round_cover(Kit(paint, at, ground, yaw, far), .62, 'manhole_concrete', 'stone')
def cover_rect(paint, at, ground, yaw=0., seed=0, far=False):
    """Utility chamber lid of the pavements: steel-edged concrete panel with two recessed handles."""
    k = Kit(paint, at, ground, yaw, far); w, d = ((.62, .62), (.92, .62), (.62, .62))[seed % 3]
    k.box((0, -.01, 0), (w + .03, .024, d + .03), 'iron', taper=(w / (w + .03), d / (d + .03)), faces={'top': 'cover'})
def drain(paint, at, ground, yaw=0., seed=0, far=False):
    """Kerb inlet grate, long side parallel to the kerb. Near version: bars over a dark bed. Far version: printed slots."""
    k = Kit(paint, at, ground, yaw, far); W, D = .92, .56
    if far: k.box((0, -.01, 0), (W, .026, D), 'stone', taper=(.96, .94), faces={'top': 'grate'}); return
    ring = lambda y, w, d: [(-w / 2, y, d / 2), (w / 2, y, d / 2), (w / 2, y, -d / 2), (-w / 2, y, -d / 2)]
    a, b, c = ring(-.01, W, D), ring(.02, W - .04, D - .04), ring(.02, W - .16, D - .14); k.prism(a, b, 'stone', top=False); e = ring(.007, W - .16, D - .14)
    for i in range(4): j = (i + 1) % 4; k.quad(b[i], b[j], c[j], c[i], 'stone'); k.quad(e[j], e[i], c[i], c[j], 'iron')
    k.quad(*e, 'black')
    for i in range(8): k.box(((i - 3.5) * .095, .007, 0), (.036, .012, D - .15), 'iron', taper=(.85, 1))
    for z in (-.075, .075): k.box((0, .007, z), (W - .17, .009, .035), 'iron', taper=(1, .85))

# ---- bus stops ---------------------------------------------------------------------------------------------------
def shelter(paint, at, ground, yaw=0., seed=0, far=False):
    """City bus shelter: ribbed translucent canopy on three rear posts, advertising case at the far end, two-rail seat. Front faces the road."""
    k = Kit(paint, at, ground, yaw, far); n = 3 if far else 5; z = np.linspace(-.5, 1.12, n); y = 2.42 + .30 * ((z + .5) / 1.62) ** .62; L = 2.12; T = .03
    for i in range(n - 1):
        a, b = (y[i], z[i]), (y[i + 1], z[i + 1]); t = ((0, i / (n - 1)), (1, i / (n - 1)), (1, (i + 1) / (n - 1)), (0, (i + 1) / (n - 1)))
        k.quad((L, a[0] + T, a[1]), (-L, a[0] + T, a[1]), (-L, b[0] + T, b[1]), (L, b[0] + T, b[1]), 'roof', t); k.quad((-L, a[0], a[1]), (L, a[0], a[1]), (L, b[0], b[1]), (-L, b[0], b[1]), 'roof', t)
        for x in np.linspace(-L, L, 7) if not far else (-L, L):       # curved ribs under and over the sheets
            w = .025; p = lambda q, dx, dy: (x + dx * w, q[0] + dy, q[1]); lo, hi = -.05, T + .012
            k.quad(p(a, -1, hi)[:3], p(b, -1, hi), p(b, 1, hi), p(a, 1, hi), 'zinc'); k.quad(p(a, 1, lo), p(b, 1, lo), p(b, -1, lo), p(a, -1, lo), 'zinc')
            k.quad(p(a, 1, lo), p(a, 1, hi), p(b, 1, hi), p(b, 1, lo), 'zinc'); k.quad(p(a, -1, hi), p(a, -1, lo), p(b, -1, lo), p(b, -1, hi), 'zinc')
    for i in (0, -1): k.box((0, y[i] - .05, z[i]), (2 * L + .06, .1, .05), 'zinc', bottom=True)
    top = lambda q: float(np.interp(q, z, y))
    for x in (-1.32, .1, 1.62): k.turn([(-.03, .05), (top(-.3), .05)], 5 if far else 8, 'steel', (x, -.3)); k.box((x, top(-.3) - .12, -.15), (.05, .1, .62), 'zinc', bottom=True)
    k.box((0, 2.33, -.3), (3.2, .08, .06), 'zinc', bottom=True)
    for y0, z0, d in ((.46, -.12, .3), (.8, -.27, .05)): k.box((.86, y0, z0), (1.5, .05, d), 'steel', bottom=True)
    for x in (.25, 1.47): k.box((x, .4, -.17), (.05, .06, .3), 'zinc', bottom=True)
    k.box((-1.78, 0, .34), (.2, .34, .72), 'zinc'); k.box((-1.78, .34, .34), (.2, 1.92, 1.24), 'iron', bottom=True)
    for s in (-1, 1):
        q = [(-1.78 + s * .106, h, .34 + g) for g, h in ((-.54, .42), (.54, .42), (.54, 2.16), (-.54, 2.16))]
        k.quad(*(q if s < 0 else [q[1], q[0], q[3], q[2]]), 'poster')

def stop_post(paint, at, ground, yaw=0., seed=0, far=False):
    """SITP stop post. The two-sided flag stands across the pavement edge, so yaw is still the direction of the road."""
    k = Kit(paint, at, ground, yaw, far); k.turn([(-.03, .032), (3.42, .032)], 5 if far else 8, 'zinc', cap='zinc')
    if not far: k.box((0, 0, 0), (.2, .012, .2), 'zinc')
    k.box((0, 2.02, .19), (.075, 1.46, .44), 'zinc', bottom=True, faces={'left': 'stop', 'right': 'stop'})

# ---- cabinets and planters ---------------------------------------------------------------------------------------
def cabinet(paint, at, ground, yaw=0., seed=0, far=False):
    """Telephone distribution cabinet on a concrete plinth; the wide low one or the slim one."""
    k = Kit(paint, at, ground, yaw, far); w, h, d, p = ((1.05, 1.1, .4, .26), (.62, 1.2, .38, .34))[seed % 2]
    k.box((0, -.04, 0), (w + .1, p + .04, d + .1), 'stone'); k.box((0, p, 0), (w, h, d), 'cabinet', faces={'front': 'door'}, top=False)
    k.box((0, p + h, 0), (w + .05, .035, d + .05), 'cabinet', bottom=True, taper=(.98, .96))

def pole_box(paint, at, ground, yaw=0., seed=0, far=False, pole_radius=.14, height=3.1):
    """Equipment box strapped to an existing pole at the origin."""
    k = Kit(paint, at, ground, yaw, far); w, h, d = ((.55, .75, .34), (.42, .6, .28))[seed % 2]; z = pole_radius + d / 2 + .03
    k.box((0, height, z), (w, h, d), 'cabinet', bottom=True, faces={'front': 'door'}, top=False); k.box((0, height + h, z), (w + .05, .025, d + .05), 'cabinet', bottom=True)
    for y in (height + .1, height + h - .14): k.box((0, y, 0), (2 * pole_radius + .03, .035, 2 * pole_radius + .06), 'zinc', bottom=True)

def _bush(k, w, d, y, h, seed, n):
    """Lumpy clipped shrub: rounded-box rings with a small jitter, evenly spread so faces never fold."""
    rng = np.random.default_rng(seed); m = 4 * n; a = (np.arange(m) + .5) * math.tau / m; c, z = np.cos(a), np.sin(a); e = .7 if w < 1 else .5; rings = []
    for s, t in ((1., 0), (1.14, .4), (1.03, .82), (.55, 1.)):
        g = s * (1 + .05 * rng.uniform(-1, 1, m)); rings.append(np.column_stack([w / 2 * g * np.sign(c) * np.abs(c) ** e, y + h * t + .02 * rng.uniform(-1, 1, m) * (t > 0), -d / 2 * g * np.sign(z) * np.abs(z) ** e]))
    k.loft(rings, 'hedge', cap='hedge')

def planter_tub(paint, at, ground, yaw=0., seed=0, far=False):
    """Grey tapered concrete tub with a lip and a low shrub."""
    k = Kit(paint, at, ground, yaw, far); n = 8 if far else 12
    k.turn([(0, .27), (.5, .37), (.5, .41), (.6, .42), (.6, .36), (.54, .35)], n, 'stone', cap='soil'); _bush(k, .62, .62, .54, .36, seed, 2 if far else 3)

def planter_box(paint, at, ground, yaw=0., seed=0, far=False):
    """Long clay-coloured concrete trough on two feet, planted with a clipped hedge."""
    k = Kit(paint, at, ground, yaw, far); L = 1.7
    for s in (-1, 1): k.box((s * .5, -.02, 0), (.45, .2, .5), 'clay', top=False)
    k.box((0, .18, 0), (L, .46, .62), 'clay', bottom=True, top=False); ring = lambda y, w, d: [(-w / 2, y, d / 2), (w / 2, y, d / 2), (w / 2, y, -d / 2), (-w / 2, y, -d / 2)]
    a, b, c = ring(.64, L, .62), ring(.64, L - .12, .5), ring(.57, L - .12, .5)
    for i in range(4): j = (i + 1) % 4; k.quad(a[i], a[j], b[j], b[i], 'clay'); k.quad(c[j], c[i], b[i], b[j], 'clay')
    k.quad(*c, 'soil'); _bush(k, L - .22, .42, .57, .42, seed, 2 if far else 3)

KINDS = {f.__name__: f for f in (bin_single, bin_twin, bin_hood, container, bench_back, bench_slab, bench_iron, hydrant, bollard_steel, bollard_concrete, hoop,
                                 manhole_iron, manhole_concrete, cover_rect, drain, shelter, stop_post, cabinet, pole_box, planter_tub, planter_box)}
# Collision boxes: local centre and full size (x, y, z). Objects missing here (covers, drains) are driven and walked over; pole_box hangs on a pole that already has one.
SOLIDS = dict(
    bin_single=[((0, .53, 0), (.58, 1.06, .44))], bin_twin=[((0, .51, 0), (1.13, 1.02, .42))], bin_hood=[((0, .62, .13), (.5, 1.24, .4))], container=[((0, .73, 0), (1.92, 1.46, 1.2))],
    bench_back=[((0, .24, .01), (1.86, .48, .47)), ((0, .68, -.22), (1.4, .4, .12))], bench_slab=[((0, .24, 0), (1.75, .48, .45))], bench_iron=[((0, .24, .03), (1.66, .48, .56)), ((0, .7, -.29), (1.66, .44, .22))],
    hydrant=[((0, .39, 0), (.42, .78, .42))], bollard_steel=[((0, .39, 0), (.17, .78, .17))], bollard_concrete=[((0, .25, 0), (.25, .5, .25))], hoop=[((0, .41, 0), (.68, .82, .06))],
    shelter=[((-1.78, 1.13, .34), (.22, 2.26, 1.24))] + [((x, 1.2, -.3), (.1, 2.4, .1)) for x in (-1.32, .1, 1.62)] + [((.86, .43, -.14), (1.5, .86, .32))],
    stop_post=[((0, 1.7, 0), (.08, 3.4, .08))], cabinet={0: [((0, .7, 0), (1.15, 1.4, .5))], 1: [((0, .79, 0), (.72, 1.58, .48))]},
    planter_tub=[((0, .45, 0), (.84, .9, .84))], planter_box=[((0, .5, 0), (1.7, 1., .62))])
# Half extents (x, z) of the plan outline, used to keep objects apart.
PLAN = dict(bin_single=(.3, .24), bin_twin=(.58, .25), bin_hood=(.26, .34), container=(.97, .62), bench_back=(.94, .3), bench_slab=(.88, .24), bench_iron=(.84, .42), hydrant=(.25, .25), bollard_steel=(.09, .09), bollard_concrete=(.13, .13),
            hoop=(.38, .07), manhole_iron=(.4, .4), manhole_concrete=(.66, .66), cover_rect=(.48, .33), drain=(.46, .28), shelter=(2.16, 1.15), stop_post=(.1, .42), cabinet=(.58, .26), pole_box=(.3, .5), planter_tub=(.43, .43), planter_box=(.88, .34))
# Mapillary class -> (object kinds, weights). Weights follow how often each design turned up in the photo survey; the
# class alone cannot tell them apart. None: leave out (see NOTES in evidence.json).
FROM_MAPILLARY = {
    'object--trash-can': (('bin_single', 'bin_twin', 'bin_hood', 'container'), (.42, .3, .22, .06)), 'object--bench': (('bench_back', 'bench_slab', 'bench_iron'), (.5, .4, .1)),
    'object--fire-hydrant': (('hydrant',), (1,)), 'object--bike-rack': (('hoop',), (1,)), 'object--catch-basin': (('drain',), (1,)),
    'object--manhole': (('manhole_concrete', 'manhole_iron', 'cover_rect'), (.5, .5, 0)),      # cover_rect replaces both on pavements
    'object--junction-box': (('cabinet', 'pole_box'), (1, 0)),                                  # pole_box when a utility pole is within 2.5 m
    'object--water-valve': (('cover_rect',), (1,)), 'object--mailbox': None, 'object--phone-booth': None, 'object--parking-meter': None}

def solids(kind, at, ground, yaw=0., seed=0, name=None):
    """Collision records in the tile packet's format, in the same coordinates as `at`."""
    boxes = SOLIDS.get(kind, []); boxes = boxes[seed % 2] if isinstance(boxes, dict) else boxes; c, s = math.cos(yaw), math.sin(yaw); name = name or f'{kind}-{at[0]:.1f}-{at[1]:.1f}'
    return [dict(id=f'col-{name}-{i}', feature=name, kind='furniture', localCenter=[round(at[0] + x * c + z * s, 3), round(ground + y, 3), round(at[1] - x * s + z * c, 3)],
                 halfExtents=[round(v / 2, 3) for v in size], rotationYXZ=[0., round(yaw, 4), 0.]) for i, ((x, y, z), size) in enumerate(boxes)]

# ---- demo on packed tiles ----------------------------------------------------------------------------------------
def apply(assets, tiles, features=None, showcase=None):
    """Place surveyed objects on the tiles of a game COPY. showcase: {tile: (x, z)} also lines up one of every kind on the nearest long sidewalk."""
    import shapely as sh, xml.etree.ElementTree as ET
    from collections import Counter
    from intersection_surfaces import compact_views, mesh_arrays
    from lane_finish import append_geometry
    from pack_tiles import add_accessor, write_glb
    from regulatory_signage import Paint
    from roadside_fixtures import read_glb
    sys.path.insert(0, '/opt/bogota/kit/areas'); import areas
    S = 640; folder = Path(assets).resolve() / 'corridor'; KX, KZ = 111320 * math.cos(math.radians(4.6368)), 110574; report = {}
    if R in folder.parents: raise SystemExit('refusing to write into the project')
    features = json.loads(Path(features or HERE.parents[1] / 'survey/features.json').read_text()); index = json.loads((folder / 'index.json').read_bytes())
    WALK, ROAD = {'ground.walks', 'ground.sidewalk', 'ground.brickPavers'}, {'road.asphalt', 'road.trunk', 'road.concrete', 'road.concrete.worn', 'road.concrete.red', 'road.busway', 'road.busway.asphalt'}
    BLOCK = {'road.cycleway', 'road.separator', 'bridge.deck', 'bridge.footdeck', 'station.floor', 'station.yellow', 'station.steel', 'water', 'water.channel', 'canal.water', 'tunnel.floor', 'tunnel.busway', 'road.tactile'}
    for tile in tiles:
        path = folder / f'{tile}.glb.gz'; doc, raw = read_glb(path); packet = json.loads((folder / f'{tile}.json').read_bytes())
        if MARK in doc.get('extras', {}): print(tile, 'already built'); continue
        org = np.array([int(v) * S for v in tile.split('_')], float); node = next(n for n in doc['nodes'] if n.get('name') == tile); scale, origin = np.asarray(node['scale'], float), np.asarray(node['translation'], float); parts = doc['meshes'][node['mesh']]['primitives']
        faces = {'walk': [], 'road': [], 'block': [], 'lawn': []}
        for p in parts:
            name = doc['materials'][p['material']]['name']; g = 'walk' if name in WALK else 'road' if name in ROAD else 'block' if name in BLOCK else 'lawn' if name == 'ground.grass' else None
            if g is None: continue
            v, ix = mesh_arrays(doc, raw, p, scale, origin); f = v[ix][:, :, :3]; n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]); faces[g].append(f[(np.abs(n[:, 1]) > 1e-3) if g != 'block' else (np.abs(n[:, 1]) > 1e-4)])
        faces = {k: np.concatenate(v) if v else np.empty((0, 3, 3)) for k, v in faces.items()}; flat = lambda f: sh.make_valid(sh.polygons(f[:, :, [0, 2]])); area = {k: sh.union_all(flat(v), grid_size=.01) for k, v in faces.items()}
        lanes = sh.union_all([sh.LineString(np.asarray(l['localCenterline'])[:, [0, 2]]).buffer(1.85) for l in packet['lanes'] if len(l['localCenterline']) > 1 and not l.get('underground')])
        walls = sh.union_all([sh.Polygon(r).buffer(0) for c in packet['physics'] + [{'kind': 'building', 'footprintParts': packet.get('buildingOutlines', [])}] if c['kind'] in ('building', 'wall', 'pier') for r in c.get('footprintParts') or ([c['footprintXZ']] if c.get('footprintXZ') else [])])
        poles = np.array([p['localPosition'] for p in packet['placements'] if p['asset'] in ('utility.pole', 'signal.parametric')]).reshape(-1, 3); util = np.array([p['localPosition'] for p in packet['placements'] if p['asset'] == 'utility.pole']).reshape(-1, 3)
        fixed = sh.union_all([sh.Point(p[0], p[2]).buffer(.35) for p in poles] + [sh.Point(*p['localPosition'][::2]).buffer(9) for p in packet['placements'] if p['asset'] == 'station.standard'])
        carriage = sh.union_all([area['road'], lanes]); walk = area['walk'].difference(sh.union_all([carriage, area['block']]).buffer(.12)).intersection(sh.box(1.5, 1.5, S - 1.5, S - 1.5))
        lawn = area['lawn'].difference(sh.union_all([carriage, area['block'], area['walk']]).buffer(.1)); trees = {k: sh.STRtree(flat(v)) for k, v in faces.items()}; edge = carriage.boundary; sh.prepare(carriage)
        def height(group, x, z, half=0., shape=None):
            """Top surface under the object; None where the object would straddle different levels."""
            ys = []
            at = [(0, 0)] + ([(half, half), (-half, half), (half, -half), (-half, -half)] if half else [])
            if shape is not None:   # the corners of the turned footprint: an upright square reaches over the kerb on diagonal streets
                v = np.array(shape.exterior.coords)[:-1] - (x, z); at = [(0, 0)] + [tuple(c * .85 * min(1, .42 / max(np.hypot(*c), 1e-9))) for c in v]
            for dx, dz in at:
                q = sh.Point(x + dx, z + dz); best = None
                for i in trees[group].query(q, predicate='intersects'):
                    a, b, c = faces[group][i]; m = np.array([[a[0], b[0], c[0]], [a[2], b[2], c[2]], [1, 1, 1]])
                    if abs(np.linalg.det(m)) < 1e-6: continue
                    y = float(np.linalg.solve(m, [x + dx, z + dz, 1]) @ [a[1], b[1], c[1]]); best = y if best is None else max(best, y)
                if best is None: return None
                ys.append(best)
            return max(ys) if max(ys) - min(ys) < .09 else None
        def toward_road(x, z): q = edge.interpolate(edge.project(sh.Point(x, z))); d = np.array([q.x - x, q.y - z]); return d / max(np.linalg.norm(d), 1e-9)
        placed, outlines, count = [], [], Counter(); rects = lambda kind, x, z, yaw, extra=0.: sh.Polygon([(x + a * math.cos(yaw) + b * math.sin(yaw), z - a * math.sin(yaw) + b * math.cos(yaw)) for a, b in ((PLAN[kind][0] + extra, PLAN[kind][1] + extra), (-PLAN[kind][0] - extra, PLAN[kind][1] + extra), (-PLAN[kind][0] - extra, -PLAN[kind][1] - extra), (PLAN[kind][0] + extra, -PLAN[kind][1] - extra))])
        def put(kind, x, z, y, yaw, seed, shape):
            placed.append((kind, x, z, y, yaw, seed)); outlines.append(shape); count[kind] += 1
        def on_walk(kind, x, z, seed, reach, inward=False, clear=1.1):
            """Move to the kerb strip nearest the surveyed point, at least 1.1 m clear of every wall (so of every door)."""
            hx, hz = PLAN[kind]; hz = max(hz, .12); spot = near_kerb(round(hz + .32, 2)); p = sh.Point(x, z); q = sh.ops.nearest_points(spot, p)[0] if not spot.is_empty else None
            if q is None or q.distance(p) > reach: return False
            for t in (0, .8, -.8, 1.8, -1.8, 3, -3):
                d = toward_road(q.x, q.y); a, b = q.x - d[1] * t, q.y + d[0] * t; d = toward_road(a, b); yaw = math.atan2(*d) + (math.pi if inward else 0); shape = rects(kind, a, b, yaw)
                if kind == 'shelter' : shape = shape.intersection(shape)
                if not walk.covers(shape.buffer(-.02)) or shape.distance(walls) < clear or shape.intersects(fixed) or shape.intersects(carriage): continue
                if any(shape.distance(o) < .45 for o in outlines): continue
                y = height('walk', a, b, shape=shape)
                if y is None: continue
                put(kind, a, b, y, yaw, seed, shape); return True
            return False
        def stay(kind, x, z, seed):
            """Photo-checked object: keep the surveyed spot, or the nearest free one within 1.2 m, wherever the sidewalk is clear."""
            hx, hz = PLAN[kind]
            for group, rad in [(g, r) for r in (0, .3, .6, .9, 1.2) for g in ('walk', 'lawn')]:
                for k in range(8 if rad else 1):
                    a, b = x + rad * math.cos(k * math.pi / 4), z + rad * math.sin(k * math.pi / 4); d = toward_road(a, b); yaw = math.atan2(*d); shape = rects(kind, a, b, yaw)
                    if not (walk if group == 'walk' else lawn).covers(shape) or shape.distance(walls) < .25 or shape.intersects(fixed) or any(shape.distance(o) < .3 for o in outlines): continue
                    y = height(group, a, b, shape=shape)
                    if y is not None: put(kind, a, b, y, yaw, seed, shape); return True
            return False
        strips = {}
        def near_kerb(inset):
            if inset not in strips: strips[inset] = walk.buffer(-(inset - .26)).intersection(edge.buffer(inset + .9))   # behind the kerb stone, whatever its width
            return strips[inset]
        import shapely.ops
        if showcase and tile in showcase:       # one of each, every few metres along the kerb, before the survey takes the space
            p = sh.Point(np.array(showcase[tile], float) - org); line = min(sh.get_parts(edge), key=p.distance); s0 = line.project(p); step = 0
            for i, kind in enumerate(k for k in KINDS if k not in ('manhole_iron', 'manhole_concrete', 'drain', 'pole_box')):
                last = step + 90
                while step < last:
                    step += PLAN[kind][0] + .5; q = line.interpolate(s0 + step); step += PLAN[kind][0] + .5
                    if on_walk(kind, q.x, q.y, i, 2.5): break
                else: print(tile, 'no room for', kind)
        for e in ET.parse(R / f'osm/candelaria_{tile}.osm').getroot().iter('node'):
            t = {q.get('k'): q.get('v') for q in e.iter('tag')}; kind = 'shelter' if t.get('highway') == 'bus_stop' and t.get('shelter') == 'yes' else 'stop_post' if t.get('highway') == 'bus_stop' else 'bollard_steel' if t.get('barrier') == 'bollard' else None
            if not kind: continue
            x, z = (float(e.get('lon')) + 74.0793) * KX - org[0], (4.6368 - float(e.get('lat'))) * KZ - org[1]
            if 0 < x < S and 0 < z < S: on_walk(kind, x, z, int(e.get('id')), 9) or (kind == 'shelter' and on_walk('stop_post', x, z, int(e.get('id')), 9)) or count.update([f'skipped {kind}'])
        order = {'object--trash-can': 0, 'object--fire-hydrant': 1, 'object--bench': 2, 'object--junction-box': 3, 'object--bike-rack': 4, 'object--catch-basin': 5, 'object--manhole': 6, 'object--water-valve': 7}; seen = collections.defaultdict(list)
        for fid, value, x, z, first, last in sorted(areas.features(tile, features.get(tile, []), 'objects'), key=lambda r: (-1 if r[1].startswith('area:') else order.get(r[1], 9), str(r[0]))):
            fixed_kind = value[5:] if value.startswith('area:') else None
            if fixed_kind: value = 'object--catch-basin' if fixed_kind == 'drain' else 'object--manhole' if fixed_kind.startswith(('manhole', 'cover')) else value
            elif not FROM_MAPILLARY.get(value): continue
            months = (int(last[:4]) - int(first[:4])) * 12 + int(last[5:7]) - int(first[5:7]) if last[:4].isdigit() and first[:4].isdigit() else 0
            # Rubbish bags and private bins move; keep a bin or bench only when it was seen again at least a month later.
            if value in ('object--trash-can', 'object--bench', 'object--junction-box') and months < 1: count[f'unconfirmed {value[8:]}'] += 1; continue
            x, z, seed = x - org[0], z - org[1], zlib.crc32(str(fid).encode()); kinds, weights = ([fixed_kind], [1]) if fixed_kind else FROM_MAPILLARY[value]
            if any(math.dist((x, z), q) < 1.3 for q in seen[value]): continue
            seen[value].append((x, z)); kind = kinds[int(np.searchsorted(np.cumsum(weights), (seed >> 8) % 997 / 997 * sum(weights), side='right'))]; p = sh.Point(x, z)
            if value == 'object--junction-box' and len(util) and (d := np.hypot(util[:, 0] - x, util[:, 2] - z)).min() < 2.5:
                q = util[d.argmin()]; v = toward_road(q[0], q[2]); put('pole_box', q[0], q[2], q[1], math.atan2(-v[0], -v[1]), seed, p.buffer(.01)); continue
            if value == 'object--catch-basin':
                r = area['road']; q = sh.ops.nearest_points(area['walk'].boundary, p)[0]
                if q.distance(p) > 4: continue
                v = np.array([p.x - q.x, p.y - q.y]); w = sh.ops.nearest_points(r.buffer(-.42), q)[0]; v = np.array([w.x - q.x, w.y - q.y]); L = np.linalg.norm(v)
                if not .3 < L < 1.6: count['skipped drain'] += 1; continue
                x, z, yaw = w.x, w.y, math.atan2(*(v / L)); shape = rects(kind, x, z, yaw); y = height('road', x, z, .25)
                if y is None or not r.covers(shape) or any(shape.intersects(o) for o in outlines): count['skipped drain'] += 1; continue
                put(kind, x, z, y, yaw, seed, shape); continue
            if value in ('object--manhole', 'object--water-valve'):
                road = area['road'].covers(p.buffer(.72)) and value == 'object--manhole'; group = 'road' if road else 'walk'; kind = kind if road else 'cover_rect'; v = toward_road(x, z); yaw = math.atan2(*v) if not road else seed % 628 / 100
                shape = rects(kind, x, z, yaw)
                if not area[group].covers(shape) or any(shape.distance(o) < .1 for o in outlines) or shape.intersects(fixed) or shape.intersects(area['block']): count[f'skipped {value[8:]}'] += 1; continue
                y = height(group, x, z, .3)
                if y is None: count[f'skipped {value[8:]}'] += 1; continue
                put(kind, x, z, y, yaw, seed, shape); continue
            if fixed_kind and stay(kind, x, z, seed): continue      # a photo-checked spot beats the kerb rule
            if not on_walk(kind, x, z, seed, 7 if fixed_kind else 5, clear=.3 if fixed_kind else 1.1):
                count[f'skipped {fixed_kind or value[8:]}'] += 1
                if fixed_kind: print(tile, 'confirmed but no room:', fixed_kind, round(x + org[0], 1), round(z + org[1], 1), 'to walk', round(walk.distance(p), 2), 'to building', round(walls.distance(p), 2), 'to road', round(carriage.distance(p), 2))
        paint, phys, tris = Paint(), [], Counter()
        for kind, x, z, y, yaw, seed in placed:
            before = sum(map(len, paint.parts[MAT])); KINDS[kind](paint, (x, z), y, yaw, seed); tris[kind] += sum(map(len, paint.parts[MAT])) - before
            phys += solids(kind, (x, z), y, yaw, seed, f'object-{tile}-{len(phys)}-{kind}')
        if placed:
            pts = np.concatenate(paint.parts[MAT]).reshape(-1, 8); data = bytearray(raw); mats = {m['name']: i for i, m in enumerate(doc['materials'])}
            if MAT not in mats: mats[MAT] = len(doc['materials']); doc['materials'].append(dict(name=MAT, pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0., roughnessFactor=.72)))
            part = dict(mode=4, material=mats[MAT]); append_geometry(doc, data, part, pts, origin, scale, add_accessor); parts.append(part); packet['physics'] += phys
            doc.setdefault('extras', {})[MARK] = dict(objects=len(placed), triangles=len(pts) // 3); write_glb(path, doc, compact_views(doc, data)); (folder / f'{tile}.json').write_text(json.dumps(packet, ensure_ascii=False, separators=(',', ':')))
            index['tiles'][tile]['triangles'] += len(pts) // 3; index['tiles'][tile]['draws'] += 1
        report[tile] = dict(count=dict(count), triangles=sum(tris.values()), byKind=dict(tris), colliders=len(phys), placed=[(k, round(x + org[0], 2), round(z + org[1], 2), round(y, 3), round(a, 3), s) for k, x, z, y, a, s in placed]); print(tile, dict(count), 'triangles', sum(tris.values()), 'colliders', len(phys), flush=True)
    (folder / 'index.json').write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':'))); return report

if __name__ == '__main__':
    show = {t: tuple(map(float, p.split(','))) for t, p in (a[7:].split('=') for a in sys.argv[2:] if a.startswith('--show:'))}
    r = apply(sys.argv[1], [a for a in sys.argv[2:] if not a.startswith('--show:')], showcase=show); (HERE / 'placed.json').write_text(json.dumps(r))
