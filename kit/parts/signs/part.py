"""Colombian traffic signs and Bogotá street-name plates for packed corridor tiles.

One material (`sign.atlas`) covers faces, lettering, posts and backs, so a tile gains one draw call.
`paint` is any object with a `parts` mapping of material -> list of (3, 8) triangles (position, normal, uv),
such as regulatory_signage.Paint. `pos` is the post foot (x, z), `base` the ground height there and
`forward` the unit travel direction (x, z) of the traffic that reads the sign.

  sign(paint, pos, base, forward, 'school', 'speed_30')          one post, faces from top to bottom
  street_post(paint, pos, base, forward, [('Carrera 5', 'up'), ('Avenida Calle 26', 'left')])
  wall_plate(paint, point, height, normal, 'Calle 144', 'Avenida Carrera 45')
  overhead(paint, pos, base, forward, [('Av Calle 134', 'right')], reach=6)
  apply(assets_dir, tiles)                                        demo: write them into packed tiles
"""
import collections, functools, hashlib, json, math, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path
R = Path('/opt/bogota/project'); sys.dont_write_bytecode = True
sys.path[:0] = [str(R / 'src/tools/corridor'), str(R / 'src/prep/corridor')]
import numpy as np
from regulatory_signage import PROFILES, Paint, normal2, unit

H = Path(__file__).resolve().parent; MATERIAL = 'sign.atlas'; MARK = 'streetSigns'
A = json.loads((H / 'atlas.json').read_text()); N = A['size']
PLACE, POST = PROFILES['urban-sign-placement'], PROFILES['round-sign-support']
POST_R = POST['insideDiameterM'] / 2 + POST['wallThicknessM']; BOTTOM = PLACE['minimumPanelBottomM'] + .05
OVERHEAD_CLEARANCE = 5.5          # manual figures 2-47 to 2-49
FACES = A['faces']

# Mapillary object_value -> faces from top to bottom. None: seen, but no confirmed Bogotá sign for it.
OBJECT_VALUES = {
    'regulatory--stop--g1': 'stop', 'regulatory--stop--g10': 'stop', 'regulatory--yield--g1': 'yield', 'regulatory--no-entry--g1': 'no_entry',
    'regulatory--no-parking--g2': 'no_parking', 'regulatory--no-parking--g9': 'no_parking', 'regulatory--no-left-turn--g1': 'no_left',
    'regulatory--no-right-turn--g1': 'no_right', 'regulatory--no-u-turn--g1': 'no_u_turn', 'regulatory--no-heavy-goods-vehicles--g1': 'no_trucks',
    'regulatory--no-heavy-goods-vehicles--g2': 'no_trucks', 'regulatory--no-motorcycles--g2': 'no_motorcycles', 'regulatory--no-motor-vehicles-except-motorcycles--g2': 'no_cars',
    **{f'regulatory--maximum-speed-limit-{n}--g1': f'speed_{n}' for n in (20, 30, 40, 50, 60)},
    'regulatory--height-limit--g1': 'height_limit', 'regulatory--weight-limit--g3': 'weight_limit', 'regulatory--one-way-left--g3': 'one_way_left',
    'regulatory--one-way-right--g3': 'one_way_right', 'regulatory--no-passenger-loading--g1': 'no_boarding', 'information--passenger-loading-zone--g1': 'bus_zone',
    'warning--pedestrians-crossing--g4': 'pedestrians', 'warning--school-zone--g2': 'school', 'warning--playground--g1': 'children',
    'warning--road-bump--g2': 'bump', 'warning--uneven-road--g2': 'uneven', 'warning--bicycles-crossing--g2': 'cycle_crossing',
    'warning--height-restriction--g2': 'height_warning', 'warning--road-narrows-left--g2': 'narrows_left', 'warning--road-narrows-right--g2': 'narrows_right',
    'warning--traffic-signals--g3': 'signals_ahead', 'complementary--keep-left--g1': 'here_left', 'complementary--chevron-right--g1': 'chevron_right',
    'complementary--chevron-left--g1': 'chevron_left', 'information--parking--g1': 'parking',
    'warning--children--g2': 'school', 'warning--equestrians-crossing--g2': 'school',      # photos: the older yellow school diamond
    'warning--vehicles-crossing--g1': 'bump',                                              # photos: car on a bump, closest type here
    'information--highway-interchange--g1': 'street_post',                                 # photos: green corner plate with arrows
    'information--general-directions--g1': None,    # mixed: overhead signs, wall plates, house numbers, notices
    'object--traffic-sign--direction-front': None,  # mixed, as above
    'object--traffic-sign--information-parking': None,  # photos: bus stops and parking signs alike
    'regulatory--priority-road--g1': None,          # photos: blurred yellow-green diamonds
    'warning--flaggers-in-road--g1': None, 'warning--roadworks--g2': None,                 # temporary work signs
}


def uv(px, py): return (px / N, py / N)
SW = {k: uv(*v) for k, v in A['swatch'].items()}


class Board:
    """Flat panel frame: x to the reader's right, y up, d towards the reader."""
    def __init__(self, paint, origin, y, face):
        self.out = paint.parts[MATERIAL]; self.o = np.asarray(origin, float); self.y = y
        self.f = np.asarray(face, float); self.r = -normal2(self.f); self.n = np.array([self.f[0], 0, self.f[1]])
    def at(self, x, y, d): p = self.o + self.r * x + self.f * d; return (p[0], self.y + y, p[1])
    def tri(self, pts, uvs, n):
        n = np.asarray(n, float); self.out.append(np.column_stack((pts, np.tile(n / np.linalg.norm(n), (3, 1)) if n.ndim == 1 else n, uvs)))
    def fan(self, ring, d, uvs, back=False):
        """ring runs counter-clockwise as the reader sees it."""
        q = [self.at(*p, d) for p in ring]; n = -self.n if back else self.n
        for i in range(1, len(q) - 1):
            j = (0, i + 1, i) if back else (0, i, i + 1); self.tri([q[k] for k in j], [uvs[k] for k in j], n)
    def rim(self, ring, d0, d1, sw):
        for a, b in zip(ring, ring[1:] + ring[:1]):
            e = (b[1] - a[1], a[0] - b[0]); n = np.array([self.r[0] * e[0], e[1], self.r[1] * e[0]])
            if np.hypot(*e) < 1e-6: continue
            q = [self.at(*a, d0), self.at(*b, d0), self.at(*b, d1), self.at(*a, d1)]
            for j in ((0, 1, 2), (0, 2, 3)): self.tri([q[k] for k in j], [SW[sw]] * 3, n)
    def rect(self, x0, y0, x1, y1, d, cell):
        """cell = (u0, v0, u1, v1) in atlas pixels, or a swatch name."""
        if x1 - x0 < 1e-5 or y1 - y0 < 1e-5: return
        t = [SW[cell]] * 4 if isinstance(cell, str) else [uv(cell[0], cell[3]), uv(cell[2], cell[3]), uv(cell[2], cell[1]), uv(cell[0], cell[1])]
        self.fan([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], d, t)


def tube(paint, a, b, radius, sides, swatch='pole', cap=False, cell=None):
    """Smooth-shaded tube between two 3D points, `cell` maps a texture cell once around and once along."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = (b - a) / np.linalg.norm(b - a); out = paint.parts[MATERIAL]
    u = np.cross(t, (0, 1, 0) if abs(t[1]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(t, u); ang = np.arange(sides + 1) * math.tau / sides
    n = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v; n[-1] = n[0]
    for i in range(sides):
        p = [a + n[i] * radius, a + n[i + 1] * radius, b + n[i + 1] * radius, b + n[i] * radius]; m = [n[i], n[i + 1], n[i + 1], n[i]]
        c = [SW[swatch]] * 4 if not cell else [uv(cell[0] + 4, cell[1] + cell[2] - 1), uv(cell[0] + cell[2] - 4, cell[1] + cell[2] - 1), uv(cell[0] + cell[2] - 4, cell[1] + 1), uv(cell[0] + 4, cell[1] + 1)]
        for j in ((0, 1, 2), (0, 2, 3)): out.append(np.column_stack(([p[k] for k in j], [m[k] for k in j], [c[k] for k in j])))
        if cap: out.append(np.column_stack(([b, b + n[i] * radius, b + n[i + 1] * radius], np.tile(t, (3, 1)), [SW[swatch]] * 3)))


def post(paint, pos, base, top, far=False):
    tube(paint, (pos[0], base - .06, pos[1]), (pos[0], top, pos[1]), POST_R, 3 if far else 6, cap=not far)


def reader_face(forward):
    """Panels turn 3 degrees off square to the traffic, manual 2.1.4.4."""
    f = np.asarray(forward, float); t = math.radians(PLACE['faceAngleToRoadDeg'] - 90); return -f * math.cos(t) - normal2(f) * math.sin(t)


@functools.lru_cache(None)
def outline(name, far=False):
    m = FACES[name]; w, h = (v / 200 for v in m['sizeCm']); s = m['shape']
    def around(corners, r):
        out = []; n = len(corners)
        for i, c in enumerate(corners):
            c = np.array(c); p, q = np.array(corners[i - 1]), np.array(corners[(i + 1) % n])
            if far or not r: out.append(tuple(c)); continue
            a, b = (p - c) / np.linalg.norm(p - c), (q - c) / np.linalg.norm(q - c); half = math.acos(np.clip(a @ b, -1, 1)) / 2; cut = r / math.tan(half); mid = (a + b) / np.linalg.norm(a + b)
            for v in ((c + a * cut), *([c + mid * (r / math.sin(half) - r)] if s in ('triangle', 'diamond') else []), (c + b * cut)): out.append(tuple(v))
        return out
    if s == 'circle': k = 8 if far else 16; return [(w * math.cos(i * math.tau / k), w * math.sin(i * math.tau / k)) for i in range(k)]
    if s == 'octagon': r = w / math.cos(math.pi / 8); return [(r * math.cos(math.pi / 8 + i * math.pi / 4), r * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
    if s == 'diamond': return around([(w, 0), (0, h), (-w, 0), (0, -h)], .04)
    if s == 'triangle': return around([(.375, .2885), (-.375, .2885), (0, -.361)], .06)     # art is lifted 7.2 cm in its cell
    if s == 'pentagon': return around([(w, -h), (w, 0), (0, h), (-w, 0), (-w, -h)], .034)
    return around([(w, -h), (w, h), (-w, h), (-w, -h)], .035)


def panel(paint, pos, y, forward, name, far=False):
    m = FACES[name]; ring = list(outline(name, far)); b = Board(paint, pos, y, reader_face(forward)); cx, cy, cs = m['cell']; k = cs / m['spanCm'] * 100
    b.fan(ring, POST_R + .0126 + .010, [uv(cx + cs / 2 + p[0] * k, cy + cs / 2 - p[1] * k) for p in ring])
    b.fan(ring, POST_R + .0126 - .010, [SW['metal']] * len(ring), back=True)
    if not far: b.rim(ring, POST_R + .0026, POST_R + .0226, 'metal')


def lines_panel(paint, pos, y, forward, lines, scheme='plate', cap=.075, width=None, far=False, **kw):
    lettering(Board(paint, pos, y, reader_face(forward)), [[(t, None)] for t in lines], scheme, cap, width, d=POST_R + .0226, far=far, **kw)


def sign(paint, pos, base, forward, *faces, plate=None, far=False):
    """Post with one or more faces, top to bottom, plus an optional white plate such as 'EN ESTA|CUADRA'."""
    pos = np.asarray(pos, float); gap = .02; items = []
    for name in faces:
        ys = [p[1] for p in outline(name)]; items.append((name, min(ys), max(ys)))
    y = base + BOTTOM; top = None
    if plate:
        rows = plate.split('|'); h = .10 + .115 * len(rows); lines_panel(paint, pos, y + h / 2, forward, rows, width=.50, height=h, far=far); y += h + gap; top = y
    for name, lo, hi in reversed(items): panel(paint, pos, y - lo, forward, name, far); top = y - lo + hi * .75; y += hi - lo + gap
    post(paint, pos, base, top, far); return y - base


def text_width(text, scheme, cap):
    g = A['glyphs'][scheme]; k = cap / A['capHeight']; return sum(g[c][2] * k if c != ' ' else 14 * k for c in text)


def lettering(b, rows, scheme, cap, width=None, height=None, d=0., border=None, back=True, gap=None, spread=False, caps=None, far=False, thick=.02, divider=False):
    """Bordered panel filled with glyph cells. rows: [[(text, arrow or None)]]. Returns (width, height).
    The lettering cells carry their own ground colour, so nothing overlaps in one plane."""
    k = cap / A['capHeight']; border = border or max(.012, cap * .15); fr = A['frame'][scheme]; art = 9 / 128; inner = 31 / 128
    corner = border / art * inner; line = A['row'] - 4; rh = line * k; arrow = cap * 1.55; pad = cap * .55
    caps = caps or [None] * len(rows)
    def parts(row): t, a = row[0]; return t if isinstance(t, tuple) else (t,), a
    def row_w(row):
        t, a = parts(row); return sum(text_width(s, scheme, c) for s, c in zip(t, (cap, *(caps[0] or (cap,))[1:]))) + (cap * .6 if len(t) > 1 else 0) + (arrow + cap * .5 if a else 0)
    W = width or max(map(row_w, rows)) + 2 * pad + 2 * border; HH = height or len(rows) * rh * 1.02 + 2 * border + cap * .3; w, h = W / 2, HH / 2; corner = min(corner, w * .9, h * .9)
    e = border; r = corner * .45
    ring = [(w, r - h), (w, h - r), (w - r, h), (r - w, h), (-w, h - r), (-w, r - h), (r - w, -h), (w - r, -h)]
    if back: b.fan(ring, d - thick, [SW['metal']] * 8, True)
    if not far: b.rim(ring, d - thick, d, 'metal')
    x0, y0, s = fr; c = s * inner
    def map_uv(px, py):   # panel point -> frame art, 9-slice
        u = c * (px + w) / corner if px + w < corner else s - c * (w - px) / corner if w - px < corner else s / 2
        v = c * (h - py) / corner if h - py < corner else s - c * (py + h) / corner if py + h < corner else s / 2
        return uv(x0 + min(max(u, .5), s - .5), y0 + min(max(v, .5), s - .5))
    def piece(q): b.fan(q, d, [map_uv(*p) for p in q])
    X, Y = w - corner, h - corner
    for sx in (1, -1):
        for sy in (1, -1):
            q = [(sx * X, sy * Y), (sx * w, sy * Y), (sx * w, sy * (h - r)), (sx * (w - r), sy * h), (sx * X, sy * h)]; piece(q if sx * sy > 0 else q[::-1])
    # The frame strips keep the art's border; their inner ends meet the ground colour.
    for q in ([(-X, Y), (X, Y), (X, h), (-X, h)], [(-X, -h), (X, -h), (X, -Y), (-X, -Y)]):
        lo, hi = q[0][1], q[2][1]; vv = [map_uv(0, y)[1] for y in (lo, hi)]; u = uv(x0 + s / 2, 0)[0]; b.fan(q, d, [(u, vv[0]), (u, vv[0]), (u, vv[1]), (u, vv[1])])
    for q in ([(X, -Y), (w, -Y), (w, Y), (X, Y)], [(-w, -Y), (-X, -Y), (-X, Y), (-w, Y)]):
        uu = [map_uv(x, 0)[0] for x in (q[0][0], q[1][0])]; v = uv(0, y0 + s / 2)[1]; b.fan(q, d, [(uu[0], v), (uu[1], v), (uu[1], v), (uu[0], v)])
    b.rect(-X, -Y, X, Y, d, scheme)
    # Lettering sits 4 mm proud, like the applied film, clear of depth fighting at street distances.
    dt = d + .004; n = len(rows); step = (HH - 2 * border) / n
    for i, row in enumerate(rows):
        texts, a = parts(row); mid = h - border - step * (i + .5); cs = caps[i] or (cap,) * len(texts); total = [text_width(t, scheme, q) for t, q in zip(texts, cs)]
        def write(text, x, q):
            kk = q / A['capHeight']; hh = line * kk
            low = mid - q / 2 - (62 - 50) * kk            # baseline sits 12 px above the cell's lower edge
            if low < -h + e: low = -h + e
            x_ = x
            for ch in text:
                if ch == ' ': x_ += 14 * kk; continue
                gx, gy, gw, gh = A['glyphs'][scheme][ch]; b.rect(x_, low, x_ + gw * kk, low + hh, dt, (gx, gy, gx + gw, gy + gh)); x_ += gw * kk
        left, right = -w + border + pad * .8, w - border - pad * .8
        if len(texts) == 2: write(texts[0], left, cs[0]); write(texts[1], right - total[1], cs[1])
        else:
            if a: # arrow at the side it points to; ahead goes left
                side = 1 if 'right' in a else -1; ax = right - arrow / 2 if side > 0 else left + arrow / 2; put_arrow(b, ax, mid, arrow, a, dt)
                lo, hi = (left, right - arrow - cap * .4) if side > 0 else (left + arrow + cap * .4, right)
            else: lo, hi = left, right
            write(texts[0], (lo + hi - total[0]) / 2, cs[0])
    if divider and n > 1:
        for i in range(1, n): y = h - border - step * i; b.rect(-w + border, y - .008, w - border, y + .008, d + .002, 'white')
    return W, HH


ARROWS = {'up': 0, 'right': 1, 'down': 2, 'left': 3, 'up-right': .5, 'up-left': 3.5}
def put_arrow(b, x, y, size, way, d):
    ax, ay, s = A['arrow']['post']; t = ARROWS[way] * math.pi / 2; q = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]; co, si = math.cos(-t), math.sin(-t)
    b.fan([(x + size * (co * p - si * r), y + size * (si * p + co * r)) for p, r in q], d, [uv(ax + 1 + (s - 2) * (p + .5), ay + 1 + (s - 2) * (.5 - r)) for p, r in q])


KINDS = {'Avenida Calle': 'AV CALLE', 'Avenida Carrera': 'AV CARRERA', 'Calle': 'CALLE', 'Carrera': 'CARRERA', 'Diagonal': 'DIAGONAL', 'Transversal': 'TRANSVERSAL'}
def split_name(name):
    """'Avenida Calle 57R Sur' -> ('AV CALLE', '57R SUR'); names without a number stay whole."""
    m = re.fullmatch(r'(Avenida Calle|Avenida Carrera|Calle|Carrera|Diagonal|Transversal) (\d+.*)', name.strip()); return (KINDS[m[1]], m[2].upper()) if m else None
def short(name): s = split_name(name); return ' '.join(s) if s else re.sub('^AVENIDA ', 'AV ', name.strip().upper())
def writable(name, scheme='wall'): return all(c == ' ' or c in A['glyphs'][scheme] for c in short(name))


def street_post(paint, pos, base, forward, rows, far=False):
    """Green corner plate on a post: [(street name, 'left' | 'right' | 'up')], one or two rows."""
    b = Board(paint, pos, 0, reader_face(forward)); q = [[(short(n), a)] for n, a in rows]; cap = .10; h = .25 * len(rows); b.y = base + BOTTOM + h / 2
    w = max(.75, max(text_width(r[0][0], 'post', cap) for r in q) + cap * 3.4)
    lettering(b, q, 'post', cap, w, h, d=POST_R + .0226, border=.014, far=far, divider=False); post(paint, pos, base, base + BOTTOM + h * .8, far); return w, h


def wall_plate(paint, point, height, normal, first, second, far=False):
    """Enamel corner plate: kind of street at the left, number at the right, in two rows. `point` is on the wall face."""
    b = Board(paint, point, height, normal); rows, caps = [], []
    for name in (first, second):
        s = split_name(name); rows.append([(s, None)] if s else [(short(name), None)]); caps.append((.050, .082) if s else (.055,))
    need = max(sum(text_width(t, 'wall', c) for t, c in zip(r[0][0] if isinstance(r[0][0], tuple) else (r[0][0],), q)) for r, q in zip(rows, caps)) + .16
    w = max(.62, need); lettering(b, rows, 'wall', .082, w, .28, d=.022, border=.009, back=False, caps=caps, far=far, thick=.021); return w, .28


def overhead(paint, pos, base, road_y, forward, rows, reach=5.2, inward=None, far=False):
    """Cantilever direction sign. The panel hangs over the carriageway; its lower edge clears `road_y` by 5.5 m."""
    pos = np.asarray(pos, float); f = np.asarray(forward, float); side = -normal2(f) if inward is None else np.asarray(inward, float); cap = .28
    q = [[(n, a)] for n, a in rows]; w = max(3.0, max(text_width(n, 'post', cap) for n, _ in rows) + cap * 3.6); h = .60 * len(rows) + .2
    y = road_y + OVERHEAD_CLEARANCE + h / 2; centre = pos + side * max(reach, w / 2 + .8); b = Board(paint, centre, y, -f); lettering(b, q, 'post', cap, w, h, d=.15, border=.035, far=far, thick=.04)
    top = y + h * .33 + .25; s = 5 if far else 10; foot = base + 1.5
    tube(paint, (pos[0], base - .1, pos[1]), (pos[0], foot, pos[1]), .131, s, cell=A['stripes']); tube(paint, (pos[0], foot, pos[1]), (pos[0], top, pos[1]), .13, s, 'metal', cap=True)
    far_end = np.linalg.norm(centre - pos) + w * .42
    for dy in (h * .33, -h * .33):
        p = pos + side * far_end; tube(paint, (pos[0], y + dy, pos[1]), (p[0], y + dy, p[1]), .065, 4 if far else 6, 'metal', cap=True)
    for t in ((max(reach, w / 2 + .8) - w / 2) * .55, ): p = pos + side * t; tube(paint, (p[0], y - h * .33, p[1]), (p[0], y + h * .33, p[1]), .045, 4, 'metal')
    return w, h, float(np.linalg.norm(centre - pos) + w / 2)


def bus_stop(paint, pos, base, forward, far=False):
    """SI-08 with the yellow strip seen above it on city bus stops. The strip says PARADERO: no route codes."""
    pos = np.asarray(pos, float); panel(paint, pos, base + BOTTOM + .30, forward, 'bus_stop', far); lines_panel(paint, pos, base + BOTTOM + .60 + .02 + .07, forward, ['PARADERO'], 'yellow', .065, .50, height=.14, far=far); post(paint, pos, base, base + BOTTOM + .7, far)


from place import apply                                     # noqa: E402  (demo placement on packed tiles)

if __name__ == '__main__':
    for r in apply(sys.argv[1], sys.argv[2:]): print(json.dumps(r, ensure_ascii=False))
