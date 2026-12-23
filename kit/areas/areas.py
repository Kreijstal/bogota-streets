"""Hand-checked street data per tile, read by every generator. File: areas/data/<tile>.json. See GUIDE.md. `areas.py check FILE...` validates."""
import json, os, sys, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; DATA = Path(os.environ.get('AREA_DATA', HERE / 'data')); HEX = re.compile(r'#[0-9a-fA-F]{6}$')
FINISH = ('plaster', 'brick', 'panel', 'glass', 'apartment'); KIND = ('house', 'mixed', 'apartment', 'tower', 'warehouse')
LOT = {'floors', 'kind', 'finish', 'colour', 'street', 'streetTile', 'metal', 'trim', 'balcony', 'shops', 'blank', 'raise', 'remove', 'photos', 'confidence', 'note'}
def load(tile):
    f = DATA / f'{tile}.json'; return json.loads(f.read_bytes()) if f.exists() else {}
def every():
    return {f.stem: json.loads(f.read_bytes()) for f in sorted(DATA.glob('*_*.json'))}
def firm(e): return e.get('confidence') == 'confirmed'
def lots():
    return {lot: e for d in every().values() for lot, e in d.get('lots', {}).items() if firm(e)}
def features(tile, rows, group, signs=()):
    """Detected features with this tile's corrections. group: 'signs' or 'objects'."""
    d = load(tile).get(group, {}); gone = {str(r['id']) for r in d.get('remove', []) if firm(r)}; kinds = {str(r['id']): r['kind'] for r in d.get('change', []) if firm(r)}; out = []
    for r in rows:
        i = str(r[0])
        if i in gone: continue
        out.append([r[0], f'area:{kinds[i]}', r[2], r[3], '2000-01-01', '2026-01-01'] if i in kinds else r)
    for n, r in enumerate(d.get('add', [])):
        if firm(r): out.append([f'9{abs(hash_(tile)) % 10**6}{n:03d}', f"area:{r['kind']}", r['x'], r['z'], '2000-01-01', '2026-01-01'])
    return out
def hash_(s):
    import zlib; return zlib.crc32(s.encode())
def sections(base):
    """The shared paving sections plus every tile's own; a tile's entry replaces a shared one with the same id."""
    s = {e['id']: e for e in base['sections']}
    for t, d in every().items():
        for e in d.get('sections', []): s[e['id']] = e
    return dict(base, sections=list(s.values()))
def check(path):
    sys.path[:0] = [str(HERE.parent / 'parts' / p) for p in ('objects',)]
    import importlib.util as iu
    def mod(n):
        sp = iu.spec_from_file_location(n + '_part', HERE.parent / 'parts' / n / 'part.py'); sys.path.insert(0, str(HERE.parent / 'parts' / n)); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
    d = json.loads(Path(path).read_bytes()); bad = []; tile = Path(path).stem; ox, oz = (int(v) * 640 for v in tile.split('_')); faces, kinds = set(mod('signs').FACES), set(mod('objects').KINDS)
    unknown = set(d) - {'area', 'lots', 'sections', 'signs', 'objects', 'requests', 'problems', 'photosRead'}
    if unknown: bad.append(f'unknown keys {unknown}')
    def proof(w, e):
        if e.get('confidence') not in ('confirmed', 'probable', 'unconfirmed'): bad.append(f'{w}: confidence missing')
        p = e.get('photos', [])
        if firm(e) and (len(p) < 2 or len({q.get('trip') for q in p}) < 2): bad.append(f'{w}: confirmed needs photos from two trips')
    for lot, e in d.get('lots', {}).items():
        proof(lot, e); u = set(e) - LOT
        if u: bad.append(f'{lot}: unknown {u}')
        if e.get('finish', 'brick') not in FINISH or e.get('kind', 'house') not in KIND: bad.append(f'{lot}: finish or kind')
        for k in ('colour', 'street', 'metal', 'trim'):
            if k in e and not HEX.match(e[k]): bad.append(f'{lot}: {k} must be #rrggbb')
        if 'floors' in e and not 1 <= e['floors'] <= 70: bad.append(f'{lot}: floors')
    for g, ok in (('signs', faces | {'street_post'}), ('objects', kinds)):
        for a in ('add', 'remove', 'change'):
            for n, e in enumerate(d.get(g, {}).get(a, [])):
                proof(f'{g}.{a}[{n}]', e)
                if a != 'remove' and e.get('kind') not in ok: bad.append(f'{g}.{a}[{n}]: kind {e.get("kind")} not in {sorted(ok)}')
                if a == 'add' and not (ox <= e['x'] < ox + 640 and oz <= e['z'] < oz + 640): bad.append(f'{g}.add[{n}] outside the tile')
                if a != 'add' and 'id' not in e: bad.append(f'{g}.{a}[{n}] needs the feature id')
    return bad
if __name__ == '__main__':
    r = [(f, check(f)) for f in sys.argv[2:]]; [print(f, 'OK' if not b else '\n  '.join(['PROBLEMS', *b])) for f, b in r]; sys.exit(any(b for _, b in r))
