#!/usr/bin/env python3
"""Keep 3D models in Git as plain text.
    models.py text MODEL.glb[.gz] FOLDER     model -> FOLDER/model.json + one .txt per part (one vertex or triangle per line)
    models.py glb  FOLDER MODEL.glb[.gz]     and back, bit for bit the same geometry
Numbers use the shortest decimal form that restores the exact 32-bit value."""
import base64, gzip, json, re, struct, sys
from pathlib import Path
import numpy as np
TYPE = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT2=4, MAT3=9, MAT4=16)
def read(path):
    b = Path(path).read_bytes(); b = gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b; magic, version, size = struct.unpack_from('<4sII', b); assert magic == b'glTF' and version == 2, path; at = 12; doc = raw = None
    while at < size:
        n, kind = struct.unpack_from('<II', b, at); part = b[at + 8:at + 8 + n]; at += 8 + n
        if kind == 0x4E4F534A: doc = json.loads(part)
        elif kind == 0x004E4942: raw = part
    return doc, raw or b''
def write(path, doc, raw):
    j = json.dumps(doc, ensure_ascii=False, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); raw += b'\0' * (-len(raw) % 4); b = struct.pack('<4sII', b'glTF', 2, 20 + len(j) + (8 + len(raw) if raw else 0)) + struct.pack('<II', len(j), 0x4E4F534A) + j + (struct.pack('<II', len(raw), 0x004E4942) + raw if raw else b'')
    Path(path).write_bytes(gzip.compress(b, 9, mtime=0) if str(path).endswith('.gz') else b)
def place(doc, i):
    a = doc['accessors'][i]; v = doc['bufferViews'][a['bufferView']]; t = np.dtype(TYPE[a['componentType']]); w = WIDE[a['type']]; return a, t, w, v.get('byteOffset', 0) + a.get('byteOffset', 0), v.get('byteStride') or w * t.itemsize
def to_text(src, folder):
    doc, raw = read(src); out = Path(folder); out.mkdir(parents=True, exist_ok=True); [f.unlink() for f in (*out.glob('*.txt'), *out.glob('model.json'))]; done, seen = set(), np.zeros(len(raw), bool); names = [m.get('name', '') for m in doc.get('materials', [])]
    def block(i):
        if i in done or 'bufferView' not in doc['accessors'][i]: return []
        done.add(i); a, t, w, at, step = place(doc, i); n = a['count']; ix = at + np.arange(n)[:, None] * step + np.arange(w * t.itemsize); seen[ix] = True; v = np.frombuffer(np.frombuffer(raw, 'u1')[ix].tobytes(), t).reshape(n, w)
        if t.kind == 'f': assert np.isfinite(v).all(); rows = [' '.join(np.format_float_positional(x, unique=True, trim='-') for x in r) for r in v]
        else: v = v.reshape(-1, 3) if w == 1 and n % 3 == 0 else v; rows = [' '.join(map(str, r)) for r in v.tolist()]
        return [f'# accessor {i} {a["type"]} {t.name} {n}', *rows]
    for m, mesh in enumerate(doc.get('meshes', [])):
        for p, q in enumerate(mesh['primitives']):
            lines = []
            for key, i in [*q['attributes'].items(), *([('triangles', q['indices'])] if 'indices' in q else [])]: b = block(i); lines += [f'# {key}', *b] if b else []
            if lines: (out / f"{m:03d}_{p:03d}_{re.sub(r'[^A-Za-z0-9.]+', '-', names[q['material']] if 'material' in q else 'plain')}.txt").write_text('\n'.join(lines) + '\n')
    rest = [x for i in range(len(doc.get('accessors', []))) for x in block(i)]
    if rest: (out / 'other.txt').write_text('\n'.join(rest) + '\n')
    left = np.flatnonzero(~seen & (np.frombuffer(raw, 'u1') != 0)); extra = {}   # embedded pictures and anything else that is not a number table
    if len(left):
        for g in np.split(left, np.flatnonzero(np.diff(left) > 64) + 1): a, b = int(g[0]), int(g[-1]) + 1; assert not seen[a:b].any(); extra[a] = base64.b64encode(raw[a:b]).decode()
    (out / 'model.json').write_text(json.dumps(dict(gltf=doc, bytes=len(raw), extra=extra), ensure_ascii=False, indent=1) + '\n')
def from_text(folder):
    d = json.loads((Path(folder) / 'model.json').read_text()); doc = d['gltf']; raw = np.zeros(d['bytes'], 'u1')
    for a, b in d['extra'].items(): b = base64.b64decode(b); raw[int(a):int(a) + len(b)] = np.frombuffer(b, 'u1')
    for f in sorted(Path(folder).glob('*.txt')):
        for part in f.read_text().split('# accessor ')[1:]:
            head, _, body = part.partition('\n'); i = int(head.split()[0]); a, t, w, at, step = place(doc, i); body = body.split('#')[0].split(); assert len(body) == a['count'] * w, (f, i); v = np.array(body, t).reshape(a['count'], w)
            raw[at + np.arange(a['count'])[:, None] * step + np.arange(w * t.itemsize)] = np.frombuffer(v.tobytes(), 'u1').reshape(a['count'], -1)
    return doc, raw.tobytes()
if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] not in ('text', 'glb'): sys.exit(__doc__)
    to_text(*sys.argv[2:]) if sys.argv[1] == 'text' else write(sys.argv[3], *from_text(sys.argv[2]))
