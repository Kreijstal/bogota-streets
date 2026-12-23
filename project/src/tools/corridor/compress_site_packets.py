"""Losslessly compress tile packets in the Sites distribution after copying game/."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path


def compress_packets(dist):
    base = dist / 'build/assets/corridor'
    index = base / 'index.json'
    manifest = json.loads(index.read_bytes())
    original = []
    saved = 0
    for spec in manifest['tiles'].values():
        path = base / spec['data']
        if path.suffix == '.gz':
            continue
        data = path.read_bytes()
        target = path.with_suffix('.json.gz')
        target.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
        if gzip.decompress(target.read_bytes()) != data:
            raise ValueError(f'Packet mismatch for {path}')
        saved += len(data) - target.stat().st_size
        spec['data'] = target.name
        original.append(path)
    index.write_text(json.dumps(manifest, separators=(',', ':'), ensure_ascii=False))
    for path in original:
        path.unlink()
    print(f'{len(original)} packets verified, saved {saved:,} bytes')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dist', type=Path)
    compress_packets(parser.parse_args().dist)
