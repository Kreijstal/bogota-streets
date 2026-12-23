"""Fit surveyed station floors to the same heightfield used by the game."""

import argparse
import json
import math
from pathlib import Path


MAX_PROFILE_ERROR = 0.10
PLATFORM_ABOVE_GROUND = 0.73
# The surveyed wagons at Calle 85 share a platform. End wagon 1 before wagon 2.
STATION_LENGTHS = {'station-3_-7-w1349791111': 36.8}


def ground_height(tiles, size, step, x, z):
    i, j = math.floor(x / size), math.floor(z / size)
    tile = tiles.get(f'{i}_{j}')
    if tile is None:
        return None
    samples = tile['ground']
    gx, gz = (x - i * size) / step, (z - j * size) / step
    a, b = min(int(gx), len(samples) - 2), min(int(gz), len(samples[0]) - 2)
    u, v = gx - a, gz - b
    sw, ne = samples[a][b + 1], samples[a + 1][b]
    if u <= v:
        return sw + (samples[a + 1][b + 1] - sw) * u + (samples[a][b] - sw) * (1 - v)
    return ne + (samples[a][b] - ne) * (1 - u) + (samples[a + 1][b + 1] - ne) * v


def simplify_profile(points):
    start, end = points[0], points[-1]
    slope = (end[1] - start[1]) / (end[0] - start[0])
    errors = [abs(y - start[1] - slope * (z - start[0])) for z, y in points]
    split = max(range(len(points)), key=errors.__getitem__)
    if errors[split] <= MAX_PROFILE_ERROR:
        return [start, end]
    return simplify_profile(points[:split + 1])[:-1] + simplify_profile(points[split:])


def fit_station_grades(tiles, size, step, core):
    count = 0
    for tile, packet in tiles.items():
        i, j = map(int, tile.split('_'))
        for item in packet['placements']:
            if item['asset'] != 'station.standard':
                continue
            lx, y, lz = item['localPosition']
            x, z = lx + i * size, lz + j * size
            if core[0] < x < core[1] and core[2] < z < core[3]:
                continue
            params = item['parameters']
            length = STATION_LENGTHS.get(item['id'], params['len'])
            params['len'] = length
            stretch = length / 46.08
            start = -18.1 if params.get('fare') else -0.5 * stretch
            end = 46.58 * stretch
            sn, cs = math.sin(item['yaw']), math.cos(item['yaw'])
            intervals = math.ceil((end - start) / 2)
            profile = []
            for n in range(intervals + 1):
                along = start + (end - start) * n / intervals
                support = ground_height(tiles, size, step, x + along * sn, z + along * cs)
                if support is None:
                    support = ground_height(tiles, size, step, x + length * sn, z + length * cs)
                if support is None:
                    support = y - PLATFORM_ABOVE_GROUND
                profile.append((along, support + PLATFORM_ABOVE_GROUND - y))
            params['grade'] = [[round(along, 3), round(delta, 3)]
                               for along, delta in simplify_profile(profile)]
            count += 1
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tiles', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.tiles / 'index.json').read_bytes())
    packets = {tile: json.loads((args.tiles / record['data']).read_bytes())
               for tile, record in manifest['tiles'].items()}
    print(fit_station_grades(packets, manifest['tileSize'], manifest['groundStep'], (-280, 240, -815, 800)))
    for tile, packet in packets.items():
        path = args.tiles / manifest['tiles'][tile]['data']
        encoded = json.dumps(packet, separators=(',', ':'), ensure_ascii=False) + '\n'
        if encoded != path.read_text():
            path.write_text(encoded, encoding='utf-8')
