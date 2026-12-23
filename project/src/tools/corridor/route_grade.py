"""Find the road surface used by each direction of the surveyed route."""
import math
from collections import defaultdict

import numpy as np

from roadside_fixtures import SurfaceIndex, read_surfaces


ROAD_NAMES = ('road.busway', 'road.asphalt', 'road.trunk', 'bridge.deck')
SPACING = 4.


def ground_at(tiles, size, step, x, z):
    a, b = math.floor(x / size), math.floor(z / size)
    packet = tiles.get(f'{a}_{b}')
    if not packet:
        return None
    samples = packet['ground']
    u, v = (x - a * size) / step, (z - b * size) / step
    i, j = min(math.floor(u), len(samples)-2), min(math.floor(v), len(samples[0])-2)
    s, t = u - i, v - j
    sw, ne = samples[i][j+1], samples[i+1][j]
    if s <= t:
        return sw + (samples[i+1][j+1]-sw)*s + (samples[i][j]-sw)*(1-t)
    return ne + (samples[i][j]-ne)*(1-s) + (samples[i+1][j+1]-ne)*t


def through_decks(stations, baseline, candidates):
    """Find continuous decks entered and left by surveyed ramps.

    A short overhead crossing can have a deck at every sample without being
    a road the bus can join. Require both ends of a measured rise and fall.
    """
    heights = np.array([min((height for height, _, kind in row if kind == 'bridge.deck'),
                            default=np.nan) for row in candidates])
    seen = np.flatnonzero(np.isfinite(heights))
    if len(seen) < 2:
        return
    gaps = np.diff(stations[seen])
    breaks = (gaps > 20.05) | (abs(np.diff(heights[seen])) > .33 * gaps)
    for run in np.split(seen, np.flatnonzero(breaks) + 1):
        start, end = run[0], run[-1]
        if stations[end] - stations[start] < 60.:
            continue
        start_ground, end_ground = baseline[start], baseline[end]
        if start_ground is None or end_ground is None:
            continue
        if max(heights[start] - start_ground, heights[end] - end_ground) > 1.1:
            continue
        if max(heights[i] - baseline[i] for i in run if baseline[i] is not None) < 3.:
            continue
        span = np.arange(start, end + 1)
        interpolated = np.interp(stations[span], stations[run], heights[run])
        for i, height in zip(span, interpolated):
            yield int(i), float(height), 'bridge.deck' if np.isfinite(heights[i]) else 'bridge.join'


def track_for_route(route, packets, size, step, core, legacy_ground, tile_surfaces):
    xs = np.asarray(route, dtype=float)
    arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xs, axis=0), axis=1))]
    stations = np.linspace(0, arclength[-1], int(np.ceil(arclength[-1] / SPACING))+1)
    points = np.column_stack([np.interp(stations, arclength, xs[:, dim]) for dim in (0, 1)])
    candidates = []
    baseline = []
    for i, (x, z) in enumerate(points):
        col, row = math.floor(x / size), math.floor(z / size)
        tile = f'{col}_{row}'
        base = ground_at(packets, size, step, x, z)
        baseline.append(base)
        inside = core[0] < x < core[1] and core[2] < z < core[3]
        if inside:
            options = [(legacy_ground, 0., 'legacy')]
        else:
            options = []
            if tile in packets:
                for kind, surface in tile_surfaces(tile).items():
                    heights = surface.heights((x, z))
                    # Prefer the transit lane to the traffic road or a deck
                    # that crosses over an otherwise continuous street.
                    bias = .03 if kind == 'road.busway' else .17 if kind == 'bridge.deck' else .24
                    options.extend((float(h), bias, kind) for h in heights
                                   if (kind == 'bridge.deck' and base-.4 < h < base+18)
                                   or (kind != 'bridge.deck' and base-.35 < h < base+.95))
                options.append((base + .085, 2.3, 'ground'))
            else:
                options.append((legacy_ground, 20., 'unmapped'))
        candidates.append(options)

    for i, height, kind in through_decks(stations, baseline, candidates):
        # Follow the joined roadway from approach to approach. A duplicate
        # ground-level transit ribbon must not select the path under its deck.
        candidates[i] = [(height, 0., kind)]

    # A missing triangle strip at a cell edge must not send the camera
    # several metres down to the road below. Require matching deck ends.
    deck = [max((h for h,_,k in row if k == 'bridge.deck'), default=None) for row in candidates]
    deck_stations = [i for i, height in enumerate(deck) if height is not None]
    for ia, ib in zip(deck_stations, deck_stations[1:]):
        gap = stations[ib] - stations[ia]
        if ib <= ia + 1 or gap > 24.05 or abs(deck[ib]-deck[ia]) > .12 * gap:
            continue
        if baseline[ia] is None or baseline[ib] is None:
            continue
        if min(deck[ia] - baseline[ia], deck[ib] - baseline[ib]) < 1.7:
            continue
        for i in range(ia+1,ib):
            if baseline[i] is None or candidates[i][0][2] in ('legacy','unmapped'):
                continue
            t = (stations[i]-stations[ia])/gap
            candidates[i].append((deck[ia]+t*(deck[ib]-deck[ia]), .55, 'bridge.join'))

    parents = []
    previous_y = previous_cost = None
    for i, options in enumerate(candidates):
        options.sort(key=lambda c:(round(c[0],3),c[1]))
        levels = np.asarray([o[0] for o in options])
        cost = np.asarray([o[1] for o in options])
        if i:
            rise = np.abs(levels[:,None] - previous_y)
            # Continuing up a ramp costs less than jumping between decks.
            transition = previous_cost + 1.15 * rise + 12 * np.maximum(rise-.58, 0)**2
            links = transition.argmin(axis=1)
            cost += transition[np.arange(len(levels)),links]
        else:
            links = np.zeros(len(levels), dtype=int)
        parents.append(links)
        previous_y, previous_cost = levels, cost
    selected = int(previous_cost.argmin())
    track = []
    for i in range(len(points)-1, -1, -1):
        height, _, profile = candidates[i][selected]
        x, z = points[i]
        base = ground_at(packets, size, step, x, z)
        track.append((stations[i], x, height, z, profile, base))
        selected = parents[i][selected]
    return np.asarray(track[::-1], dtype=object)


def tracked_routes(output, packets, size, step, routes, core, legacy_ground):
    caches = {}
    def tile_surfaces(tile):
        if tile not in caches:
            # Consecutive samples normally stay in one tile. A short LRU
            # bounds memory while retaining neighboring assets at tile joins.
            if len(caches) >= 8:
                caches.pop(next(iter(caches)))
            surfaces = {kind: SurfaceIndex() for kind in ROAD_NAMES}
            x, z = (int(value) * size for value in tile.split('_'))
            read_surfaces(output / f'{tile}.glb.gz', (x, 0, z), surfaces)
            for surface in surfaces.values():
                surface.finalize()
            caches[tile] = surfaces
        return caches[tile]
    return [track_for_route(route,packets,size,step,core,legacy_ground,tile_surfaces)
            for route in routes]


def route_lanes(tracks, packets, size, *, include_decks=False):
    rows = defaultdict(list)
    excluded = {'legacy','unmapped'}
    if not include_decks:
        excluded |= {'bridge.deck','bridge.join'}
    for track in tracks:
        for a,b in zip(track,track[1:]):
            if a[4] in excluded or b[4] in excluded:
                continue
            p,q = np.asarray(a[1:4],dtype=float),np.asarray(b[1:4],dtype=float)
            lo,hi = np.minimum(p,q),np.maximum(p,q)
            for ix in range(math.floor((lo[0]-3)/size),math.floor((hi[0]+3)/size)+1):
                for iz in range(math.floor((lo[2]-3)/size),math.floor((hi[2]+3)/size)+1):
                    tile = f'{ix}_{iz}'
                    if tile not in packets:
                        continue
                    origin = (ix*size,0,iz*size)
                    rows[tile].append({'kind':'bus-lane','localCenterline':[(p-origin).tolist(),(q-origin).tolist()]})
    return rows
