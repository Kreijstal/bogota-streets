"""Export the measured Bogotá basin around the streamed playable tiles."""

import numpy as np


FILENAME = 'basin-landscape.glb.gz'
STEP = 160


def build_landscape(path, basin, packets, size, ground_step, add_accessor, write_glb):
    source_x = basin['x0'] + np.arange(basin['nx']) * basin['stepM']
    source_z = basin['z0'] + np.arange(basin['nz']) * basin['stepM']
    xs, zs = (np.arange(np.ceil(axis[0] / STEP) * STEP, axis[-1] + 1, STEP) for axis in (source_x, source_z))
    samples = np.asarray(basin['elevRel']).reshape((len(source_z), len(source_x)))
    rows = np.array([np.interp(xs, source_x, row) for row in samples])
    elevation = np.array([np.interp(zs, source_z, row) for row in rows.T])
    x, z = np.meshgrid(xs, zs, indexing='ij')
    low = np.full(elevation.shape, np.inf)
    interval = STEP // ground_step
    for tile, packet in packets.items():
        ox, oz = (int(value) * size for value in tile.split('_'))
        sample = np.asarray(packet['ground'])
        ix = int(np.searchsorted(xs, ox))
        iz = int(np.searchsorted(zs, oz))
        for i in range(size // STEP + 1):
            for j in range(size // STEP + 1):
                a, b = i * interval, j * interval
                window = sample[max(0, a-interval):a+interval+1, max(0, b-interval):b+interval+1]
                low[ix+i, iz+j] = min(low[ix+i, iz+j], window.min() - .28)
    # Keep the coarser landscape beneath every foreground heightfield. At
    # tile edges this also provides a background when a neighbor streams in.
    y = np.minimum(elevation, low)
    dx, dz = np.gradient(y, STEP)
    normal = np.stack((-dx, np.ones_like(y), -dz), axis=-1).reshape(-1, 3)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    positions = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    uv = positions[:, [0, 2]]
    hills = np.clip((elevation - 30.) / 165. + np.hypot(dx, dz) * .55, 0., 1.)
    plain = np.array([.50, .47, .39])
    ridge = np.array([.31, .38, .25])
    colors = (plain + (ridge - plain) * hills[:, :, None]).reshape(-1, 3)
    grid = np.arange(len(positions)).reshape(elevation.shape)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    indices = np.stack((a, b, c, a, c, d), axis=-1).ravel()
    doc = {'asset': {'version': '2.0', 'generator': 'Bogotá Copernicus basin landscape'},
           'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
           'materials': [{'name': 'ground.basin',
                          'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': 1}}],
           'bufferViews': [], 'accessors': []}
    binary = bytearray()
    attributes = {}
    for name, points in (('POSITION', positions), ('NORMAL', normal), ('TEXCOORD_0', uv), ('COLOR_0', colors)):
        limits = [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if name == 'POSITION' else None
        attributes[name] = add_accessor(doc, binary, points.astype('<f4'), 5126, len(points),
                                        'VEC2' if name == 'TEXCOORD_0' else 'VEC3', 34962, limits)
    component = 5123 if len(positions) <= 65536 else 5125
    accessor = add_accessor(doc, binary, indices.astype('<u2' if component == 5123 else '<u4'),
                            component, len(indices), 'SCALAR', 34963)
    doc['meshes'] = [{'primitives': [{'attributes': attributes, 'indices': accessor, 'material': 0}]}]
    write_glb(path, doc, binary)
