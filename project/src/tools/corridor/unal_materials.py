"""Generate periodic material maps for Carrera 30 from the game's metric A25 grid."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from sidewalk_paving import REPEAT_M, paver_cells

PAVERS = "unal-paver-wear.jpg"
STUCCO = "unal-stucco.jpg"
FOLIAGE = "unal-foliage.jpg"


def bake(folder):
    folder.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(188699718)
    size = 1024
    q = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(q, q)

    def field(w, h=None):
        h = h or w
        return map_coordinates(rng.normal(size=(h, w)), [y * h, x * w], mode="grid-wrap", order=1)

    def save(name, rgb):
        Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(folder / name, quality=93, subsampling=0)

    # A streak beneath a sill is longer than it is wide. Keep this neutral
    # so the same paint can be tinted for the white render and red trim.
    chalk = 229 + 2 * field(1024) + 3 * field(150) + 4 * field(6, 5) + 4 * field(57, 6)
    streaks = np.maximum(field(93, 4) + 0.43 * field(8) - 0.86, 0)
    save(STUCCO, (chalk - 12 * streaks)[:, :, None] * [1, 0.996, 0.981])
    leaves = field(126) + 0.89 * field(55) + 0.34 * field(9)
    save(FOLIAGE, (173 + 55 * np.tanh(leaves * 2) + 15 * field(339))[:, :, None] * [0.982, 1, 0.97])
    # Match the existing bevel normal map to sub-pixel tolerance. Use
    # correlated clay colour, chipped shoulders and mineral deposits.
    x *= REPEAT_M
    y *= REPEAT_M
    i, j, vertical = paver_cells(x, y, 0.10, "herringbone")
    u, v = x - i * 0.10, y - j * 0.10
    edge = np.minimum.reduce([u, v, np.where(vertical, 0.10, 0.20) - u, np.where(vertical, 0.20, 0.10) - v])
    chip = 0.00052 * field(164) + 0.00136 * np.maximum(0, field(58) - 0.38)
    bevel = np.clip((edge - 0.00138 - chip) / 0.003, 0, 1)
    shade = rng.normal(size=(16, 16))[j % 16, i % 16]
    heat = rng.normal(size=(16, 16))[j % 16, i % 16]
    face = 1 + 0.088 * shade + 0.048 * field(13) + 0.03 * field(51) + 0.038 * field(257) + 0.023 * field(916)
    face = face[:, :, None] * [158, 146, 134] + np.clip(heat, -1.7, 1.7)[:, :, None] * [6, -3, -9]
    mortar = np.array([86, 79, 72]) + field(832)[:, :, None] * 8
    save(PAVERS, mortar + (face - mortar) * bevel[:, :, None])
