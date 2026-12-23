"""Generate repeatable metre-scale surface maps for the NQS / Calle 26 interchange.

All pigments, cracks and tags are procedural. The street photographs inform
the palette, abrasion, scale and stripe direction, never the texture pixels.
"""

import numpy as np
from PIL import Image, ImageDraw


def noise(rng, shape, nx, ny=None):
    """Wrap the coarse random field at the seam before interpolating."""
    h, w = shape
    ny = ny or max(2, round(nx * h / w))
    data = rng.standard_normal((ny, nx), dtype=np.float32)
    scale = (round(w * (nx + 4) / nx), round(h * (ny + 4) / ny))
    field = Image.fromarray(np.pad(data, 2, mode="wrap")).resize(scale, Image.Resampling.BICUBIC)
    x, y = round(w * 2 / nx), round(h * 2 / ny)
    return np.asarray(field.crop((x, y, x + w, y + h)))


def store(dest, name, pixels, quality=86):
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    image.save(dest / f"nqs-{name}.jpg", quality=quality, optimize=True)


def fractures(rng, shape, count, size):
    """Thin wandering cracks, occasional split ends and a few older tar repairs."""
    h, w = shape
    img = Image.new("L", (w, h))
    pen = ImageDraw.Draw(img)
    for i in range(count):
        pt = rng.uniform([0, 0], [w, h])
        direction = rng.uniform(0, np.pi * 2)
        width = 3 if i % 8 == 1 else 1
        for j in range(int(rng.uniform(size * 0.2, size))):
            direction += rng.normal(0, 0.34)
            pt2 = pt + rng.uniform(2, 9) * np.array([np.cos(direction), np.sin(direction)])
            for dx in (-w, 0, w):
                for dy in (-h, 0, h):
                    pen.line([tuple(pt + (dx, dy)), tuple(pt2 + (dx, dy))], int(rng.uniform(29, 68)), width)
            if j % 13 == 3:
                pen.line([tuple(pt), tuple(pt + rng.normal(0, 15, 2))], 28)
            pt = pt2
    return np.asarray(img, dtype=np.float32)


def pavement(dest, rng):
    # Three tracks in 10.35 m. The outer strips collect fine sand, while
    # wheel paths are polished darker. Lane changes do not reset the cracks.
    shape = 2048, 1024
    x = np.arange(shape[1], dtype=np.float32) / shape[1]
    mottling = noise(rng, shape, 8)
    grit = rng.standard_normal(shape, dtype=np.float32)
    lateral = x + noise(rng, shape, 6, 9) * 0.007
    wear = np.exp(-(((abs((lateral * 3) % 1 - 0.5) - 0.255) / 0.102) ** 2))
    sand = np.clip(1 - np.minimum(x, 1 - x) * 17 + 0.13 * mottling, 0, 1)
    asphalt = (
        106
        + mottling * 4
        + noise(rng, shape, 32) * 3
        + noise(rng, shape, 170) * 3
        + noise(rng, shape, 92, 4) * 1.7
        + grit * 15
        + np.maximum(0, grit - 1.3) * 25
        - wear * 7
        - fractures(rng, shape, 23, 64)
    )
    store(dest, "deck", asphalt[:, :, None] + sand[:, :, None] * [20, 16, 11] + [1, 0, -2], 82)

    shape = 640, 640
    grit = rng.standard_normal(shape, dtype=np.float32)
    loss = np.clip((noise(rng, shape, 17) + 0.75 * noise(rng, shape, 116) + grit - 2) * 1.45, 0, 1)
    stripe = 205 + 16 * noise(rng, shape, 7) + 24 * grit - loss * 107
    store(dest, "paint", stripe - fractures(rng, shape, 6, 37), 87)


def tags(rng, canvas, ppm, placements):
    """Short, irregular spray strokes in the lower reach of a wall."""
    h, w = canvas.shape[:2]
    spray = Image.new("RGB", (w, h))
    ink = ImageDraw.Draw(spray)
    for x, y, size, tint in placements:

        def point(u, v):
            return round(ppm * (x + (u + v * 0.23) * size)), round(ppm * (y + size * v))

        for i in range(int(rng.integers(3, 7))):
            u = i * 0.43
            a = rng.uniform(0.72, 1.05)
            b = rng.uniform(0.0, 0.19)
            width = max(2, round(ppm * size * rng.uniform(0.029, 0.061)))
            stroke = [
                (u - 0.08, 0.73),
                (u + 0.12, a),
                (u + 0.37, a - 0.04),
                (u + 0.34, 0.68),
                (u + 0.03, 0.52),
                (u + 0.37, b),
                (u + 0.04, b + 0.06),
                (u, a + 0.04),
            ]
            if rng.random() < 0.5:
                stroke[2:6] = [(u + 0.03, b), (u + 0.37, a), (u + 0.29, b + 0.05), (u, 0.54)]
            ink.line([point(p + rng.normal(0, 0.045), q) for p, q in stroke], tint, width, joint="curve")
            ink.line([point(u + 0.28, 0.17), point(u + 0.28, -0.08)], tint, 1)
        ink.line([point(-0.07, 0.04), point(u + 0.7, -0.05), point(u + 0.25, -0.1)], tint, width // 2)
        ink.line([point(-0.13, 0.85), point(0.2, 1.16), point(u + 0.35, 1.07)], tint, width // 2)
    paint = np.asarray(spray)
    opacity = (paint[:, :, 0] > 0) * np.clip(0.77 + noise(rng, (h, w), w // 4) * 0.19, 0, 1)
    return canvas + (paint - canvas) * opacity[:, :, None]


def concrete(dest, rng):
    # The V origin is the road surface. Keep a gutter around each 91 cm
    # profile to prevent the next paint scheme bleeding into the cap.
    ppm = 128
    h, w = 144, 24 * ppm
    y, x = np.indices((h, w), dtype=np.float32) / ppm
    y -= 0.1
    dark, light = (44, 43, 47), (218, 210, 192)
    schedules = (
        [
            (1.2, 0.22, 0.42, light),
            (6.2, 0.23, 0.6, dark),
            (8.5, 0.3, 0.25, light),
            (16, 0.34, 0.46, dark),
            (20.9, 0.18, 0.53, light),
        ],
        [(4.6, 0.24, 0.38, dark), (16.5, 0.17, 0.56, light)],
        [(0.4, 0.21, 0.5, dark), (2, 0.33, 0.3, dark), (13.5, 0.28, 0.38, dark), (20.8, 0.16, 0.59, dark)],
    )
    atlas = []
    for k, layout in enumerate(schedules):
        shape = h, w
        pore = rng.standard_normal(shape, dtype=np.float32)
        stain = noise(rng, shape, 40)
        streaks = noise(rng, shape, 290, 3)
        face = 157 + 10 * stain + 9 * streaks + noise(rng, shape, 640) * 10
        base = face[:, :, None] + [3, 0, -9]
        if k == 0:
            yellow = (x + 0.78 * y) % 2.4 < 1.2
            painted = np.where(yellow[:, :, None], [231, 161, 41], [48, 47, 51])
        elif k == 1:
            # Faded diagonal panels on the central divider, occasional yellow ends.
            s = (x + 0.55 * y) % 2
            pigment = np.where((s < 0.93)[:, :, None], [154, 147, 132], [73, 72, 70])
            painted = np.where(((s < 0.11) & (x % 6 < 2))[:, :, None], [223, 159, 49], pigment)
        else:
            painted = base
        scars = 0.6 * stain + 0.7 * pore + 0.8 * noise(rng, shape, 460)
        exposed = np.clip((scars - 1.78 + (k == 1) * 0.68 + 1.55 * np.exp(-y * 4)) * 2, 0, 1)
        wall = painted + (base - painted) * exposed[:, :, None]
        wall = tags(rng, wall, ppm, [(u, v + 0.1, s, c) for u, v, s, c in layout])
        joint = np.minimum(x % 3, 3 - x % 3)
        shadow = (
            42 * np.exp(-np.maximum(y, 0) * 6)
            + 75 * np.exp(-joint * 58)
            + 22 * np.exp(-abs(y - 0.45) * 55)
            + 12 * np.exp(-abs(y - 0.87) * 90)
        )
        patina = 8 * pore + 6 * streaks + 7 * stain - shadow - fractures(rng, shape, 13, 37)
        atlas.append(wall + patina[:, :, None])
    store(dest, "parapets", np.vstack(atlas), 88)

    ppm = 64
    shape = 8 * ppm, 24 * ppm
    y, x = np.indices(shape, dtype=np.float32) / ppm
    seams = np.minimum(x % 3, 3 - x % 3)
    marks = np.hypot((x + 0.5) % 1 - 0.5, y % 1 - 0.5)
    run = noise(rng, shape, 160, 4) + 0.5 * noise(rng, shape, 600, 4)
    form = (
        159
        + noise(rng, shape, 18) * 12
        + run * 7
        + rng.normal(0, 9, shape)
        - 55 * np.exp(-seams * 32)
        - 25 * np.exp(-abs(y % 1 - 0.03) * 44)
        - 65 * (marks < 0.036)
        - (32 + 11 * run) * np.exp(-abs(y - 0.3) * 1.8)
        - fractures(rng, shape, 18, 60)
    )
    wall = tags(
        rng,
        form[:, :, None] + [4, 1, -8],
        ppm,
        [
            (1.5, 0.54, 1.45, (49, 47, 57)),
            (5.1, 0.7, 0.8, light),
            (12.7, 0.71, 1.16, (54, 63, 81)),
            (17.6, 1.1, 0.72, dark),
            (19.8, 0.48, 1.42, (60, 53, 47)),
        ],
    )
    store(dest, "abutment", wall, 86)


def bake(dest):
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26030)
    pavement(dest, rng)
    concrete(dest, rng)
    # Dappled leaf masses on the welded crowns, in metres in plan view.
    shape = 384, 384
    leaves = (
        noise(rng, shape, 5) * 9
        + noise(rng, shape, 24) * 11
        + noise(rng, shape, 80) * 12
        + rng.normal(0, 7, shape)
    )
    store(dest, "foliage", [54, 75, 35] + leaves[:, :, None] * [1.0, 1.1, 0.62])
