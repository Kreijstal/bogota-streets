#!/usr/bin/env python3
"""Generate authentic Bogotá procedural facade & road textures matching scene_game.html.

Outputs cached PNGs in tiles/previews/tex_cache/ for Blender Cycles previews:
  - fac_brick.png  (1024x2048 -> 12.8m x 25.6m: Bogotá brick + windows + shopfronts + signage)
  - fac_conc.png   (1024x2048 -> 12.8m x 25.6m: concrete + ribbon windows + shopfronts)
  - fac_uni.png    (1024x2048 -> 12.8m x 25.6m: university concrete + bright mullioned glass)
  - fac_house.png  (1024x2048 -> 12.8m x 25.6m: painted Bogotá house + doors + balconies + grilles)
  - tx_bus.png     (512x1024  -> TransMilenio concrete busway slabs with tire tracks & joints)
  - tx_asph.png    (1024x1024 -> worn patched Bogotá asphalt)
  - tx_grass.png   (1024x1024 -> blended Bogotá grass with soil variation)
  - tx_terra.png   (1024x1024 -> Bogotá terracotta herringbone pavers)
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "sb" / "assets"
CACHE = Path(__file__).resolve().parent / "tiles" / "previews" / "tex_cache"

PXM = 80
FW, FH = 1024, 2048
FLOOR = 3.2
BAY = 3.2


def tile_image(img: Image.Image, w: int, h: int) -> Image.Image:
    out = Image.new("RGB", (w, h))
    tw, th = img.size
    for y in range(0, h, th):
        for x in range(0, w, tw):
            out.paste(img, (x, y))
    return out


def add_blotches(img: Image.Image, rng: random.Random, count: int, rgb: tuple[int, int, int], a0: float, a1: float, r0: float, r1: float) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    col = np.array(rgb, dtype=np.float32)
    for _ in range(count):
        bx = rng.uniform(0, w)
        by = rng.uniform(0, h)
        rad = rng.uniform(r0, r1)
        alpha = rng.uniform(a0, a1)
        dx = np.minimum(np.abs(xx - bx), w - np.abs(xx - bx))
        dy = np.minimum(np.abs(yy - by), h - np.abs(yy - by))
        d2 = (dx * dx + dy * dy) / (rad * rad)
        mask = np.clip(1.0 - np.sqrt(d2), 0.0, 1.0) * alpha
        arr = arr * (1.0 - mask[..., None]) + col * mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_rect_m(draw: ImageDraw.ImageDraw, mx: float, my: float, mw: float, mh: float, fill):
    x0 = int(round(mx * PXM))
    y1 = int(round(FH - my * PXM))
    x1 = int(round((mx + mw) * PXM))
    y0 = int(round(FH - (my + mh) * PXM))
    if x1 > x0 and y1 > y0:
        draw.rectangle([x0, y0, x1, y1], fill=fill)


def draw_vgrad_m(img: Image.Image, mx: float, my: float, mw: float, mh: float, top_rgb, mid_rgb, bot_rgb):
    x0 = max(0, int(round(mx * PXM)))
    x1 = min(img.width, int(round((mx + mw) * PXM)))
    y0 = max(0, int(round(FH - (my + mh) * PXM)))
    y1 = min(img.height, int(round(FH - my * PXM)))
    if x1 <= x0 or y1 <= y0:
        return
    h = y1 - y0
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)
    c_top = np.array(top_rgb, dtype=np.float32)
    c_mid = np.array(mid_rgb, dtype=np.float32)
    c_bot = np.array(bot_rgb, dtype=np.float32)
    grad = np.where(
        t[:, None] < 0.45,
        c_top + (c_mid - c_top) * (t[:, None] / 0.45),
        c_mid + (c_bot - c_mid) * ((t[:, None] - 0.45) / 0.55),
    )
    strip = np.repeat(grad[:, None, :], x1 - x0, axis=1).astype(np.uint8)
    img.paste(Image.fromarray(strip), (x0, y0))


def draw_streak(img: Image.Image, mx: float, my: float, length: float, w: float, alpha: float):
    x0 = max(0, int(round(mx * PXM)))
    x1 = min(img.width, int(round((mx + w) * PXM)))
    y0 = max(0, int(round(FH - my * PXM)))
    y1 = min(img.height, int(round(FH - (my - length) * PXM)))
    if x1 <= x0 or y1 <= y0:
        return
    patch = np.array(img.crop((x0, y0, x1, y1)), dtype=np.float32)
    h = y1 - y0
    a = np.linspace(alpha, 0.0, h, dtype=np.float32)[:, None, None]
    stain = np.array([28.0, 24.0, 20.0], dtype=np.float32)
    patch = patch * (1.0 - a) + stain * a
    img.paste(Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8)), (x0, y0))


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def make_facade(kind: str, seed: int) -> Image.Image:
    rng = random.Random(seed)
    if kind == "brick":
        base_tile = Image.open(ASSETS / "brick_4.jpg").convert("RGB").resize((200, 200), Image.Resampling.LANCZOS)
        base_tile = ImageEnhance.Color(base_tile).enhance(1.22)
        base_tile = ImageEnhance.Brightness(base_tile).enhance(1.04)
        img = tile_image(base_tile, FW, FH)
        img = add_blotches(img, rng, 28, (55, 28, 18), 0.05, 0.18, 60, 230)
    elif kind in ("conc", "uni"):
        base_col = (241, 239, 232) if kind == "uni" else (236, 231, 218)
        img = Image.new("RGB", (FW, FH), base_col)
        cl = Image.open(ASSETS / "concrete_layers.jpg").convert("RGB").resize((480, 480), Image.Resampling.LANCZOS)
        cl = ImageEnhance.Color(cl).enhance(0.45)
        cl = ImageEnhance.Brightness(cl).enhance(1.55)
        tiled = tile_image(cl, FW, FH)
        a_base = np.array(img, dtype=np.float32) / 255.0
        a_cl = np.array(tiled, dtype=np.float32) / 255.0
        blend_w = 0.35 if kind == "uni" else 0.72
        img = Image.fromarray(np.clip((a_base * (1.0 - blend_w) + (a_base * a_cl) * blend_w) * 255.0, 0, 255).astype(np.uint8))
        img = add_blotches(img, rng, 26, (50, 44, 36), 0.04, 0.18, 50, 210)
    else:  # house
        img = Image.new("RGB", (FW, FH), (244, 240, 232))
        img = add_blotches(img, rng, 34, (75, 65, 52), 0.04, 0.16, 45, 200)

    draw = ImageDraw.Draw(img)

    def draw_glass(mx, my, mw, mh, frame_hex):
        draw_rect_m(draw, mx - 0.07, my - 0.07, mw + 0.14, mh + 0.14, hex_rgb(frame_hex))
        draw_vgrad_m(img, mx, my, mw, mh, (118, 146, 165), (56, 74, 88), (30, 40, 48))
        if rng.random() < 0.38:
            curt = rng.choice([(224, 214, 194), (200, 205, 210), (232, 226, 214), (176, 128, 108)])
            cw = mw * rng.uniform(0.32, 0.92)
            x0, x1 = int(round(mx * PXM)), int(round((mx + cw) * PXM))
            y0, y1 = int(round(FH - (my + mh) * PXM)), int(round(FH - my * PXM))
            if x1 > x0 and y1 > y0:
                sub = np.array(img.crop((x0, y0, x1, y1)), dtype=np.float32)
                sub = sub * 0.48 + np.array(curt, dtype=np.float32) * 0.52
                img.paste(Image.fromarray(sub.astype(np.uint8)), (x0, y0))
        draw_rect_m(draw, mx + mw / 2 - 0.028, my, 0.056, mh, hex_rgb(frame_hex))
        if rng.random() < 0.55:
            draw_rect_m(draw, mx, my + mh * 0.60, mw, 0.045, hex_rgb(frame_hex))

    def draw_shop(b_idx: int):
        mx = b_idx * BAY
        u = rng.random()
        wall_col = rng.choice(["#e8e4da", "#d9d2bf", "#c8d2c0", "#d8c9a0", "#b9c7d6", "#e0b9a0", "#ded8cc"])
        draw_rect_m(draw, mx, 0.0, BAY, FLOOR - 0.22, hex_rgb(wall_col))
        if u < 0.52:
            shutter = rng.choice(["#8d9196", "#a3a39c", "#6f7377", "#7b8a80", "#9a8f80"])
            draw_rect_m(draw, mx + 0.35, 0.0, 2.5, 2.48, hex_rgb(shutter))
            q = 0.0
            while q < 2.45:
                draw_rect_m(draw, mx + 0.35, q, 2.5, 0.035, (62, 64, 66))
                q += 0.13
        elif u < 0.80:
            draw_glass(mx + 0.3, 0.3, 2.6, 2.1, "#2a2a2a")
        else:
            door_c = rng.choice(["#3b2a20", "#1f1f1f", "#6a1f1a", "#25402c"])
            draw_rect_m(draw, mx + 0.3, 0.0, 1.0, 2.2, hex_rgb(door_c))
            draw_glass(mx + 1.7, 1.0, 1.1, 1.1, "#e8e6e0")
            for k in range(7):
                draw_rect_m(draw, mx + 1.7 + k * 0.18, 1.0, 0.025, 1.1, (22, 22, 22))
        if rng.random() < 0.72:
            sign_c = rng.choice(["#c8281e", "#1f4fa8", "#e2b616", "#1f8a4c", "#e8e6e0", "#d4631c", "#222222"])
            draw_rect_m(draw, mx + 0.18, 2.54, 2.84, 0.48, hex_rgb(sign_c))
            q = 0.42
            while q < 2.55:
                w_let = rng.uniform(0.10, 0.22)
                draw_rect_m(draw, mx + q, 2.66, w_let, 0.22, (245, 245, 242))
                q += rng.uniform(0.24, 0.44)
        draw_streak(img, mx, 0.9, 0.9, BAY, 0.32)

    if kind == "brick":
        for f in range(1, 8):
            for b2 in range(4):
                mx = b2 * BAY
                u = rng.random()
                ww = 2.3 if u < 0.25 else (1.05 if u < 0.40 else 1.72)
                wx = mx + (BAY - ww) / 2
                draw_glass(wx, f * FLOOR + 1.0, ww, 1.38, rng.choice(["#dcdad4", "#dcdad4", "#3a2f28", "#f0efe9"]))
                draw_rect_m(draw, wx - 0.12, f * FLOOR + 0.85, ww + 0.24, 0.11, (184, 178, 166))
                draw_streak(img, wx, f * FLOOR + 0.85, rng.uniform(0.4, 1.1), ww, rng.uniform(0.14, 0.36))
            draw_rect_m(draw, 0.0, f * FLOOR - 0.12, 12.8, 0.24, (188, 182, 170))
            draw_rect_m(draw, 0.0, f * FLOOR - 0.17, 12.8, 0.05, (72, 68, 62))
            for _ in range(12):
                draw_streak(img, rng.uniform(0, 12.6), f * FLOOR - 0.12, rng.uniform(0.3, 1.4), rng.uniform(0.05, 0.24), rng.uniform(0.12, 0.36))
        for b2 in range(4):
            draw_shop(b2)
    elif kind in ("conc", "uni"):
        start_f = 0 if kind == "uni" else 1
        for f in range(start_f, 8):
            y0 = f * FLOOR + 0.95
            band_col = (212, 210, 202) if kind == "uni" else (44, 46, 48)
            draw_rect_m(draw, 0.0, y0 - 0.06, 12.8, 1.54, band_col)
            q = 0.0
            while q < 12.75:
                gx = q + (0.12 if kind == "uni" else 0.05)
                gy = y0 + (0.15 if kind == "uni" else 0.0)
                gw = 0.56 if kind == "uni" else 0.70
                gh = 1.12 if kind == "uni" else 1.42
                if kind == "uni":
                    draw_vgrad_m(img, gx, gy, gw, gh, (169, 188, 203), (111, 132, 148), (75, 92, 105))
                else:
                    draw_vgrad_m(img, gx, gy, gw, gh, (115, 138, 156), (56, 72, 84), (30, 40, 48))
                if rng.random() < 0.28:
                    curt = rng.choice([(225, 215, 195), (205, 205, 200), (160, 170, 150)])
                    x0, x1 = int(round(gx * PXM)), int(round((gx + gw) * PXM))
                    yy0, yy1 = int(round(FH - (gy + gh * rng.uniform(0.4, 0.95)) * PXM)), int(round(FH - gy * PXM))
                    if x1 > x0 and yy1 > yy0:
                        sub = np.array(img.crop((x0, yy0, x1, yy1)), dtype=np.float32)
                        sub = sub * 0.52 + np.array(curt, dtype=np.float32) * 0.48
                        img.paste(Image.fromarray(sub.astype(np.uint8)), (x0, yy0))
                q += 0.8
            draw_rect_m(draw, 0.0, f * FLOOR - 0.04, 12.8, 0.08, (88, 84, 78))
            for _ in range(18):
                draw_streak(img, rng.uniform(0, 12.6), y0 - 0.06, rng.uniform(0.3, 1.4), rng.uniform(0.05, 0.2), rng.uniform(0.12, 0.36))
        if kind == "conc":
            for b2 in range(4):
                draw_shop(b2)
        else:
            draw_streak(img, 0.0, 1.0, 1.0, 12.8, 0.25)
    else:  # house
        for f in range(8):
            for b2 in range(4):
                mx = b2 * BAY
                u = rng.random()
                if f % 2 == 0:
                    draw_rect_m(draw, mx, f * FLOOR, BAY, 0.78, (186, 178, 166))
                    if u < 0.42:
                        gar = rng.choice(["#4a3526", "#2a2a2a", "#5e2a22", "#2c4a38", "#d6d3cc", "#7a7f85"])
                        draw_rect_m(draw, mx + 0.35, f * FLOOR, 2.5, 2.3, hex_rgb(gar))
                        q = 0.35
                        while q < 2.85:
                            draw_rect_m(draw, mx + q, f * FLOOR, 0.035, 2.3, (40, 38, 36))
                            q += 0.31
                    else:
                        door = rng.choice(["#4a3526", "#1f1f1f", "#6a1f1a", "#e9e6df", "#25402c"])
                        draw_rect_m(draw, mx + 0.3, f * FLOOR, 0.95, 2.15, hex_rgb(door))
                        draw_glass(mx + 1.75, f * FLOOR + 1.0, 1.12, 1.15, "#f2f0ea")
                        for k in range(7):
                            draw_rect_m(draw, mx + 1.75 + k * 0.18, f * FLOOR + 1.0, 0.025, 1.15, (20, 20, 20))
                else:
                    ww = 1.35 if u < 0.5 else 1.92
                    wx = mx + (BAY - ww) / 2
                    draw_glass(wx, f * FLOOR + 0.95, ww, 1.32, rng.choice(["#f2f0ea", "#f2f0ea", "#3a2f28"]))
                    if rng.random() < 0.35:
                        q = 0.0
                        while q <= ww + 0.35:
                            draw_rect_m(draw, wx - 0.18 + q, f * FLOOR + 0.2, 0.028, 0.85, (28, 28, 28))
                            q += 0.15
                        draw_rect_m(draw, wx - 0.18, f * FLOOR + 1.02, ww + 0.36, 0.045, (28, 28, 28))
                    draw_streak(img, wx, f * FLOOR + 0.9, rng.uniform(0.3, 0.9), ww, rng.uniform(0.12, 0.3))
            draw_rect_m(draw, 0.0, f * FLOOR - 0.04, 12.8, 0.08, (150, 142, 130))

    # Ground-level splash & shadow grime
    draw_streak(img, 0.0, 1.3, 1.3, 12.8, 0.38)
    return img


def make_road_textures():
    rng = random.Random(9001)
    # 1. TransMilenio concrete busway slab with tire stains & slab joints (512x1024)
    asph4 = Image.open(ASSETS / "asphalt_04.jpg").convert("RGB").resize((512, 1024), Image.Resampling.LANCZOS)
    asph4 = ImageEnhance.Color(asph4).enhance(0.55)
    asph4 = ImageEnhance.Brightness(asph4).enhance(1.32)
    arr = np.array(asph4, dtype=np.float32)
    arr = arr * 0.65 + np.array([208.0, 202.0, 188.0], dtype=np.float32) * 0.35
    img_bus = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img_bus = add_blotches(img_bus, rng, 28, (60, 56, 50), 0.05, 0.20, 30, 110)
    arr = np.array(img_bus, dtype=np.float32)
    xx = np.arange(512, dtype=np.float32)[None, :]
    # Tire tracks along each wheel path
    for lc in (128.0, 384.0):
        for off in (-62.0, 62.0):
            w = np.clip(1.0 - np.abs(xx - (lc + off)) / 28.0, 0.0, 1.0) * 0.42
            arr = arr * (1.0 - w[..., None]) + np.array([34.0, 32.0, 30.0]) * w[..., None]
        w_oil = np.clip(1.0 - np.abs(xx - lc) / 14.0, 0.0, 1.0) * 0.26
        arr = arr * (1.0 - w_oil[..., None]) + np.array([24.0, 23.0, 21.0]) * w_oil[..., None]
    # Dark slab expansion joints
    for yj in (0, 1, 2, 511, 512, 513):
        arr[yj, :, :] = arr[yj, :, :] * 0.35 + 14.0
    for xj in (0, 1, 2, 254, 255, 256, 509, 510, 511):
        arr[:, xj, :] = arr[:, xj, :] * 0.35 + 14.0
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(CACHE / "tx_bus.png")

    # 2. Weathered patched Bogotá asphalt (1024x1024)
    asph2 = Image.open(ASSETS / "asphalt_02.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    asph2 = ImageEnhance.Brightness(asph2).enhance(0.84)
    asph2 = ImageEnhance.Contrast(asph2).enhance(1.05)
    img_asph = add_blotches(asph2, rng, 38, (22, 22, 24), 0.06, 0.24, 40, 160)
    img_asph = add_blotches(img_asph, rng, 20, (175, 170, 160), 0.04, 0.12, 30, 110)
    img_asph.save(CACHE / "tx_asph.png")

    # 3. Rich Bogotá grass (grass_ground + sparse_grass + natural soil)
    g1 = Image.open(ASSETS / "grass_ground.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    g2 = Image.open(ASSETS / "sparse_grass.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    a1 = np.array(ImageEnhance.Color(ImageEnhance.Brightness(g1).enhance(1.08)).enhance(1.12), dtype=np.float32)
    a2 = np.array(ImageEnhance.Brightness(g2).enhance(1.12), dtype=np.float32)
    ag = a1 * 0.72 + a2 * 0.28
    ag *= np.array([0.82, 0.94, 0.66], dtype=np.float32)
    img_g = Image.fromarray(np.clip(ag, 0, 255).astype(np.uint8))
    img_g = add_blotches(img_g, rng, 26, (40, 56, 26), 0.08, 0.26, 30, 120)
    img_g = add_blotches(img_g, rng, 14, (118, 98, 62), 0.08, 0.28, 18, 70)
    img_g.save(CACHE / "tx_grass.png")

    # 4. Warm terracotta herringbone pavers
    hb = Image.open(ASSETS / "herringbone_pavement_03.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    hb = ImageEnhance.Color(ImageEnhance.Brightness(hb).enhance(2.1)).enhance(0.25)
    ahb = np.array(hb, dtype=np.float32) * np.array([0.69, 0.39, 0.26], dtype=np.float32)
    img_hb = Image.fromarray(np.clip(ahb, 0, 255).astype(np.uint8))
    img_hb = add_blotches(img_hb, rng, 45, (42, 30, 24), 0.08, 0.34, 24, 130)
    img_hb.save(CACHE / "tx_terra.png")


def ensure_textures() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    needed = ["fac_brick.png", "fac_conc.png", "fac_uni.png", "fac_house.png", "tx_bus.png", "tx_asph.png", "tx_grass.png", "tx_terra.png"]
    if all((CACHE / f).exists() for f in needed):
        return CACHE
    print("Synthesizing Bogotá procedural facade & road textures...")
    for kind, seed in (("brick", 101), ("conc", 202), ("uni", 303), ("house", 404)):
        make_facade(kind, seed).save(CACHE / f"fac_{kind}.png")
    make_road_textures()
    print(f"Saved procedural textures to {CACHE}")
    return CACHE


if __name__ == "__main__":
    ensure_textures()
