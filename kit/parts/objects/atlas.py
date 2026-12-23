"""Bake textures/street-objects.jpg, the one shared texture of every street object. Fully procedural, no photo input."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZE, PAD = 1024, 5
# name: x, y, w, h in pixels
CELLS = dict(
    steel=(0, 0, 128, 128), plastic=(128, 0, 128, 128), concrete=(256, 0, 128, 128), stone=(384, 0, 128, 128),
    red=(512, 0, 128, 128), iron=(640, 0, 128, 128), wood=(768, 0, 128, 128), black=(896, 0, 128, 128),
    perforated=(0, 128, 256, 256), charcoal=(256, 128, 256, 256), manhole=(512, 128, 256, 256), manhole_concrete=(768, 128, 256, 256),
    cover=(0, 384, 256, 256), grate=(256, 384, 256, 192), door=(512, 384, 192, 256), poster=(704, 384, 192, 288), stop=(896, 384, 128, 448),
    label_black=(0, 640, 256, 64), label_white=(0, 704, 256, 64), chevron=(256, 576, 64, 128), roof=(320, 576, 128, 128),
    clay=(256, 704, 128, 128), hedge=(384, 704, 128, 128), soil=(512, 640, 128, 128), poletop=(640, 672, 128, 96), cabinet=(768, 672, 128, 128),
    zinc=(0, 768, 128, 128), handle=(128, 768, 64, 64), hazard=(192, 768, 64, 128),
)

def uv(name):
    x, y, w, h = CELLS[name]
    return (x + PAD) / SIZE, (y + PAD) / SIZE, (x + w - PAD) / SIZE, (y + h - PAD) / SIZE

def bake(path):
    rng = np.random.default_rng(20261223); K = 3
    out = np.full((SIZE, SIZE, 3), 128.)
    font = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', s)

    def noise(w, h, gx, gy):
        small = rng.normal(size=(max(2, gy), max(2, gx)))
        return np.asarray(Image.fromarray(small.astype('float32')).resize((w, h), Image.BICUBIC))

    def swatch(name, rgb, fine=4, broad=5, streak=0):
        x, y, w, h = CELLS[name]
        n = fine * rng.normal(size=(h, w)) + broad * noise(w, h, 5, 5) + broad * .6 * noise(w, h, 17, 17) + streak * noise(w, h, 40, 3)
        out[y:y + h, x:x + w] = np.array(rgb, float) + n[..., None]

    def drawn(name, rgb, paint, fine=3, broad=5):
        """Draw at 3x inside the padded area, then add grain and dirt; the border repeats the edge."""
        x, y, w, h = CELLS[name]; iw, ih = w - 2 * PAD, h - 2 * PAD
        im = Image.new('RGB', (iw * K, ih * K), rgb); paint(ImageDraw.Draw(im), iw * K, ih * K)
        a = np.pad(np.asarray(im.resize((iw, ih), Image.LANCZOS), float), ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge')
        out[y:y + h, x:x + w] = a + (fine * rng.normal(size=(h, w)) + broad * noise(w, h, 7, 7))[..., None]

    swatch('steel', (165, 167, 168), 3, 4, 6); swatch('zinc', (128, 131, 133), 3, 5, 5); swatch('plastic', (64, 69, 66), 1.5, 1.2)
    swatch('concrete', (166, 162, 153), 7, 7); swatch('stone', (128, 124, 116), 8, 9); swatch('red', (158, 32, 29), 3, 8)
    swatch('iron', (56, 56, 56), 3, 2); swatch('black', (20, 20, 21), 2, 1); swatch('clay', (146, 78, 58), 5, 7)
    swatch('soil', (66, 48, 35), 10, 7); swatch('cabinet', (142, 146, 143), 4, 8, 4); swatch('handle', (30, 30, 30), 2, 1)
    swatch('poletop', (150, 152, 152), 3, 4); swatch('hedge', (58, 88, 38), 17, 13)

    def wood(d, w, h):
        for i in range(4): d.line([(0, i * h // 4), (w, i * h // 4)], fill=(52, 34, 25), width=5)
    drawn('wood', (104, 68, 46), wood, 6, 6)

    def holes(d, w, h, col=(35, 36, 37), lit=(198, 200, 201)):
        r, s = 6.3, 27
        for j in range(3, int(h / s) - 1):
            for i in range(int(w / s) + 1):
                cx, cy = i * s + (j % 2) * s / 2, j * s + 8
                d.ellipse((cx - r - 1, cy - r - 1, cx + r + 2, cy + r + 2), fill=lit); d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
        d.rectangle((0, 0, w, 12), fill=(196, 198, 199)); d.rectangle((0, h - 12, w, h), fill=(120, 122, 123))
    drawn('perforated', (160, 162, 163), holes)
    def dark(d, w, h):
        d.rectangle((0, int(h * .22), w, int(h * .38)), fill=(80, 80, 78)); d.line((0, int(h * .22), w, int(h * .22)), fill=(100, 100, 98), width=4)
        d.rectangle((0, 0, w, 10), fill=(82, 82, 80))
    drawn('charcoal', (52, 52, 52), dark, 4, 7)

    def ring(d, w, h, r, **k): d.ellipse((w / 2 - r * w, h / 2 - r * h, w / 2 + r * w, h / 2 + r * h), **k)
    def manhole(d, w, h):          # iron rim with raised blocks around a concrete-filled centre
        ring(d, w, h, .5, fill=(74, 72, 70)); ring(d, w, h, .485, outline=(118, 115, 110), width=5); ring(d, w, h, .335, fill=(50, 49, 48)); ring(d, w, h, .325, fill=(139, 134, 125))
        for i in range(44):
            a = i * 2 * np.pi / 44; c, s = np.cos(a), np.sin(a); p = [(w / 2 + (r * c - t * s) * w, h / 2 + (r * s + t * c) * h) for r, t in ((.375, -.012), (.445, -.012), (.445, .012), (.375, .012))]
            d.polygon(p, fill=(108, 105, 101))
        for i in range(6):
            a = i * np.pi / 3 + .3; x, y = w / 2 + .41 * w * np.cos(a), h / 2 + .41 * h * np.sin(a); d.ellipse((x - 12, y - 12, x + 12, y + 12), fill=(18, 18, 18))
    drawn('manhole', (74, 72, 70), manhole)
    def precast(d, w, h):          # concrete lid in a concrete collar, three lifting holes and a slot
        ring(d, w, h, .5, fill=(146, 141, 131)); ring(d, w, h, .315, fill=(52, 50, 47)); ring(d, w, h, .303, fill=(136, 131, 122))
        for a in (.5, 2.6, 4.7): x, y = w / 2 + .2 * w * np.cos(a), h / 2 + .2 * h * np.sin(a); d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=(38, 36, 34))
        d.rectangle((w / 2 - 38, h / 2 - 7, w / 2 + 38, h / 2 + 7), fill=(38, 36, 34))
        for s in (-1, 1): d.rectangle((w / 2 + s * .41 * w - 8, h / 2 - 34, w / 2 + s * .41 * w + 8, h / 2 + 34), fill=(60, 57, 53))
    drawn('manhole_concrete', (146, 141, 131), precast, 6, 7)
    def cover(d, w, h):
        d.rectangle((0, 0, w, h), fill=(84, 82, 79)); m = 26; d.rectangle((m, m, w - m, h - m), fill=(40, 39, 37)); m = 34; d.rectangle((m, m, w - m, h - m), fill=(148, 143, 134))
        for s in (.22, .78): d.rounded_rectangle((w * s - 12, h / 2 - 42, w * s + 12, h / 2 + 42), 10, fill=(34, 32, 30)); d.line((w * s, h / 2 - 34, w * s, h / 2 + 34), fill=(98, 92, 85), width=7)
    drawn('cover', (148, 143, 134), cover, 6, 6)
    def grate(d, w, h):
        d.rectangle((0, 0, w, h), fill=(88, 86, 81)); d.rectangle((24, 24, w - 24, h - 24), outline=(48, 46, 44), width=6)
        for j in range(3):
            for i in range(9):
                x, y = 62 + i * (w - 124) / 8, 52 + j * (h - 104) / 3; d.rounded_rectangle((x - 13, y + 8, x + 13, y + (h - 104) / 3 - 8), 9, fill=(12, 12, 12))
    drawn('grate', (88, 86, 81), grate, 5, 6)
    def door(d, w, h):
        d.rectangle((10, 10, w - 10, h - 10), outline=(92, 95, 93), width=6); d.line((w / 2, 10, w / 2, h - 10), fill=(92, 95, 93), width=6)
        for s in (.25, .75):
            for j in range(6): d.line((w * s - 70, 60 + j * 17, w * s + 70, 60 + j * 17), fill=(74, 77, 76), width=7)
        d.rectangle((w / 2 + 16, h * .5, w / 2 + 34, h * .5 + 62), fill=(46, 47, 47))
        for x, y, c in ((.12, .62, (210, 206, 192)), (.33, .7, (188, 172, 96)), (.66, .66, (205, 205, 200))): d.rectangle((w * x, h * y, w * x + 80, h * y + 96), fill=c)
    drawn('door', (146, 150, 146), door, 4, 8)
    def poster(d, w, h):           # invented cafe
        d.rectangle((0, 0, w, h), fill=(236, 178, 64)); d.ellipse((-140, h * .42, w + 140, h * 1.3), fill=(58, 104, 84)); d.ellipse((w * .2, h * .3, w * .8, h * .3 + w * .6), fill=(244, 238, 222))
        d.rounded_rectangle((w * .36, h * .42, w * .62, h * .56), 22, fill=(120, 62, 38)); d.arc((w * .56, h * .43, w * .72, h * .53), -90, 90, fill=(120, 62, 38), width=16)
        d.text((w / 2, h * .13), 'CAFÉ', font=font(118), fill=(74, 40, 30), anchor='mm'); d.text((w / 2, h * .23), 'NUBECITA', font=font(82), fill=(74, 40, 30), anchor='mm')
        d.text((w / 2, h * .84), 'Buenos días,', font=font(58), fill=(244, 238, 222), anchor='mm'); d.text((w / 2, h * .92), 'vecinos', font=font(58), fill=(244, 238, 222), anchor='mm')
    drawn('poster', (236, 178, 64), poster, 1, 1)
    def stop(d, w, h):             # yellow code cap, blue field with a bus pictogram, route list. The code is invented.
        d.rectangle((0, 0, w, h * .1), fill=(240, 176, 32)); d.text((w / 2, h * .052), '000X00', font=font(66), fill=(36, 40, 60), anchor='mm')
        d.rectangle((0, h * .1, w, h * .5), fill=(24, 92, 172)); d.rounded_rectangle((w * .15, h * .15, w * .85, h * .33), 14, fill=(240, 242, 244))
        d.rounded_rectangle((w * .23, h * .2, w * .77, h * .275), 12, fill=(28, 32, 40)); d.rectangle((w * .28, h * .213, w * .72, h * .24), fill=(214, 224, 232))
        for x in (.35, .65): d.ellipse((w * x - 18, h * .275 - 14, w * x + 18, h * .275 + 22), fill=(28, 32, 40))
        d.text((w * .15, h * .39), 'Parada', font=font(54), fill=(255, 255, 255), anchor='lm'); d.text((w * .15, h * .44), 'de bus', font=font(44), fill=(255, 255, 255), anchor='lm')
        d.rectangle((0, h * .5, w, h), fill=(196, 199, 201)); cols = ((24, 92, 172), (232, 112, 32), (24, 92, 172), (118, 62, 142), (24, 92, 172), (232, 112, 32), (60, 140, 76))
        for i, c in enumerate(cols):
            y = h * (.52 + i * .066); d.rounded_rectangle((w * .07, y, w * .35, y + h * .05), 8, fill=c); d.rectangle((w * .4, y + 12, w * (.93 - .06 * (i % 3)), y + 24), fill=(92, 95, 100)); d.rectangle((w * .4, y + 40, w * (.8 + .04 * (i % 3)), y + 50), fill=(136, 139, 143))
    drawn('stop', (24, 92, 172), stop, 1, 1)
    def label(text, bg, fg):
        def f(d, w, h): d.text((w / 2, h / 2), text, font=font(88 if len(text) < 13 else 66), fill=fg, anchor='mm')
        return f
    drawn('label_black', (24, 24, 25), label('NO RECICLABLES', 0, (222, 222, 218)), 2, 2); drawn('label_white', (226, 226, 221), label('RECICLABLES', 0, (44, 46, 48)), 2, 2)
    def chevron(d, w, h):
        for j in range(-1, 4):
            y = j * h / 3
            d.polygon([(0, y), (w / 2, y + 60), (w, y), (w, y + 62), (w / 2, y + 122), (0, y + 62)], fill=(196, 36, 32))
    drawn('chevron', (232, 230, 224), chevron, 2, 2)
    def hazard(d, w, h):           # hand-painted black spiral of the concrete bollards
        for j in range(-1, 4): y = j * h / 3; d.polygon([(0, y + 70), (w, y), (w, y + 46), (0, y + 116)], fill=(44, 45, 48))
    drawn('hazard', (214, 213, 206), hazard, 4, 5)
    def roof(d, w, h):
        d.rectangle((0, 0, w, h), fill=(228, 230, 228))
    drawn('roof', (228, 230, 228), roof, 2, 4)
    Image.fromarray(np.clip(out, 0, 255).astype('uint8')).save(path, quality=93, subsampling=0)

if __name__ == '__main__':
    p = Path(__file__).parent / 'textures'; p.mkdir(exist_ok=True); bake(p / 'street-objects.jpg')
