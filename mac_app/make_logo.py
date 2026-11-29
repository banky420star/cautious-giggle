"""Cautious Giggle logo: a smiling chart. Two candlesticks are the eyes, a rising price line is the grin, on a
deep teal tile with a soft gold glow. Original artwork drawn in code (no fonts, no outside images).

    python3 mac_app/make_logo.py mac_app/build      # logo_1024.png, logo_mark.png (no tile), AppIcon.icns
"""
from __future__ import annotations

import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter

OUT = sys.argv[1] if len(sys.argv) > 1 else "build"
SS = 4
N = 1024 * SS
S = lambda v: int(round(v * SS))  # noqa: E731

TOP, BOT = (18, 74, 82), (6, 26, 38)           # teal -> ink
GLOW = (255, 196, 92)
UP, UP_HI = (70, 228, 168), (170, 255, 222)    # mint candle
DOWN = (255, 122, 110)                          # coral candle
LINE = (255, 214, 120)                          # gold grin
WHITE = (240, 250, 248)


def gradient(w, h, a, b):
    g = Image.new("RGB", (1, h))
    for y in range(h):
        t = y / (h - 1)
        g.putpixel((0, y), tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3)))
    return g.resize((w, h))


def mark(draw: ImageDraw.ImageDraw, ox=0, oy=0, k=1.0):
    P = lambda x, y: (ox + S(x * k), oy + S(y * k))  # noqa: E731
    # eyes: two candlesticks, left up (mint), right a little "wink" (coral, shorter)
    for cx, top, bot, body_t, body_b, col in ((372, 250, 520, 300, 460, UP), (652, 300, 500, 340, 440, DOWN)):
        draw.line([P(cx, top), P(cx, bot)], fill=col, width=S(14 * k))
        x0, y0 = P(cx - 44, body_t)
        x1, y1 = P(cx + 44, body_b)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=S(18 * k), fill=col)
    # highlight on the mint candle
    x0, y0 = P(340, 312)
    x1, y1 = P(356, 420)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=S(8 * k), fill=UP_HI)
    # grin: a price line that dips and then climbs, ending in an up arrow
    import math
    a, c, b = (250, 640), (470, 820), (742, 598)              # quadratic Bezier: dip, then climb
    pts = [((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * c[0] + t * t * b[0],
            (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * c[1] + t * t * b[1]) for t in (i / 60 for i in range(61))]
    w = 40 * k
    for p in pts:                                             # round brush along the curve: smooth, even width
        q = P(*p)
        r = S(w / 2)
        draw.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=LINE)
    # arrow head along the curve's end direction
    dx, dy = b[0] - c[0], b[1] - c[1]
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    px, py = -uy, ux
    tip = (b[0] + ux * 70, b[1] + uy * 70)
    base = (b[0] - ux * 10, b[1] - uy * 10)
    draw.polygon([P(*tip), P(base[0] + px * 58, base[1] + py * 58), P(base[0] - px * 58, base[1] - py * 58)], fill=LINE)


def tile() -> Image.Image:
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    box = (S(100), S(100), S(924), S(924))
    rad = S(186)
    sh = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((box[0], box[1] + S(16), box[2], box[3] + S(16)), rad, fill=(0, 0, 0, 130))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(S(20))))
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, rad, fill=255)
    face = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    face.paste(gradient(N, N, TOP, BOT), (0, 0))
    glow = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((S(250), S(470), S(830), S(900)), fill=GLOW + (70,))
    face.alpha_composite(glow.filter(ImageFilter.GaussianBlur(S(110))))
    # faint chart grid
    gd = ImageDraw.Draw(face)
    for y in range(260, 860, 120):
        gd.line([(S(140), S(y)), (S(884), S(y))], fill=(255, 255, 255, 9), width=S(3))
    mark(gd)
    # glossy top edge
    hi = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(hi).rounded_rectangle((box[0] + S(6), box[1] + S(6), box[2] - S(6), box[1] + S(220)), rad - S(10),
                                         fill=(255, 255, 255, 22))
    face.alpha_composite(hi.filter(ImageFilter.GaussianBlur(S(30))))
    face.putalpha(Image.composite(face.getchannel("A"), Image.new("L", (N, N), 0), mask))
    img.alpha_composite(face)
    ImageDraw.Draw(img).rounded_rectangle(box, rad, outline=(255, 255, 255, 40), width=S(4))
    return img.resize((1024, 1024), Image.LANCZOS)


def bare_mark() -> Image.Image:
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    mark(ImageDraw.Draw(img), ox=-S(190), oy=-S(170), k=1.0)
    return img.crop((0, 0, S(700), S(640))).resize((700, 640), Image.LANCZOS)


def main():
    os.makedirs(OUT, exist_ok=True)
    big = tile()
    big.save(os.path.join(OUT, "logo_1024.png"))
    bare_mark().save(os.path.join(OUT, "logo_mark.png"))
    iconset = os.path.join(OUT, "AppIcon.iconset")
    os.makedirs(iconset, exist_ok=True)
    for s in (16, 32, 128, 256, 512):
        big.resize((s, s), Image.LANCZOS).save(os.path.join(iconset, f"icon_{s}x{s}.png"))
        big.resize((s * 2, s * 2), Image.LANCZOS).save(os.path.join(iconset, f"icon_{s}x{s}@2x.png"))
    subprocess.run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(OUT, "AppIcon.icns")], check=True)
    print("logo written to", OUT)


if __name__ == "__main__":
    main()
