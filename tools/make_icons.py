"""Cautious Giggle icon pair: app (rising candlesticks) and Set Up (install arrow), one dark tile.

    python3 tools/make_icons.py assets      # writes assets/app_1024.png and assets/setup_1024.png
The app uses assets/icon_1024.png (copy app_1024.png over it). Build the .icns with sips + iconutil.
"""
import sys
from PIL import Image, ImageDraw, ImageFilter

OUT = sys.argv[1]
SS = 2                       # supersample for smooth edges
N = 1024 * SS
S = lambda v: int(round(v * SS))  # noqa: E731

# macOS Big Sur+ grid: 824 px tile centred in 1024, ~185 px corner radius
TILE = (S(100), S(100), S(924), S(924))
RAD = S(186)

TOP, BOT = (24, 36, 56), (11, 17, 29)          # navy gradient
UP = (46, 214, 160)                              # emerald
UP_HI = (120, 240, 200)
DOWN = (92, 108, 134)                            # muted slate
GOLD = (236, 196, 106)


def tile_base() -> Image.Image:
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    # shadow
    sh = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((TILE[0], TILE[1] + S(14), TILE[2], TILE[3] + S(14)), RAD, fill=(0, 0, 0, 120))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(S(18))))
    # gradient body
    grad = Image.new("RGBA", (N, N))
    gd = ImageDraw.Draw(grad)
    for y in range(N):
        t = min(1, max(0, (y - TILE[1]) / (TILE[3] - TILE[1])))
        gd.line([(0, y), (N, y)], fill=tuple(int(TOP[i] + (BOT[i] - TOP[i]) * t) for i in range(3)) + (255,))
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).rounded_rectangle(TILE, RAD, fill=255)
    img.paste(grad, (0, 0), mask)
    # soft top glow + hairline border
    glow = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((S(160), S(20), S(864), S(420)), fill=(90, 140, 200, 38))
    glow = glow.filter(ImageFilter.GaussianBlur(S(70)))
    gm = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    gm.paste(glow, (0, 0), mask)
    img.alpha_composite(gm)
    over(img, lambda d: d.rounded_rectangle(TILE, RAD, outline=(255, 255, 255, 22), width=S(3)))
    return img, mask


def over(img, fn):
    """Draw translucent shapes on their own layer, then blend (ImageDraw on RGBA overwrites alpha)."""
    lay = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    fn(ImageDraw.Draw(lay))
    img.alpha_composite(lay)


def glow_layer(draw_fn, color, blur, mask):
    lay = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(lay), color)
    lay = lay.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    out.paste(lay, (0, 0), mask)
    return out


def candles(d: ImageDraw.ImageDraw, override=None):
    # x centre, body top, body bottom, wick top, wick bottom, up?
    cs = [(300, 560, 700, 520, 740, True),
          (420, 600, 680, 570, 720, False),
          (540, 450, 610, 410, 650, True),
          (660, 380, 500, 340, 540, True),
          (780, 270, 420, 230, 460, True)]
    bw, ww = 64, 10
    for x, bt, bb, wt, wb, up in cs:
        col = override or (UP if up else DOWN)
        d.rounded_rectangle((S(x - ww / 2), S(wt), S(x + ww / 2), S(wb)), S(ww / 2), fill=col)
        d.rounded_rectangle((S(x - bw / 2), S(bt), S(x + bw / 2), S(bb)), S(10), fill=col)


def app_icon():
    img, mask = tile_base()
    # faint grid
    over(img, lambda d: [d.line([(S(190), S(y)), (S(834), S(y))], fill=(255, 255, 255, 16), width=S(2))
                         for y in (330, 480, 630, 780)])
    img.alpha_composite(glow_layer(lambda dd, c: candles(dd, (*UP, 150)), None, S(26), mask))
    candles(ImageDraw.Draw(img))
    # top highlight on the up candles
    over(img, lambda hd: [hd.rounded_rectangle((S(x - 24), S(bt + 10), S(x - 12), S(bt + 70)), S(6), fill=(*UP_HI, 110))
                          for x, bt in ((300, 560), (540, 450), (660, 380), (780, 270))])
    return img


def setup_icon():
    img, mask = tile_base()
    d = ImageDraw.Draw(img)

    def arrow(dd, col):
        # tray first: a rounded box with its top cut away (cut only clears this layer)
        t = S(46)
        dd.rounded_rectangle((S(272), S(560), S(752), S(784)), S(78), outline=col, width=t)
        dd.rectangle((S(272) + t, S(530), S(752) - t, S(700)), fill=(0, 0, 0, 0))
        for x in (272 + 23, 752 - 23):                       # round the open ends
            dd.ellipse((S(x) - t // 2, S(640) - t // 2, S(x) + t // 2, S(640) + t // 2), fill=col)
        dd.rectangle((S(272), S(640), S(752), S(700)), fill=(0, 0, 0, 0))
        dd.rectangle((S(272), S(640), S(272) + t, S(700)), fill=col)
        dd.rectangle((S(752) - t, S(640), S(752), S(700)), fill=col)
        # arrow: rounded stem, chevron head of the same stroke weight
        w = S(70)
        dd.line([(S(512), S(240)), (S(512), S(600))], fill=col, width=w)
        dd.line([(S(392), S(482)), (S(512), S(602)), (S(632), S(482))], fill=col, width=w, joint="curve")
        for x, y in ((512, 240), (392, 482), (632, 482), (512, 602)):
            dd.ellipse((S(x) - w // 2, S(y) - w // 2, S(x) + w // 2, S(y) + w // 2), fill=col)

    img.alpha_composite(glow_layer(lambda dd, c: arrow(dd, (*UP, 150)), None, S(26), mask))
    over(img, lambda dd: arrow(dd, UP))
    return img


for name, fn in (("app", app_icon), ("setup", setup_icon)):
    im = fn().resize((1024, 1024), Image.LANCZOS)
    im.save(f"{OUT}/{name}_1024.png")
    print("wrote", f"{OUT}/{name}_1024.png")
