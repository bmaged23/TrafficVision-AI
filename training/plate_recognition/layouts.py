"""Synthetic licence-plate crop generator for OCR training.

Draws plates in several country-style layouts (EU, UK, US, Brazil, India, Turkey, generic),
then degrades them like a real detector crop (perspective, blur, low resolution, noise,
night, glare, JPEG). The label is the plate text without spaces, dashes or dots.

Layouts are *styled imitations* built from generic fonts, not exact official plate designs.

Usage:  python -m training.plate_recognition.layouts --out DIR --n 200 --seed 1 [--fonts DIR]
"""

import argparse
import csv
import glob
import math
import os
import random
import string

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONTS = [
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf",
    "/usr/share/fonts/truetype/croscore/Cousine-Bold.ttf",
    "/usr/share/fonts/truetype/open-sans/OpenSans-Bold.ttf",
    "/usr/share/fonts/truetype/lato/Lato-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/fonts-go/Go-Bold.ttf",
    "/usr/share/fonts/opentype/cabin/Cabin-Bold.otf",
]
LET = string.ascii_uppercase
DIG = string.digits
STATES = [
    "CALIFORNIA",
    "TEXAS",
    "FLORIDA",
    "OHIO",
    "NEVADA",
    "ARIZONA",
    "OREGON",
    "UTAH",
    "GEORGIA",
    "COLORADO",
    "NEW YORK",
    "VIRGINIA",
]


def pick(rng, chars, n):
    return "".join(rng.choice(chars) for _ in range(n))


def lets(excl=""):
    return "".join(c for c in LET if c not in excl)


# ---- text patterns: return (lines_to_draw, label) ------------------------------------------
def t_de(r):
    a = pick(r, LET, r.choice([1, 2, 3]))
    b = pick(r, LET, r.choice([1, 2]))
    n = pick(r, DIG, r.choice([2, 3, 4]))
    return [f"{a} {b} {n}"], a + b + n


def t_fr(r):
    a = pick(r, lets("IOUSW"), 2)
    n = pick(r, DIG, 3)
    b = pick(r, lets("IOUSW"), 2)
    return [f"{a}-{n}-{b}"], a + n + b


def t_it(r):
    a = pick(r, lets("IOQU"), 2)
    n = pick(r, DIG, 3)
    b = pick(r, lets("IOQU"), 2)
    return [f"{a} {n} {b}"], a + n + b


def t_es(r):
    n = pick(r, DIG, 4)
    b = pick(r, "BCDFGHJKLMNPRSTVWXYZ", 3)
    return [f"{n} {b}"], n + b


def t_pl(r):
    a = pick(r, lets("BDIOZ"), r.choice([2, 3]))
    b = pick(r, DIG + lets("BDIOZ"), r.choice([4, 5]))
    return [f"{a} {b}"], a + b


def t_nl(r):
    c = r.choice(["LLDDDL", "DDLLLD", "DLLDDD", "LLDDLL"])
    s = "".join(r.choice("BDFGHJKLNPRSTVXZ") if x == "L" else r.choice(DIG) for x in c)
    return [f"{s[:2]}-{s[2:4]}-{s[4:]}"], s


def t_uk(r):
    a = pick(r, lets("IQZ"), 2)
    n = pick(r, DIG, 2)
    b = pick(r, lets("IQ"), 3)
    return [f"{a}{n} {b}"], a + n + b


def t_tr(r):
    n = r.choice(["0", "1", "2", "3", "4", "5", "6", "7", "8"]) + r.choice(DIG)
    a = pick(r, lets("QWX"), r.choice([1, 2, 3]))
    m = pick(r, DIG, r.choice([2, 3, 4]))
    return [f"{n} {a} {m}"], n + a + m


def t_us(r):
    f = r.choice(
        [
            "LLL DDDD",
            "DLLL DDD",
            "DDD LLL",
            "LLL-DDDD",
            "LL DDDD",
            "DLLLDDD",
            "LLLL DDD",
            "LDL DDDD",
            "LLDDDD",
            "LLL DDD",
        ]
    )
    s = "".join(
        r.choice(LET) if x == "L" else r.choice(DIG) if x == "D" else x for x in f
    )
    return [s], "".join(c for c in s if c.isalnum())


def t_br(r):
    if r.random() < 0.6:
        s = pick(r, LET, 3) + r.choice(DIG) + r.choice(LET) + pick(r, DIG, 2)
        return [s], s
    a = pick(r, LET, 3)
    n = pick(r, DIG, 4)
    return [f"{a}-{n}"], a + n


def t_in(r):
    st = pick(r, LET, 2)
    d = pick(r, DIG, 2)
    s = pick(r, LET, r.choice([1, 2]))
    n = pick(r, DIG, 4)
    if r.random() < 0.22:
        return [st + d, s + n], st + d + s + n
    return [f"{st}{d}{s}{n}"], st + d + s + n


def t_gen(r):
    n = r.randint(5, 8)
    k = r.randint(1, n - 2)
    s = (
        pick(r, LET, k) + pick(r, DIG, n - k)
        if r.random() < 0.5
        else "".join(r.choice(LET + DIG) for _ in range(n))
    )
    if r.random() < 0.3 and len(s) > 4:
        cut = r.randint(2, len(s) - 2)
        return [s[:cut] + " " + s[cut:]], s
    if r.random() < 0.12:
        return [s[: len(s) // 2], s[len(s) // 2 :]], s
    return [s], s


WHITE = ((245, 245, 242), (235, 235, 230), (250, 250, 250), (225, 228, 232))
YELLOW = ((250, 200, 20), (240, 190, 30), (255, 210, 60))
BLUE_EU = (0, 51, 153)
# name, weight, text fn, base (w,h), bg palette, text colours, strip, border
LAYOUTS = [
    {
        "n": "de",
        "w": 8,
        "t": t_de,
        "size": (520, 110),
        "bg": WHITE,
        "fg": ((15, 15, 15),),
        "strip": "D",
    },
    {
        "n": "fr",
        "w": 5,
        "t": t_fr,
        "size": (520, 110),
        "bg": WHITE,
        "fg": ((15, 15, 15),),
        "strip": "F",
        "strip2": True,
    },
    {
        "n": "it",
        "w": 4,
        "t": t_it,
        "size": (520, 110),
        "bg": WHITE,
        "fg": ((15, 15, 15),),
        "strip": "I",
    },
    {
        "n": "es",
        "w": 4,
        "t": t_es,
        "size": (520, 110),
        "bg": WHITE,
        "fg": ((15, 15, 15),),
        "strip": "E",
    },
    {
        "n": "pl",
        "w": 4,
        "t": t_pl,
        "size": (520, 114),
        "bg": WHITE,
        "fg": ((20, 20, 20),),
        "strip": "PL",
    },
    {
        "n": "nl",
        "w": 3,
        "t": t_nl,
        "size": (520, 110),
        "bg": YELLOW,
        "fg": ((10, 10, 10),),
        "strip": "NL",
    },
    {
        "n": "uk_rear",
        "w": 7,
        "t": t_uk,
        "size": (520, 111),
        "bg": YELLOW,
        "fg": ((10, 10, 10),),
        "strip": None,
    },
    {
        "n": "uk_front",
        "w": 4,
        "t": t_uk,
        "size": (520, 111),
        "bg": WHITE,
        "fg": ((10, 10, 10),),
        "strip": None,
    },
    {
        "n": "tr",
        "w": 6,
        "t": t_tr,
        "size": (520, 110),
        "bg": WHITE,
        "fg": ((15, 15, 15),),
        "strip": "TR",
    },
    {
        "n": "us",
        "w": 14,
        "t": t_us,
        "size": (380, 190),
        "bg": WHITE + ((235, 240, 250), (250, 245, 225)),
        "fg": ((20, 40, 120), (130, 20, 20), (15, 15, 15), (20, 90, 40), (40, 40, 40)),
        "strip": None,
        "us": True,
    },
    {
        "n": "br",
        "w": 9,
        "t": t_br,
        "size": (400, 130),
        "bg": WHITE,
        "fg": ((15, 15, 15), (20, 30, 90)),
        "strip": None,
        "br": True,
    },
    {
        "n": "in",
        "w": 9,
        "t": t_in,
        "size": (500, 120),
        "bg": WHITE + YELLOW,
        "fg": ((10, 10, 10),),
        "strip": "IND",
        "two": True,
    },
    {
        "n": "gen",
        "w": 14,
        "t": t_gen,
        "size": (440, 120),
        "bg": WHITE + YELLOW + (((20, 20, 20),) * 1) + (((10, 50, 120),) * 1),
        "fg": ((15, 15, 15), (245, 245, 245), (230, 230, 230)),
        "strip": None,
    },
]


def load_fonts(font_dir):
    paths = (
        glob.glob(os.path.join(font_dir, "*.[to]tf"))
        if font_dir
        else [p for p in DEFAULT_FONTS if os.path.exists(p)]
    )
    if not paths:
        raise SystemExit("no fonts found")
    return paths


def render_text(lines, box, font_path, colour, rng, shadow=True):
    """Draw 1-2 lines of text into box=(x0,y0,x1,y1) on a transparent layer."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    layer = Image.new("L", (bw, bh), 0)
    n = len(lines)
    lh = bh / n
    for i, ln in enumerate(lines):
        size = 200
        f = ImageFont.truetype(font_path, size)
        track = rng.uniform(0, 0.10) * size
        mask = Image.new("L", (int(len(ln) * size * 1.3 + 40), int(size * 1.6)), 0)
        d = ImageDraw.Draw(mask)
        x = 10
        for ch in ln:
            d.text((x, 10), ch, font=f, fill=255)
            x += f.getlength(ch) + (track if ch not in " " else track * 0.6)
        bb = mask.getbbox()
        if not bb:
            continue
        mask = mask.crop(bb)
        th = lh * rng.uniform(0.62, 0.82)
        tw = mask.width * th / mask.height * rng.uniform(0.85, 1.1)
        tw = min(tw, bw * 0.96)
        mask = mask.resize((max(1, int(tw)), max(1, int(th))), Image.LANCZOS)
        layer.paste(
            mask,
            (
                int((bw - mask.width) / 2 + rng.uniform(-0.02, 0.02) * bw),
                int(i * lh + (lh - mask.height) / 2 + rng.uniform(-0.04, 0.04) * lh),
            ),
        )
    return layer


def make_plate(rng, fonts):
    L = rng.choices(LAYOUTS, weights=[layout["w"] for layout in LAYOUTS])[0]
    lines, label = L["t"](rng)
    W, H = L["size"]
    if len(lines) == 2 and L["n"] == "gen":
        H = int(H * 1.6)
    if len(lines) == 2 and L["n"] == "in":
        H = int(H * 1.7)
        W = int(W * 0.65)
    bg = rng.choice(L["bg"])
    fg = rng.choice(L["fg"])
    if bg == (20, 20, 20) and fg == (15, 15, 15):
        fg = (240, 240, 240)
    if bg == (10, 50, 120) and fg == (15, 15, 15):
        fg = (245, 245, 245)
    if sum(bg) > 600 and sum(fg) > 500:
        fg = (15, 15, 15)
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    m = int(H * rng.uniform(0.04, 0.09))
    x0, y0, x1, y1 = m, m, W - m, H - m
    d.rounded_rectangle(
        (1, 1, W - 2, H - 2),
        radius=int(H * 0.08),
        outline=(20, 20, 20),
        width=max(2, int(H * rng.uniform(0.02, 0.05))),
    )
    if L.get("strip"):
        sw = int(W * rng.uniform(0.085, 0.11))
        d.rectangle((3, 3, sw, H - 4), fill=BLUE_EU)
        cx = sw / 2
        cy = H * 0.38
        r = H * 0.22
        for k in range(12):
            a = k * math.pi / 6
            d.ellipse(
                (
                    cx + r * math.cos(a) - 2,
                    cy + r * math.sin(a) - 2,
                    cx + r * math.cos(a) + 2,
                    cy + r * math.sin(a) + 2,
                ),
                fill=(255, 210, 0),
            )
        d.text(
            (cx, H * 0.82),
            L["strip"],
            font=ImageFont.truetype(fonts[0], max(8, int(H * 0.2))),
            fill=(255, 255, 255),
            anchor="mm",
        )
        x0 = sw + int(W * 0.02)
        if L.get("strip2"):
            d.rectangle((W - sw // 2 - 3, 3, W - 4, H - 4), fill=BLUE_EU)
            x1 = W - sw // 2 - int(W * 0.02)
    if L.get("us"):
        d.text(
            (W / 2, H * 0.13),
            rng.choice(STATES),
            font=ImageFont.truetype(rng.choice(fonts), int(H * 0.15)),
            fill=fg,
            anchor="mm",
        )
        y0 = int(H * 0.24)
        y1 = int(H * 0.9)
    if L.get("br"):
        d.rectangle((3, 3, W - 4, int(H * 0.22)), fill=(0, 60, 150))
        d.text(
            (W / 2, H * 0.12),
            "BRASIL",
            font=ImageFont.truetype(fonts[2], int(H * 0.15)),
            fill=(255, 255, 255),
            anchor="mm",
        )
        y0 = int(H * 0.25)
    if L.get("strip") == "IND":
        pass
    layer = render_text(lines, (x0, y0, x1, y1), rng.choice(fonts), fg, rng)
    arr = np.asarray(im).astype(np.float32)
    a = np.zeros((H, W), np.float32)
    a[y0 : y0 + layer.height, x0 : x0 + layer.width] = (
        np.asarray(layer, dtype=np.float32) / 255
    )
    if rng.random() < 0.55:  # embossed shadow
        sh = np.roll(np.roll(a, 2, 0), 2, 1) * 0.35
        arr = arr * (1 - sh[..., None] * 0.6) + sh[..., None] * 60
    arr = arr * (1 - a[..., None]) + np.array(fg, np.float32) * a[..., None]
    if rng.random() < 0.5:  # wear / dirt: low-frequency brightness noise
        nz = cv2.GaussianBlur(
            np.random.default_rng(rng.randint(0, 1 << 30))
            .normal(0, 1, (H, W))
            .astype(np.float32),
            (0, 0),
            H * 0.25,
        )
        arr *= 1 + nz[..., None] * rng.uniform(0.08, 0.25) / (nz.std() + 1e-6) * 0.5
    return np.clip(arr, 0, 255).astype(np.uint8), label, L["n"]


TESTLIKE_SHARE = 0.0  # share of crops made to look like sharp, higher-resolution, darker, more rotated test crops (0 = original behaviour)


def degrade(plate, rng, nprng):
    tl = TESTLIKE_SHARE > 0 and rng.random() < TESTLIKE_SHARE
    H, W = plate.shape[:2]
    pad = int(max(H, W) * 0.5)
    # car-body background
    base = np.array([rng.randint(10, 200)] * 3, np.float32) + np.array(
        [rng.randint(-25, 25) for _ in range(3)], np.float32
    )
    body = np.ones((H + 2 * pad, W + 2 * pad, 3), np.float32) * base
    grad = np.linspace(-1, 1, body.shape[0])[:, None, None] * rng.uniform(-30, 30)
    body += grad
    body += nprng.normal(0, rng.uniform(2, 10), body.shape).astype(np.float32)
    body = np.clip(body, 0, 255).astype(np.uint8)
    body[pad : pad + H, pad : pad + W] = plate
    h2, w2 = body.shape[:2]
    # perspective + rotation about the plate centre
    src = np.float32([[pad, pad], [pad + W, pad], [pad + W, pad + H], [pad, pad + H]])

    def j(s):
        return rng.uniform(-s, s)

    sx = W * rng.choice([0.02, 0.06, 0.12])
    sy = H * rng.choice([0.03, 0.1, 0.2])
    dst = src + np.float32([[j(sx), j(sy)] for _ in range(4)])
    th = math.radians(max(-22, min(22, rng.gauss(0, 9 if tl else 4))))
    c = src.mean(0)
    R = np.array(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], np.float32
    )
    dst = (dst - c) @ R.T + c
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(
        body,
        M,
        (w2, h2),
        borderMode=cv2.BORDER_CONSTANT
        if (tl and rng.random() < 0.5)
        else cv2.BORDER_REPLICATE,
    )
    x_min, y_min = dst.min(0)
    x_max, y_max = dst.max(0)
    bw, bh = x_max - x_min, y_max - y_min

    def mx():
        return rng.uniform(-0.03, 0.22) * bw

    def my():
        return rng.uniform(-0.03, 0.35) * bh  # detector-box looseness

    cx0, cx1 = int(max(0, x_min - mx())), int(min(w2, x_max + mx()))
    cy0, cy1 = int(max(0, y_min - my())), int(min(h2, y_max + my()))
    crop = warped[cy0:cy1, cx0:cx1]
    # final resolution (log-uniform plate height 18..110 px)
    ph = math.exp(rng.uniform(math.log(45 if tl else 18), math.log(260 if tl else 110)))
    s = ph / max(1, bh)
    nw, nh = max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))
    crop = cv2.resize(
        crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    ).astype(np.float32)
    if rng.random() < (0.25 if tl else 0.6):
        crop = cv2.GaussianBlur(
            crop, (0, 0), rng.uniform(0.2, 0.8) if tl else rng.uniform(0.3, 1.3)
        )
    if rng.random() < 0.15:  # motion blur
        k = rng.randint(3, max(4, int(nw * 0.07)))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        Rm = cv2.getRotationMatrix2D(
            (k / 2 - 0.5, k / 2 - 0.5), rng.uniform(-30, 30), 1
        )
        ker = cv2.warpAffine(ker, Rm, (k, k))
        ker /= max(ker.sum(), 1e-6)
        crop = cv2.filter2D(crop, -1, ker)
    mode = rng.random()
    if mode < (0.3 if tl else 0.2):  # night
        crop = crop * rng.uniform(0.18, 0.5) + np.array(
            [rng.uniform(0, 12), rng.uniform(0, 8), rng.uniform(0, 5)], np.float32
        )
    elif mode < (0.38 if tl else 0.3):  # glare
        yy, xx = np.mgrid[0:nh, 0:nw]
        cxg, cyg = rng.uniform(0, nw), rng.uniform(0, nh)
        g = np.exp(-(((xx - cxg) / (nw * 0.3)) ** 2 + ((yy - cyg) / (nh * 0.6)) ** 2))
        crop = crop + g[..., None] * rng.uniform(30, 80)
    elif mode < (0.46 if tl else 0.4):  # shadow band
        yy = np.arange(nh)[:, None]
        crop = (
            crop
            * np.where(yy > nh * rng.uniform(0.3, 0.8), rng.uniform(0.55, 0.8), 1)[
                ..., None
            ]
        )
    crop = (
        (crop - 128) * rng.uniform(0.55, 1.25)
        + 128
        + (rng.uniform(-45, 25) if tl else rng.uniform(-25, 25))
    )  # contrast / brightness
    if rng.random() < 0.3:
        crop = crop * np.array(
            [rng.uniform(0.85, 1.1), 1, rng.uniform(0.85, 1.1)], np.float32
        )  # colour cast
    crop = crop + nprng.normal(0, rng.uniform(0, 10), crop.shape).astype(np.float32)
    crop = np.clip(crop, 0, 255).astype(np.uint8)
    _ok, enc = cv2.imencode(
        ".jpg",
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 95) if tl else rng.randint(25, 95)],
    )
    crop = cv2.imdecode(enc, 1)
    if rng.random() < (0.6 if tl else 0.35):
        crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return crop


def legible(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return (
        g.std() >= 22
        and (g > 245).mean() < 0.35
        and (g < 8).mean() < 0.6
        and min(g.shape) >= 14
    )


def gen_one(idx, seed, fonts):
    for attempt in range(8):  # regenerate crops that came out washed-out or flat
        rng = random.Random((seed * 1_000_003 + idx) * 17 + attempt)
        nprng = np.random.default_rng((seed * 1_000_003 + idx) * 17 + attempt)
        plate, label, layout = make_plate(rng, fonts)
        im = degrade(plate[..., ::-1].copy(), rng, nprng)
        if legible(im):
            break
    return im, label, layout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fonts", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--testlike", type=float, default=0.0)
    a = ap.parse_args()
    TESTLIKE_SHARE = a.testlike
    os.makedirs(a.out, exist_ok=True)
    fonts = load_fonts(a.fonts)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "text", "layout"])
        for i in range(a.start, a.start + a.n):
            im, lab, lay = gen_one(i, a.seed, fonts)
            fn = f"{i:07d}.jpg"
            cv2.imwrite(os.path.join(a.out, fn), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            w.writerow([fn, lab, lay])
    print("wrote", a.n, "plates to", a.out)
