"""v4 synthetic plate generator: many 'camera looks' (soft, defocused, motion-blurred, low-res, rotated), blue-background plates.

Reuses layouts and text patterns from synth_plates.py; replaces the degradation step.
Usage:  python -m training.plate_recognition.generate --out DIR --n 1000 --seed 1 [--fonts DIR]
"""

import argparse
import csv
import math
import os
import random

import cv2
import numpy as np
from training.plate_recognition import layouts as S

# camera looks and their shares: sharp, soft (defocus), motion blur, low-res then upscaled, heavy compression + soft
LOOKS = [
    ("sharp", 0.14),
    ("soft", 0.32),
    ("motion", 0.12),
    ("lowres", 0.24),
    ("compressed", 0.18),
]
BLUE = (10, 50, 120)


def degrade4(plate, rng, nprng):
    look = rng.choices([style for style, _ in LOOKS], weights=[w for _, w in LOOKS])[0]
    H, W = plate.shape[:2]
    pad = int(max(H, W) * 0.5)
    base = np.array([rng.randint(10, 200)] * 3, np.float32) + np.array(
        [rng.randint(-25, 25) for _ in range(3)], np.float32
    )
    body = np.ones((H + 2 * pad, W + 2 * pad, 3), np.float32) * base
    body += np.linspace(-1, 1, body.shape[0])[:, None, None] * rng.uniform(
        -30, 30
    ) + nprng.normal(0, rng.uniform(2, 10), body.shape).astype(np.float32)
    body = np.clip(body, 0, 255).astype(np.uint8)
    body[pad : pad + H, pad : pad + W] = plate
    h2, w2 = body.shape[:2]
    src = np.float32([[pad, pad], [pad + W, pad], [pad + W, pad + H], [pad, pad + H]])

    def j(s):
        return rng.uniform(-s, s)

    sx = W * rng.choice([0.03, 0.08, 0.14])
    sy = H * rng.choice([0.04, 0.12, 0.22])
    dst = src + np.float32([[j(sx), j(sy)] for _ in range(4)])
    th = math.radians(max(-30, min(30, rng.gauss(0, 11))))
    c = src.mean(0)  # stronger rotation than v3
    R = np.array(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], np.float32
    )
    dst = (dst - c) @ R.T + c
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(
        body,
        M,
        (w2, h2),
        borderMode=cv2.BORDER_CONSTANT if rng.random() < 0.35 else cv2.BORDER_REPLICATE,
    )
    x0, y0 = dst.min(0)
    x1, y1 = dst.max(0)
    bw, bh = x1 - x0, y1 - y0

    def mx():
        return rng.uniform(-0.03, 0.22) * bw

    def my():
        return rng.uniform(-0.03, 0.35) * bh

    crop = warped[
        int(max(0, y0 - my())) : int(min(h2, y1 + my())),
        int(max(0, x0 - mx())) : int(min(w2, x1 + mx())),
    ]
    ph = math.exp(
        rng.uniform(math.log(28), math.log(200))
    )  # final plate height in pixels
    if look == "lowres":
        ph = rng.uniform(12, 30)
    s = ph / max(1, bh)
    nw, nh = max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))
    crop = cv2.resize(
        crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    ).astype(np.float32)
    if (
        look == "lowres"
    ):  # come back up to a normal crop size, as real low-res plates are enlarged by the pipeline
        up = rng.uniform(60, 140) / nh
        crop = cv2.resize(
            crop,
            (max(8, int(nw * up)), max(8, int(nh * up))),
            interpolation=cv2.INTER_CUBIC,
        )
        nh, nw = crop.shape[:2]
    sig = {
        "sharp": rng.uniform(0, 0.5),
        "soft": rng.uniform(0.8, 1.9) * max(1, nh / 90),
        "motion": rng.uniform(0, 0.8),
        "lowres": rng.uniform(0.4, 1.4),
        "compressed": rng.uniform(0.8, 1.8),
    }[look]
    if sig > 0.15:
        crop = cv2.GaussianBlur(crop, (0, 0), sig)
    if look == "motion" or rng.random() < 0.1:
        k = rng.randint(5, max(7, int(nw * (0.06 if look == "motion" else 0.04))))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        ker = cv2.warpAffine(
            ker,
            cv2.getRotationMatrix2D(
                (k / 2 - 0.5, k / 2 - 0.5), rng.uniform(-25, 25), 1
            ),
            (k, k),
        )
        ker /= max(ker.sum(), 1e-6)
        crop = cv2.filter2D(crop, -1, ker)
    mode = rng.random()
    if mode < 0.26:
        crop = crop * rng.uniform(0.18, 0.55) + np.array(
            [rng.uniform(0, 12), rng.uniform(0, 8), rng.uniform(0, 5)], np.float32
        )  # night
    elif mode < 0.35:  # glare
        yy, xx = np.mgrid[0:nh, 0:nw]
        g = np.exp(
            -(
                ((xx - rng.uniform(0, nw)) / (nw * 0.3)) ** 2
                + ((yy - rng.uniform(0, nh)) / (nh * 0.6)) ** 2
            )
        )
        crop = crop + g[..., None] * rng.uniform(30, 90)
    elif mode < 0.45:
        crop = (
            crop
            * np.where(
                np.arange(nh)[:, None] > nh * rng.uniform(0.3, 0.8),
                rng.uniform(0.5, 0.8),
                1,
            )[..., None]
        )  # shadow band
    crop = (crop - 128) * rng.uniform(0.5, 1.2) + 128 + rng.uniform(-45, 25)
    if rng.random() < 0.3:
        crop = crop * np.array(
            [rng.uniform(0.85, 1.1), 1, rng.uniform(0.85, 1.1)], np.float32
        )
    crop = np.clip(
        crop + nprng.normal(0, rng.uniform(0, 9), crop.shape).astype(np.float32), 0, 255
    ).astype(np.uint8)
    q = rng.randint(15, 55) if look == "compressed" else rng.randint(40, 95)
    crop = cv2.imdecode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    if rng.random() < 0.28:
        crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return crop, look


# more blue-background plates: re-weight the generic layout and add a blue variant of it
for L in S.LAYOUTS:
    if L["n"] == "gen":
        L["bg"] = S.WHITE + S.YELLOW + ((20, 20, 20),) + ((BLUE,) * 4)
        L["w"] = 16


# ---- colour schemes (background, text) and style extras -------------------------------------------
SCHEMES = [  # name, bg list, fg list
    (
        "white",
        [(245, 245, 242), (235, 235, 230), (250, 250, 250), (225, 228, 232)],
        [(15, 15, 15), (20, 40, 120)],
    ),
    (
        "yellow",
        [(250, 200, 20), (240, 190, 30), (255, 210, 60), (230, 180, 40)],
        [(10, 10, 10)],
    ),
    (
        "blue",
        [(10, 50, 120), (20, 70, 150), (0, 40, 100)],
        [(245, 245, 245), (255, 255, 255)],
    ),
    ("green", [(20, 110, 60), (30, 130, 70), (10, 90, 50)], [(245, 245, 245)]),
    ("lightgreen", [(190, 225, 190), (200, 230, 200)], [(15, 70, 30), (10, 10, 10)]),
    ("red", [(170, 25, 30), (200, 40, 40), (140, 20, 25)], [(245, 245, 245)]),
    (
        "black",
        [(20, 20, 20), (35, 35, 38), (10, 10, 10)],
        [(240, 240, 240), (250, 210, 40)],
    ),
    ("orange", [(235, 130, 30), (245, 150, 40)], [(10, 10, 10), (245, 245, 245)]),
    (
        "grey",
        [(165, 168, 172), (190, 192, 196), (140, 142, 148)],
        [(15, 15, 15), (245, 245, 245)],
    ),
    ("cream", [(240, 228, 195), (232, 220, 185)], [(60, 30, 20), (15, 15, 15)]),
    (
        "white_bluetext",
        [(245, 245, 245), (235, 238, 245)],
        [(20, 40, 150), (10, 30, 110)],
    ),
    ("white_redtext", [(245, 245, 242)], [(170, 25, 30), (130, 20, 20)]),
]
SCHEME_W = [26, 14, 10, 6, 3, 5, 8, 4, 6, 3, 8, 3]
_orig_make_plate = S.make_plate


def make_plate4(rng, fonts):
    """Original layout and text, with the colour scheme replaced 55% of the time."""
    if rng.random() < 0.55:
        nm, bgs, fgs = rng.choices(SCHEMES, weights=SCHEME_W)[0]
        saved = [(L, L["bg"], L["fg"]) for L in S.LAYOUTS]
        for L in S.LAYOUTS:
            L["bg"] = tuple(bgs)
            L["fg"] = tuple(fgs)
        try:
            plate, label, lay = _orig_make_plate(rng, fonts)
        finally:
            for L, b, f in saved:
                L["bg"] = b
                L["fg"] = f
    else:
        plate, label, lay = _orig_make_plate(rng, fonts)
        nm = "layout"
    return add_style(plate, rng), label, lay, nm


def add_style(plate, rng):
    """Extra plate styles: dealer frame, screws, sticker, thick or double border."""
    H, W = plate.shape[:2]
    im = plate.copy()
    if rng.random() < 0.4:  # screws or rivets
        r = max(2, int(H * rng.uniform(0.03, 0.05)))
        col = next(
            rng.choice([(90, 90, 95), (170, 170, 175), (50, 50, 55)]) for _ in range(1)
        )
        for x in (int(W * 0.045), int(W * 0.955)):
            cv2.circle(im, (x, int(H * 0.5)), r, col, -1)
            cv2.circle(im, (x, int(H * 0.5)), r, (30, 30, 30), 1)
    if rng.random() < 0.22:  # sticker (inspection / tax)
        sw, sh = int(W * rng.uniform(0.05, 0.09)), int(H * rng.uniform(0.22, 0.36))
        x = rng.choice([int(W * 0.02), int(W * 0.9)])
        y = rng.choice([int(H * 0.06), int(H * 0.6)])
        cv2.rectangle(
            im,
            (x, y),
            (x + sw, y + sh),
            rng.choice([(200, 40, 40), (40, 150, 60), (240, 200, 30), (40, 90, 200)]),
            -1,
        )
    if rng.random() < 0.2:  # inner border line
        m = int(H * rng.uniform(0.07, 0.12))
        cv2.rectangle(
            im,
            (m, m),
            (W - m, H - m),
            rng.choice([(20, 20, 20), (30, 60, 130), (150, 20, 20)]),
            max(1, int(H * 0.02)),
        )
    if rng.random() < 0.35:  # dealer / chrome frame around the plate
        p = int(H * rng.uniform(0.05, 0.16))
        col = rng.choice(
            [
                (20, 20, 20),
                (45, 45, 48),
                (170, 172, 178),
                (210, 212, 216),
                (110, 20, 20),
                (20, 40, 100),
            ]
        )
        im = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=col)
        if rng.random() < 0.5:  # dealer text strip at the bottom
            q = int(p * 1.6)
            im = cv2.copyMakeBorder(im, 0, q, 0, 0, cv2.BORDER_CONSTANT, value=col)
            H2, W2 = im.shape[:2]
            cv2.putText(
                im,
                rng.choice(["AUTO", "MOTORS", "CARS", "DEALER", "GARAGE"]),
                (int(W2 * 0.35), H2 - max(2, int(q * 0.25))),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.25, q / 38),
                (230, 230, 230) if sum(col) < 400 else (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
    return im


def legible(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return (
        g.std() >= 16
        and cv2.Laplacian(
            cv2.resize(g, (128, 64), interpolation=cv2.INTER_AREA), cv2.CV_64F
        ).var()
        >= 100
        and (g > 245).mean() < 0.4
        and (g < 8).mean() < 0.7
        and min(g.shape) >= 14
    )


def gen_one(idx, seed, fonts):
    for attempt in range(8):
        rng = random.Random((seed * 1_000_003 + idx) * 19 + attempt)
        nprng = np.random.default_rng((seed * 1_000_003 + idx) * 19 + attempt)
        plate, label, layout, scheme = make_plate4(rng, fonts)
        im, look = degrade4(plate[..., ::-1].copy(), rng, nprng)
        if legible(im):
            break
    return im, label, layout, look, scheme


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fonts", default=None)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fonts = S.load_fonts(a.fonts)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "text", "layout", "look", "scheme"])
        for i in range(a.start, a.start + a.n):
            im, lab, lay, look, sch = gen_one(i, a.seed, fonts)
            fn = f"{i:07d}.jpg"
            cv2.imwrite(os.path.join(a.out, fn), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            w.writerow([fn, lab, lay, look, sch])
    print("wrote", a.n, "plates to", a.out)
