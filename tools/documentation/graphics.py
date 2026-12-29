"""Render the documentation animations with Pillow. Run from repository root."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path("docs/media")
OUT.mkdir(exist_ok=True)
NAVY, WHITE, MUTED = "#0A1525", "#EFF7FF", "#B6C7D9"
MINT, GOLD, BLUE = "#51E4BA", "#FFCA63", "#71AAFF"


def label(draw, xy, text, size=17, color=WHITE, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    draw.text(xy, text, fill=color, font=ImageFont.truetype(face, size))


def chart(step):
    im = Image.new("RGB", (1080, 290), NAVY)
    d = ImageDraw.Draw(im)
    label(d, (32, 24), "V5   /   VERIFIER CALIBRATION", 16, MINT, True)
    label(d, (32, 55), "How many of 152 known plates survived?", 30, WHITE, True)
    for i, (name, count, color) in enumerate(
        [("Default  0.5000", 125, BLUE), ("Frozen   0.1380", 142, MINT)]
    ):
        y = 124 + i * 54
        label(d, (32, y), name, 19)
        d.rounded_rectangle((245, y, 868, y + 24), 8, "#233750")
        width = int(623 * count / 152 * (1 - (1 - step / 20) ** 3))
        d.rounded_rectangle((245, y, 245 + width, y + 24), 8, color)
        label(d, (890, y - 3), f"{count}  /  {count / 152:.1%}", 20, color, True)
    label(
        d,
        (32, 241),
        "Positive crops only   •   17 additional plates retained   •   False positives require a separate test",
        17,
        MUTED,
    )
    return im


def pipeline(step):
    im = Image.new("RGB", (1080, 288), NAVY)
    d = ImageDraw.Draw(im)
    label(d, (32, 23), "TRAFFICVISION    /    V5", 17, MINT, True)
    label(
        d, (32, 55), "From a moving vehicle to a stable plate reading", 29, WHITE, True
    )
    nodes = [
        ("Track", "RF-DETR", "ByteTrack"),
        ("Locate", "YOLO26n", "V4 crops"),
        ("Verify", "V5 classifier", "Track history"),
        ("Read", "CCT-S", "Batched OCR"),
        ("Vote", "Track votes", "MP4 + CSV"),
    ]
    for j, (title, line, detail) in enumerate(nodes):
        x = 32 + 208 * j
        active = step // 5 == j
        color = MINT if active else "#385471"
        d.rounded_rectangle(
            (x, 119, x + 183, 253), 13, "#123440" if active else "#13253B", color, 3
        )
        label(d, (x + 13, 135), title, 22, MINT if active else WHITE, True)
        label(d, (x + 13, 179), line, 18)
        label(d, (x + 13, 211), detail, 16, MUTED)
        if j < 4:
            d.line((x + 184, 185, x + 206, 185), MUTED, 2)
            d.polygon([(x + 206, 185), (x + 198, 179), (x + 198, 191)], MUTED)
    x = 34 + int(1008 * step / 24)
    d.ellipse((x - 5, 267, x + 5, 277), GOLD)
    return im


if __name__ == "__main__":
    for name, fn, count, delay in [
        ("pipeline", pipeline, 25, 130),
        ("retention", chart, 21, 65),
    ]:
        frames = [fn(i) for i in range(count)]
        frames[0].save(
            OUT / f"v5-{name}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=[delay] * (count - 1) + [2500],
            loop=0,
            optimize=True,
        )
