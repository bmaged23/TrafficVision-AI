"""Render the V5 README cards using the VisionInspect project visual style."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
INK, INK2, GRID, CARD, LINE = "#1f2328", "#59636e", "#e6e8eb", "#ffffff", "#d0d7de"
BLUE, ORANGE, GREY, RED, GREEN = "#257de0", "#f47230", "#afb8c1", "#d1242f", "#1a7f37"
LOOP = 9  # seconds: charts grow, hold, then replay


def card(w: int, h: int, title: str, sub: str, body: str, css: str = "") -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" \
viewBox="0 0 {w} {h}" role="img" aria-label="{title}">
<title>{title}</title>
<style>
text{{font-family:{FONT};fill:{INK}}}
.t{{font-size:17px;font-weight:600}} .s{{font-size:12.5px;fill:{INK2}}}
.l{{font-size:13px}} .v{{font-size:12.5px;font-weight:600}} .a{{font-size:11.5px;fill:{INK2}}}
.grow{{transform-box:fill-box;transform-origin:left center;\
animation:grow {LOOP}s cubic-bezier(.2,.7,.2,1) infinite both}}
@keyframes grow{{0%{{transform:scaleX(.08)}}24%,100%{{transform:scaleX(1)}}}}
.fade{{animation:fade {LOOP}s ease infinite both}}
@keyframes fade{{0%,12%{{opacity:.82}}20%,100%{{opacity:1}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
{css}
</style>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{CARD}" stroke="{LINE}"/>
<text x="24" y="34" class="t">{title}</text>
<text x="24" y="54" class="s">{sub}</text>
{body}
</svg>
"""


def stagger(i: int, step: float = 0.12) -> str:
    return f' style="animation-delay:{i * step:.2f}s"'


def box(x, y, w, h, title, sub="", fill="#f6f8fa", stroke=LINE, cls="") -> str:
    s = (
        f'<g class="{cls}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
    )
    ty = y + (h / 2 - 2 if sub else h / 2 + 5)
    s += (
        f'<text x="{x + w / 2}" y="{ty}" class="l" text-anchor="middle" font-weight="600">'
        f"{title}</text>"
    )
    if sub:
        s += (
            f'<text x="{x + w / 2}" y="{y + h / 2 + 15}" class="a" text-anchor="middle">'
            f"{sub}</text>"
        )
    return s + "</g>"


def flow(
    path_id: str, d: str, dur: float, begin: float = 0, color: str = BLUE, n: int = 1
) -> str:
    """An edge with a moving dash pattern and frames (dots) travelling along it."""
    s = (
        f'<path id="{path_id}" d="{d}" fill="none" stroke="{LINE}" stroke-width="2"/>'
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="6 10" '
        f'class="dash" opacity=".55"/>'
    )
    for k in range(n):
        s += (
            f'<circle r="5" fill="{color}"><animateMotion dur="{dur}s" repeatCount="indefinite" '
            f'begin="{begin + k * dur / n:.2f}s"><mpath href="#{path_id}"/>'
            "</animateMotion></circle>"
        )
    return s


def save(name, title, caption, body, height):
    css = """
    .tile{transform-origin:center;transform-box:fill-box;animation:pop 7s ease-in-out infinite}
    @keyframes pop{0%,20%,100%{transform:translateY(0)}10%{transform:translateY(-5px)}}
    .stage{transform-box:fill-box;transform-origin:center;animation:lift var(--period) ease-in-out var(--delay) infinite}
    .stage rect{animation:light var(--period) ease-in-out var(--delay) infinite}
    .stage .l{animation:focus var(--period) ease-in-out var(--delay) infinite}
    .meter{transform-box:fill-box;transform-origin:left;animation:load var(--period) linear var(--delay) infinite}
    @keyframes lift{0%,22%,100%{transform:translateY(0)}8%,15%{transform:translateY(-5px)}}
    @keyframes light{0%,22%,100%{stroke-width:1.3}7%,16%{fill:var(--tint);stroke:var(--accent);stroke-width:2.5}}
    @keyframes focus{8%,16%{fill:var(--accent)}}
    @keyframes load{0%{transform:scaleX(0);opacity:1}16%{transform:scaleX(1);opacity:1}22%,100%{transform:scaleX(1);opacity:0}}
    @media(prefers-reduced-motion:reduce){.meter{display:none}}
    .dash{animation:move 1.5s linear infinite}
    @keyframes move{to{stroke-dashoffset:-32}}
    @media(prefers-reduced-motion:reduce){circle{display:none}}
    """
    svg = card(960, height, title, caption, "".join(body), css.strip())
    (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")


def tiles():
    facts = [
        ("142 / 152", "Known plates kept", "Calibrated verifier"),
        ("+17", "Extra plates retained", "Compared with 0.50"),
        ("48 → 36", "Highway decision flips", "120-frame replay"),
        ("35,964", "4K frames processed", "10 minutes of footage"),
        ("5.7 fps", "Offline throughput", "Two T4s, end to end"),
    ]
    blocks = []
    for i, (value, label, detail) in enumerate(facts):
        x = 24 + 184 * i
        blocks.append(f"""<g class="fade tile"{stagger(i, 0.38)}>
        <rect x="{x}" y="72" width="176" height="90" rx="8" fill="#f6f8fa" stroke="{LINE}"/>
        <text x="{x + 12}" y="104" style="fill:{BLUE};font-size:24px;font-weight:700">{value}</text>
        <text x="{x + 12}" y="127" class="v">{label}</text>
        <text x="{x + 12}" y="146" class="a">{detail}</text></g>""")
    save(
        "at_a_glance",
        "At a glance",
        "V5   /   Plate crop test, proposal replay and offline video run",
        blocks,
        182,
    )


def diagram(name, title, subtitle, rows):
    parts = []
    period = sum(len(nodes) for _, nodes in rows) * 0.72 + 1
    step = 0
    for r, (label, nodes) in enumerate(rows):
        y = 98 + 100 * r
        parts.append(f'<text x="24" y="{y - 11}" class="v">{label}</text>')
        gap = 48
        width = (912 - (len(nodes) - 1) * gap) / len(nodes)
        color = (BLUE, ORANGE, GREEN)[r]
        for j, (head, detail) in enumerate(nodes):
            x = 24 + j * (width + gap)
            if j:
                parts.append(
                    flow(
                        f"p{r}_{j}",
                        f"M{x - gap} {y + 30}h{gap - 5}",
                        1.8,
                        j * 0.25,
                        color,
                    )
                )
                parts.append(f'<path fill="{color}" d="M{x - 9} {y + 25}l8 5-8 5Z"/>')
            final = j == len(nodes) - 1
            tint = ("#ddedff", "#fff0e5", "#dafbe1")[r]
            parts.append(
                f'<g class="stage" style="--delay:{step * 0.72:.2f}s;--period:{period:.2f}s;--accent:{color};--tint:{tint}">'
            )
            step += 1
            parts.append(
                box(
                    x,
                    y,
                    width,
                    60,
                    head,
                    detail,
                    ("#ddedff", "#fff0e5", "#dafbe1")[r] if final else "#f6f8fa",
                    color if final else LINE,
                )
            )
            parts.append("</g>")
    save(name, title, subtitle, parts, 78 + 100 * len(rows))


def comparison(name, title, subtitle, rows, maximum, legend):
    parts = []
    for k, (color, label) in enumerate(zip((GREY, BLUE), legend)):
        x = 214 + 320 * k
        parts.append(
            f'<rect x="{x}" y="73" width="12" height="12" rx="3" fill="{color}"/>'
            f'<text class="l" x="{x + 19}" y="84">{label}</text>'
        )
    for i, (label, first, second) in enumerate(rows):
        y = 106 + 64 * i
        parts.append(f'<text x="24" y="{y + 25}" class="l">{label}</text>')
        for k, value in enumerate((first, second)):
            w = value / maximum * 624
            top = y + 22 * k
            parts.append(
                f'<rect class="grow" x="214" y="{top}" width="{w:.2f}" height="16" '
                f'rx="4" fill="{(GREY, BLUE)[k]}"{stagger(i, 0.28)}/>'
                f'<text class="v fade" x="{223 + w:.2f}" y="{top + 13}">{value:,}</text>'
            )
    save(name, title, subtitle, parts, 108 + 64 * len(rows))


def main():
    OUT.mkdir(exist_ok=True)
    tiles()
    diagram(
        "architecture",
        "From video to a plate reading",
        "A track links the full frame, the vehicle crop and the votes collected over time.",
        [
            (
                "01   Locate the vehicle and its plate",
                [
                    ("Video", "Source frames"),
                    ("RF-DETR-M", "Vehicle boxes"),
                    ("ByteTrack", "Track IDs"),
                    ("YOLO26n", "Plate proposals"),
                    ("MobileNetV3", "Verified crops"),
                ],
            ),
            (
                "02   Follow each verified crop across frames",
                [
                    ("Temporal checks", "Same vehicle ID"),
                    ("Recovery", "Up to 8 frames ahead"),
                    ("CCT-S", "Crops ≥ 25 px wide"),
                    ("Track vote", "3 nonempty reads"),
                    ("Output", "MP4 + optional CSV"),
                ],
            ),
        ],
    )
    diagram(
        "protocol",
        "What the evaluation measures",
        "The crop test measures retention. Replays isolate decision stability. Video review checks visible errors.",
        [
            (
                "01   Verifier calibration",
                [
                    ("222 US plate crops", "Grouped by plate identity"),
                    ("70 development crops", "5th percentile cutoff"),
                    ("152 test crops", "Count positives kept"),
                ],
            ),
            (
                "02   Temporal recovery",
                [
                    ("Fixed V4 proposals", "Same verifier scores"),
                    ("Replay by track", "With and without recovery"),
                    ("Adjacent decisions", "Count keep / reject flips"),
                ],
            ),
            (
                "03   Visual review",
                [
                    ("10 one-minute segments", "4K traffic footage"),
                    ("600 thumbnails", "One per second"),
                    ("15 closer inspections", "Qualitative review"),
                ],
            ),
        ],
    )
    lines = (ROOT / "docs/evaluation/README.md").read_text().splitlines()
    data = [
        [s.strip() for s in line.strip("|").split("|")]
        for line in lines
        if line.startswith("| ")
    ]
    crops = [r for r in data if "/152" in r[2]]
    assert len(crops) == 6
    pairs = list(zip(crops[::2], crops[1::2]))
    comparison(
        "model_comparison",
        "How many known plates survive verification?",
        "Positive test crops retained out of 152. A higher bar means fewer missed plates.",
        [
            (a[0].split(",")[0], int(a[2].split("/")[0]), int(b[2].split("/")[0]))
            for a, b in pairs
        ],
        152,
        ["Default cutoff · 0.50", "Calibrated cutoff per model"],
    )
    comparison(
        "threshold_tradeoff",
        "What changes on the same traffic clip?",
        "Accepted proposals after temporal filtering. A vehicle can contribute multiple observations.",
        [
            (a[0].split(",")[0], int(a[3].replace(",", "")), int(b[3].replace(",", "")))
            for a, b in pairs
        ],
        5178,
        ["Default cutoff · 0.50", "Calibrated cutoff per model"],
    )
    comparison(
        "recovery",
        "How often did a track switch between keep and reject?",
        "Adjacent decision changes on each replay. Lower counts indicate a steadier overlay.",
        [
            (r[0], *map(int, r[-1].split(" to ")))
            for r in data
            if " to " in r[-1] and r[1].replace(",", "").isdigit()
        ],
        54,
        ["Temporal filter", "With recovery"],
    )
    diagram(
        "performance",
        "Offline throughput on two Tesla T4 GPUs",
        "This timing includes startup, inference and rendering on Kaggle. The packaged CLI uses a different encoder.",
        [
            (
                "4K run   /   59.94 fps input",
                [
                    ("35,964 frames", "Ten segments"),
                    ("2 parallel workers", "Separate shots"),
                    ("1 h 45 min 16 s", "Including NVENC"),
                    ("5.7 frames/s", "Combined throughput"),
                ],
            )
        ],
    )
    diagram(
        "cicd",
        "Build, verify and publish",
        "Pull requests and branch updates run the checks. Only a version tag can publish the image.",
        [
            (
                "Continuous integration",
                [
                    ("GitHub Actions", "Checkout"),
                    ("Docker build", "Verify model hashes"),
                    ("Offline checks", "Tests + documentation"),
                    ("CLI smoke test", "Run --help"),
                ],
            ),
            (
                "Release after checks pass",
                [
                    ("v5.x.y tag", "Validate version"),
                    ("Build runtime", "Pinned base image"),
                    ("Docker Hub", "Push version tag"),
                    ("Inspect manifest", "Verify published image"),
                ],
            ),
        ],
    )


if __name__ == "__main__":
    main()
