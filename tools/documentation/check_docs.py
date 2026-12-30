"""Check local links and animated assets from the release checkout."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET
from PIL import Image

root = Path(__file__).resolve().parents[2]
pages = [
    *(
        root / folder / "README.md"
        for folder in ("training", "evaluation", "datasets", "experiments")
    ),
    root / "README.md",
    root / "evaluation/plate-benchmarks.md",
    root / "tools/README.md",
    root / "docker/README.md",
    *root.glob("docs/**/README.md"),
    *root.glob("release/**/README.md"),
]
for page in pages:
    text = page.read_text()
    links = re.findall(r"\]\(([^)]+)\)", text)
    links += re.findall(r'(?:src|href)="([^"]+)"', text)
    for dest in links:
        if dest.startswith(("https://", "#")):
            continue
        path = (page.parent / dest.split("#")[0]).resolve()
        if not path.is_relative_to(root) or not path.exists():
            raise SystemExit(f"Broken link from {page}: {dest}")
cards = sorted((root / "docs/assets").glob("*.svg"))
if len(cards) != 8:
    raise SystemExit("Expected eight SVG figures")
for card in cards:
    ET.parse(card)
    if f"docs/assets/{card.name}" not in (root / "README.md").read_text():
        raise SystemExit(f"Unlinked figure {card}")

demo = root / "docs/media/trafficvision-v1.avif"
if demo.exists():
    with Image.open(demo) as image:
        if image.size != (1920, 1080) or image.n_frames != 5400:
            raise SystemExit("Expected 5,400 frames at 1920 × 1080")
        for frame in (0, 2700, 5399):
            image.seek(frame)
            image.load()
            if abs(image.info["timestamp"] - frame * 1000 / 30) > 1:
                raise SystemExit(f"Unexpected playback timing at frame {frame}")
        print(f"Verified V1 Full HD demo ({image.n_frames} frames at 30 fps)")
print(f"Verified {len(pages)} pages and {len(cards)} SVG figures")

model_root = root / "release/huggingface"
cards = sorted((model_root / "cards").glob("*.md"))
if len(cards) != 5:
    raise SystemExit("Expected five published model cards")
for card in cards:
    body = card.read_text()
    assets = model_root / "assets" / card.stem
    for heading in (
        "## Architecture",
        "## Results",
        "## Usage",
        "## License and attribution",
    ):
        if heading not in body:
            raise SystemExit(f"Missing {heading} in {card.name}")
    for name in ("architecture.svg", "results.svg"):
        ET.parse(assets / name)
        if f"bola23/{card.stem}/resolve/main/assets/{name}" not in body:
            raise SystemExit(f"Missing link to {name} in {card.name}")
    if not (assets / "LICENSE.md").is_file():
        raise SystemExit(f"Missing terms for {card.name}")
print(f"Verified {len(cards)} model cards, licenses and diagrams")

docker_page = (root / "docker/README.md").read_text()
badges = sorted((root / "docker/badges").glob("*.svg"))
if len(badges) != 5:
    raise SystemExit("Expected five Docker Hub badge links")
for badge in badges:
    ET.parse(badge)
    if f"/docker/badges/{badge.name})](https://" not in docker_page:
        raise SystemExit(f"Missing Docker Hub destination for {badge.name}")
