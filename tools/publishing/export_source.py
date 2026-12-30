"""Export reviewed source categories without Git history or model binaries."""

from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "dist/trafficvision-v5"
PATTERNS = [
    "scripts/annotate_traffic_v5.py",
    "training/README.md",
    ".github/workflows/trafficvision.yml",
    "docker/Dockerfile.ci",
    "release/v5-public.json",
    "LICENSE",
    "NOTICE.md",
    "release/huggingface/assets/*/*",
    "release/huggingface/cards/*.md",
    "release/huggingface/PLATE-MODELS.md",
    "README.md",
    "Makefile",
    "Dockerfile",
    ".dockerignore",
    ".gitignore",
    "pyproject.toml",
    "uv.lock",
    "docker/badges/*.svg",
    "docker/README.md",
    "docker/requirements-v5.txt",
    "release/README.md",
    "release/huggingface/README.md",
    "release/v5-manifest.json",
    "docs/*.md",
    "docs/*/README.md",
    "docs/model-cards/*.md",
    "docs/assets/*.svg",
    "docs/evaluation/historical-thresholds.svg",
    "docs/v5-baseline.json",
    "configs/*/*.json",
    "datasets/manifests/*validation.*",
    "datasets/manifests/uc3m-validation-exclusions.json",
    "evaluation/reports/pilot.html",
    "tools/README.md",
    "evaluation/README.md",
    "evaluation/plate-benchmarks.md",
    "datasets/README.md",
    "experiments/README.md",
    *(
        f"{folder}/**/*.py"
        for folder in (
            "src",
            "training",
            "datasets",
            "evaluation",
            "tests",
            "tools",
            "experiments",
        )
    ),
]


def main():
    paths = {path for pattern in PATTERNS for path in ROOT.glob(pattern)}
    manifest = json.loads((ROOT / "release/v5-manifest.json").read_text())
    for name in manifest["runtime_source"]:
        if ROOT / name not in paths:
            raise ValueError(f"Missing runtime source {name}")
    for path in paths:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 5_000_000:
            raise ValueError(f"Review before exporting {path}")
    DEST.mkdir(parents=True, exist_ok=False)
    for path in sorted(paths):
        target = DEST / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path == ROOT / "README.md":
            # The large demo is excluded from source distributions.
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            target.write_text(
                "".join(
                    line
                    for line in lines
                    if "docs/media/trafficvision-v1.avif" not in line
                ),
                encoding="utf-8",
            )
        else:
            shutil.copyfile(path, target)
    print(f"Exported {len(paths)} files for review in {DEST}")


if __name__ == "__main__":
    main()
