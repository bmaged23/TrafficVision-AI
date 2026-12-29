"""Evaluate short contiguous windows with frozen V5, keeping raw scores for audit."""

import sys
import json
import hashlib
from pathlib import Path

out = Path("data/staged/v5/Phase1")
sources = {
    "rain": "Interstate_110*.webm",
    "junction": "Traffic%20IP*.mp4",
    "snow": "Roads.mp4",
    "city": "CCTV*.mp4",
    "night": "6.webm",
    "bridge": "night.mp4",
}
base = Path("data/staged/v5/baseline-vertical")


def check():
    meta = json.loads((base / "manifest.json").read_text())
    from tools.publishing.v5_artifacts import check_checkout
    from trafficvision.paths import ROOT

    historical = json.loads((ROOT / "docs/v5-baseline.json").read_text())
    check_checkout(json.loads((ROOT / "release/v5-manifest.json").read_text()))
    for name, digest in meta["files"].items():
        f = base / Path(name).name
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Corrupt snapshot file: {f}")
        if name.endswith((".py", "video-demo.json", "best.pt")):
            # Original snapshots record pre-refactor filenames and hashes.
            if name in historical["files"] and not (ROOT / name).exists():
                actual = historical["files"][name]
            else:
                actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f"Baseline mismatch: {name}")
    return meta


if __name__ == "__main__":
    from evaluation.comparisons.verifiers import main
    from trafficvision.paths import DEFAULT_VEHICLE_MODEL

    meta = check()
    assert (
        hashlib.sha256(DEFAULT_VEHICLE_MODEL.read_bytes()).hexdigest()
        == meta["vehicle_sha256"]
    )
    for clip in sys.argv[1:]:
        src = next(out.glob(sources[clip]))
        main(str(src), str(out / clip), 100, "baseline-vertical/trial.pt")
        print("done", clip, flush=True)
