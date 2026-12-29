"""Preserve original V5 verifier and inputs as a content-checked baseline."""

from pathlib import Path
import hashlib
import json
import shutil


def main():
    root = Path("data/staged/v5")
    dest = root / "baseline-vertical"
    dest.mkdir(exist_ok=True)

    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()

    files = [
        root / "vertical/trial.pt",
        root / "vertical/V5-calibration.csv",
        root / "vertical/V5-scaled-decisions.csv",
        Path("src/trafficvision/verification/temporal.py"),
        Path("training/plate_verification/train.py"),
        Path("configs/inference/video-demo.json"),
        Path("data/staged/v4/download/plate_v4/weights/best.pt"),
        Path("src/trafficvision/detection/selection.py"),
    ]
    assert (
        digest(files[0])
        == "7f2715c40036ed44dfc48f6fd718ef15eba7b555e8eb0a957691a83f1e0c0840"
    )
    for f in files:
        copy = dest / f.name
        if not copy.exists():
            shutil.copyfile(f, copy)
        assert digest(copy) == digest(f)
    manifest = dict(
        threshold=0.13802316784858704,
        history_weight=0.55,
        max_gap=2,
        max_jump=0.15,
        vehicle_sha256=digest(
            Path("data/staged/vehicle-runs-rfdetr-v1/best_vehicle_rfdetr_medium.pth")
        ),
        files={str(f): digest(f) for f in files},
    )
    # Keep the published historical snapshot immutable.
    m = dest / "manifest.json"
    if not m.exists():
        m.write_text(json.dumps(manifest, indent=2))
    if json.loads(m.read_text()) != manifest:
        raise ValueError("Existing snapshot differs. Use a fresh staging directory.")
    for f in dest.iterdir():
        f.chmod(0o444)
    print("Baseline verified")


if __name__ == "__main__":
    main()
