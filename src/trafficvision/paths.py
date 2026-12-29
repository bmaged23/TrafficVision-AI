"""Workspace and model paths. Override the roots for mounted deployments."""

import os
from pathlib import Path

ROOT = Path(
    os.environ.get("TRAFFICVISION_ROOT", Path(__file__).resolve().parents[2])
).resolve()
ASSETS = Path(os.environ.get("TRAFFICVISION_ASSETS", ROOT)).resolve()
DEFAULT_VEHICLE_MODEL = (
    ASSETS / "data/staged/vehicle-runs-rfdetr-v1/best_vehicle_rfdetr_medium.pth"
)
DEFAULT_OCR_MODEL = ASSETS / "experiments/m2/ocr-blend-v4e3-a70/model.keras"
DEFAULT_PLATE_MODEL = ASSETS / "data/staged/v4/download/plate_v4/weights/best.pt"
DEFAULT_VERIFIER = ASSETS / "data/staged/v5/vertical/trial.pt"
VIDEO_CONFIG = ROOT / "configs/inference/video-demo.json"
BASELINE = ROOT / "docs/v5-baseline.json"
