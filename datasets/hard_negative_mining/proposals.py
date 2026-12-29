"""Collect low-score and secondary V4 proposals for visual review only."""

import hashlib
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

root = Path("data/staged/v5")
out = root / "proposals"


def main():
    out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    model = YOLO("data/staged/v4/download/plate_v4/weights/best.pt")
    rows = []
    for path in sorted((root / "decisions").glob("*.json")):
        row = json.loads(path.read_text())
        if row["key"].startswith("montreal-"):
            continue
        file = root / "crops" / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(file)
        pred = model.predict(
            cv2.imread(str(file)),
            device="cpu",
            imgsz=640,
            conf=0.015,
            max_det=6,
            verbose=False,
        )[0]
        for x, y, a, b, score, _ in pred.boxes.data.tolist():
            if a - x < 26 or b - y < 10:
                continue
            rows.append(
                dict(
                    file=file.name,
                    sha256=row["sha256"],
                    group=row["key"],
                    box=[x, y, a, b],
                    score=score,
                )
            )
    (out / "regions.json").write_text(json.dumps(rows, indent=2))
    print(len(rows))


if __name__ == "__main__":
    main()
