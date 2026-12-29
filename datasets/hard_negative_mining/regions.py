"""Verified nonplate regions from independent training images."""

from pathlib import Path
import cv2
import json
import hashlib
import csv
from collections import Counter

root = Path("data/staged/v5")


def regions(split):
    rows = json.loads(Path("docs/v5-front-regions.json").read_text())
    groups = {}
    for row in rows:
        key = (
            row["source"].split("-")[0]
            if row["source"].endswith(".jpg")
            else row["source"]
        )
        if groups.setdefault(key, row["split"]) != row["split"]:
            raise ValueError("Shared image across splits")
        if row["split"] != split:
            continue
        x, y, a, b = row["box"]
        im = cv2.imread(str(root / "fronts" / row["file"]))[y:b, x:a]
        if hashlib.sha256(im.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(row["file"])
        yield im, row["kind"]


if __name__ == "__main__":
    import torch
    from PIL import Image
    from training.plate_verification.train_vertical import transform, build_model

    torch.set_num_threads(2)
    for split in ("train", "test"):
        images, kinds = zip(*regions(split))
        print(split, Counter(kinds))
        x = torch.stack(
            [
                transform(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                for im in images
            ]
        )
        for run in ("scale", "hard"):
            net = build_model()
            net.classifier = torch.nn.Linear(net.classifier[0].in_features, 2)
            net.load_state_dict(
                torch.load(
                    root / run / "trial.pt", map_location="cpu", weights_only=True
                )["state_dict"]
            )
            with torch.no_grad():
                s = net.eval()(x).softmax(1)[:, 1].tolist()
            threshold = float(
                list(csv.DictReader((root / run / "V5-calibration.csv").open()))[-1][
                    "threshold"
                ]
            )
            print(
                run,
                threshold,
                "false accepts",
                Counter(k for k, v in zip(kinds, s) if v >= threshold),
            )
