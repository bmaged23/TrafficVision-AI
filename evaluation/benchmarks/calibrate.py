"""Calibrate a 95% plate retention target on a grouped US development split."""

import csv
import cv2
import math
import torch
import hashlib
import json
from PIL import Image
from training.plate_verification.train_vertical import (
    d,
    out,
    transform,
    device,
    build_model,
)
from evaluation.comparisons.ablation import report, apply


def main():
    import sys

    target = (
        d / "vertical"
        if "--vertical" in sys.argv
        else d / "hard"
        if "--hard" in sys.argv
        else out
    )
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    patches = []
    dev = []
    names = []
    for f in sorted((d / "us").glob("*.txt")):
        name, x, y, w, h, identity = f.read_text().strip().split()
        x, y, w, h = map(int, (x, y, w, h))
        im = cv2.imread(str(f.with_suffix(".jpg")))
        patch = im[max(0, y) : y + h, max(0, x) : x + w]
        if not patch.size:
            raise ValueError(f.name)
        patches.append(
            transform(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
        )
        dev.append(
            int(hashlib.sha256(identity.upper().encode()).hexdigest(), 16) % 3 == 0
        )
        names.append(f.stem)
    print("development/test", sum(dev), len(dev) - sum(dev))
    frames = [json.loads(line) for line in (d / "minute.jsonl").open()]
    rows = list(csv.DictReader((d / "expanded/V5-replay.csv").open()))
    fresh = list(csv.DictReader((target / "V5-replay.csv").open()))
    results = []
    details = []
    for label, ck, video in [
        ("pilot", d / "pilot.pt", [r["pilot_score"] for r in rows]),
        ("expanded", d / "expanded/trial.pt", [r["expanded_score"] for r in rows]),
        ("scale", target / "trial.pt", [r["expanded_score"] for r in fresh]),
    ]:
        net = build_model()
        net.classifier = torch.nn.Linear(net.classifier[0].in_features, 2)
        net.load_state_dict(
            torch.load(ck, map_location="cpu", weights_only=True)["state_dict"]
        )
        net.to(device).eval()
        with torch.no_grad():
            scores = torch.cat(
                [
                    net(x.to(device)).softmax(1)[:, 1].cpu()
                    for x in torch.stack(patches).split(64)
                ]
            ).tolist()
        cal = sorted(s for s, c in zip(scores, dev) if c)
        test = [s for s, c in zip(scores, dev) if not c]
        threshold = cal[math.floor(0.05 * len(cal))]
        for p, s in zip(
            (p for _, _, boxes in frames for p in boxes), video, strict=True
        ):
            p["score"] = float(s)
        for t in (0.5, threshold):
            kept = apply(frames, threshold=t)
            print(label, t, sum(s >= t for s in test), len(test))
            report(frames, kept, label)
            if label == "scale" and t == threshold:
                for r, score, yes in zip(rows, video, kept, strict=True):
                    details.append([r["frame"], r["track"], score, int(yes)])
            results.append([label, t, sum(s >= t for s in test), len(test), sum(kept)])
    with (target / "V5-scaled-decisions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track", "scaled_score", "calibrated_history_kept"])
        writer.writerows(details)
    with (target / "V5-calibration.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "threshold",
                "test_plates_kept",
                "test_plates_total",
                "video_kept_with_history",
            ]
        )
        writer.writerows(results)


if __name__ == "__main__":
    main()
