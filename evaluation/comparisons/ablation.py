"""Replay both verifiers on the identical frozen V4 video proposals."""

from pathlib import Path
import cv2
import torch
import sys
import json
import math
import csv
from PIL import Image
from collections import Counter
from trafficvision.verification.model import Crops, build_model, LABELS

from trafficvision.verification.temporal import apply

root = Path("data/staged/v5")
dest = root / (
    "vertical"
    if "--vertical" in sys.argv
    else "hard"
    if "--hard" in sys.argv
    else "scale"
    if "--scale" in sys.argv
    else "expanded"
)


def report(frames, decisions, name):
    prev = {}
    flips = 0
    kept = Counter()
    for (i, t), yes in zip(
        ((i, p["car"]) for i, _, boxes in frames for p in boxes), decisions, strict=True
    ):
        if prev.get(t) == (i - 1, not yes):
            flips += 1
        prev[t] = (i, yes)
        kept[t] += int(yes)
    print(
        name,
        sum(decisions),
        "flips",
        flips,
        "tracks with 3+",
        sum(v >= 3 for v in kept.values()),
        "review tracks",
        [(t, kept[t]) for t in (5, 11, 45, 50, 43)],
        flush=True,
    )


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    frames = [json.loads(line) for line in (root / "minute.jsonl").open()]
    assert len(frames) == 1799
    props = [p for _, _, boxes in frames for p in boxes]
    scores = [p["score"] for p in props]
    old = [s >= 0.5 for s in scores]
    smooth = apply(frames)
    report(frames, old, "pilot")
    report(frames, smooth, "pilot+history")
    ck = torch.load(dest / "trial.pt", map_location="cpu", weights_only=True)
    assert ck["labels"] == LABELS and ck["linear_head"] and ck["imagenet_normalization"]
    model = build_model()
    model.classifier = torch.nn.Linear(model.classifier[0].in_features, 2)
    model.load_state_dict(ck["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    trans = Crops([], True).transform
    cap = cv2.VideoCapture("data/staged/video-demo/traffic-full.mp4")
    batch = []
    results = []
    for n, (i, _, boxes) in enumerate(frames):
        assert i == n and cap.grab()
        if not boxes:
            continue
        ok, im = cap.retrieve()
        assert ok
        for p in boxes:
            x, y, r, b = p["box"]
            region = im[max(0, int(y)) : math.ceil(b), max(0, int(x)) : math.ceil(r)]
            batch.append(
                trans(Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB)))
            )
        if len(batch) >= 96:
            with torch.inference_mode():
                results.extend(
                    model(torch.stack(batch).to(device)).softmax(1)[:, 1].tolist()
                )
            batch.clear()
    if batch:
        with torch.inference_mode():
            results.extend(
                model(torch.stack(batch).to(device)).softmax(1)[:, 1].tolist()
            )
    for p, s in zip(props, results, strict=True):
        p["score"] = s
    new = [s >= 0.5 for s in results]
    history = apply(frames)
    report(frames, new, "expanded")
    report(frames, history, "expanded+history")
    with (dest / "V5-replay.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "track",
                "pilot_score",
                "pilot_history",
                "expanded_score",
                "expanded_history",
            ]
        )
        for (i, t), a, b, c, e in zip(
            ((i, p["car"]) for i, _, boxes in frames for p in boxes),
            scores,
            smooth,
            results,
            history,
            strict=True,
        ):
            writer.writerow([i, t, a, int(b), c, int(e)])


if __name__ == "__main__":
    main()
