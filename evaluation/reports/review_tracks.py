"""Sample each track's widest kept and rejected candidate, with vehicle context."""

import cv2
import json
import csv
import math
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np


def main():
    d = Path("data/staged/v5")
    tracks = defaultdict(Counter)
    samples = {}
    frames = set()
    with (d / "minute.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            i, cars, boxes = json.loads(line)
            frames.add(i)
            for p in boxes:
                t = p["car"]
                keep = p["score"] >= 0.5
                width = p["box"][2] - p["box"][0]
                tracks[t][keep] += 1
                if (t, keep) not in samples or samples[t, keep][0] < width:
                    samples[t, keep] = (width, i, dict(cars)[t], p)
    print(
        len(frames),
        len(tracks),
        sum(tracks.values(), Counter()),
        sum(1 for c in tracks.values() if not c[True]),
    )
    if not tracks:
        raise SystemExit
    with (d / "V5-tracks.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "track",
                "V4",
                "kept",
                "rejected",
                "widest_kept_frame",
                "widest_rejected_frame",
            ]
        )
        for t, c in tracks.items():
            writer.writerow(
                [
                    t,
                    sum(c.values()),
                    c[True],
                    c[False],
                    *[samples.get((t, k), (0, ""))[1] for k in (True, False)],
                ]
            )
    cap = cv2.VideoCapture("data/staged/video-demo/traffic-full.mp4")
    cols = 4
    sheet = np.full((math.ceil(len(samples) / cols) * 160, 320 * cols, 3), 23, np.uint8)
    for j, ((t, k), (width, i, xy, p)) in enumerate(
        sorted(samples.items(), key=lambda x: x[1][1])
    ):
        cap.set(1, i)
        ok, im = cap.read()
        assert ok
        x, y, a, b = map(int, xy)
        x, y = max(0, x), max(0, y)
        crop = im[y:b, x:a]
        scale = min(310 / crop.shape[1], 129 / crop.shape[0])
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        u, v, r, s = map(round, p["box"])
        color = (154, 242, 65) if k else (45, 153, 255)
        cv2.rectangle(
            crop,
            (int((u - x) * scale) - 2, int((v - y) * scale) - 2),
            (int((r - x) * scale) + 2, int((s - y) * scale) + 2),
            color,
            1,
        )
        left = j % cols * 320 + 5
        top = j // cols * 160
        sheet[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
        msg = f"#{t}  f{i}  {'kept' if k else 'rejected'}  {p['score']:.2f}"
        cv2.putText(sheet, msg, (left, top + 149), 0, 0.55, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(d / "V5-review.jpg"), sheet)


if __name__ == "__main__":
    main()
