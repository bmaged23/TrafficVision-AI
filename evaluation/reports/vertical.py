"""Replay the calibrated decisions, drawing accepted plates only."""

import csv
import cv2
import json
import subprocess
import sys
from pathlib import Path
from collections import Counter
import numpy as np

from trafficvision.verification.temporal import apply


def main():
    root = Path("data/staged/v5")
    candidate = "--recover" in sys.argv
    out = root / "baseline-vertical" if candidate else root / "vertical"
    frames = [json.loads(line) for line in (root / "minute.jsonl").open()]
    assert [f[0] for f in frames] == list(range(1799))
    rows = list(csv.DictReader((out / "V5-scaled-decisions.csv").open()))
    cal = list(csv.DictReader((out / "V5-calibration.csv").open()))[-1]
    if candidate:
        from trafficvision.verification.recovery import recover

        for (_, p), row in zip(
            ((i, p) for i, _, ps in frames for p in ps), rows, strict=True
        ):
            p["score"] = float(row["scaled_score"])
        assert apply(frames, threshold=float(cal["threshold"])) == [
            bool(int(r["calibrated_history_kept"])) for r in rows
        ]
        decisions = recover(frames, float(cal["threshold"]))
        for r, keep in zip(rows, decisions, strict=True):
            r["calibrated_history_kept"] = int(keep)
        out = root / "check"
    best = {}
    stats = Counter()
    for (i, p), row in zip(
        ((i, p) for i, _, ps in frames for p in ps), rows, strict=True
    ):
        assert (i, p["car"]) == (int(row["frame"]), int(row["track"]))
        p["score"] = float(row["scaled_score"])
        p["keep"] = bool(int(row["calibrated_history_kept"]))
        key = p["car"], p["keep"]
        stats[key] += 1
        width = p["box"][2] - p["box"][0]
        if width > best.get(key, (0,))[0]:
            best[key] = (width, i)
    assert (
        decisions if candidate else apply(frames, threshold=float(cal["threshold"]))
    ) == [p["keep"] for _, _, ps in frames for p in ps]
    assert sum(k for (_, yes), k in stats.items() if yes) == (
        sum(decisions) if candidate else int(cal["video_kept_with_history"])
    )
    print(stats, flush=True)
    cap = cv2.VideoCapture("data/staged/video-demo/traffic-full.mp4")
    assert abs(cap.get(5) - 30000 / 1001) < 0.00001
    cv2.setNumThreads(1)
    movie = out / (
        "TrafficVision-V5-recovery.mp4"
        if candidate
        else "TrafficVision-V5-vertical.mp4"
    )
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "2562x1440",
            "-r",
            "30000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        stdin=subprocess.PIPE,
    )
    green = (124, 255, 50)
    tiles = []
    for i, cars, boxes in frames:
        ok, im = cap.read()
        assert ok and im.shape == (1440, 2562, 3)
        for p in boxes:
            key = p["car"], p["keep"]
            if best[key][1] != i:
                continue
            x, y, a, b = map(round, dict(cars)[p["car"]])
            x, y = max(0, x), max(0, y)
            tile = im[y:b, x:a]
            scale = min(312 / tile.shape[1], 135 / tile.shape[0])
            crop = cv2.resize(tile, None, fx=scale, fy=scale)
            left, t, r, s = map(round, p["box"])
            color = green if p["keep"] else (45, 153, 255)
            cv2.rectangle(
                crop,
                (round((left - x) * scale) - 2, round((t - y) * scale) - 2),
                (round((r - x) * scale) + 2, round((s - y) * scale) + 2),
                color,
                1,
            )
            panel = np.full((165, 320, 3), 23, np.uint8)
            panel[: crop.shape[0], : crop.shape[1]] = crop
            cv2.putText(
                panel,
                f"{i * 1001 / 30000:.2f}s   #{key[0]}   {'kept' if key[1] else 'rejected'}",
                (4, 155),
                0,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )
            tiles.append(panel)
        for track, xy in cars:
            x, y, r, b = map(round, xy)
            cv2.rectangle(im, (x, y), (r, b), (245, 185, 92), 2, cv2.LINE_AA)
            cv2.putText(
                im, f"#{track}", (x, max(25, y - 7)), 0, 0.62, (0, 0, 0), 4, cv2.LINE_AA
            )
            cv2.putText(
                im,
                f"#{track}",
                (x, max(25, y - 7)),
                0,
                0.62,
                (255, 225, 164),
                2,
                cv2.LINE_AA,
            )
        for p in boxes:
            if p["keep"]:
                x, y, r, b = map(round, p["box"])
                for c, w in [((12, 28, 21), 6), (green, 3)]:
                    cv2.rectangle(im, (x - 2, y - 2), (r + 2, b + 2), c, w, cv2.LINE_AA)
        cv2.rectangle(im, (36, 32), (650, 125), (32, 24, 16), -1)
        cv2.putText(
            im,
            (
                "TRAFFICVISION    /    V5 RECOVERY"
                if candidate
                else "TRAFFICVISION    /    V5"
            ),
            (58, 70),
            0,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            im,
            f"{i * 1001 / 30000:05.2f} s     {len(cars)} vehicles",
            (58, 107),
            0,
            0.75,
            (255, 225, 164),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            im,
            f"{sum(p['keep'] for p in boxes)} plate boxes",
            (395, 107),
            0,
            0.75,
            green,
            2,
            cv2.LINE_AA,
        )
        encoder.stdin.write(memoryview(im))
        if i % 450 == 0:
            print(i, flush=True)
    encoder.stdin.close()
    assert encoder.wait() == 0
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(
        str(out / "V5-vertical-review.jpg"),
        np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]),
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
