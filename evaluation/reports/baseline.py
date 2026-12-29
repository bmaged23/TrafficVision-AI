"""Render all baseline boxes, distinguishing V5 decisions by colour."""

import csv
import cv2
import json
import math
import subprocess
import time
from pathlib import Path
from collections import Counter


def main():
    root = Path("data/staged/v5")
    cap = cv2.VideoCapture("data/staged/video-demo/traffic-full.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = (int(cap.get(i)) for i in [3, 4])
    assert (w, h) == (2562, 1440) and abs(fps - 30000 / 1001) < 0.001
    proc = subprocess.Popen(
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
            f"{w}x{h}",
            "-r",
            "30000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "V5-comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    green, orange = (154, 242, 65), (45, 153, 255)
    totals = Counter()
    with (
        (root / "minute.jsonl").open() as f,
        (root / "V5-decisions.csv").open("w") as out,
    ):
        writer = csv.writer(out)
        writer.writerow("frame seconds track x1 y1 x2 y2 v4_conf v5_score kept".split())
        for n in range(math.ceil(60 * fps)):
            start = time.monotonic()
            line = f.readline()
            while not line.endswith("\n"):
                if time.monotonic() - start > 120:
                    raise TimeoutError(n)
                time.sleep(0.5)
                line += f.readline()
            i, cars, boxes = json.loads(line)
            ok, frame = cap.read()
            assert ok and i == n
            for track, xy in cars:
                x, y, r, b = map(round, xy)
                cv2.rectangle(frame, (x, y), (r, b), (217, 187, 115), 2)
            for p in boxes:
                keep = p["score"] >= 0.5
                totals[keep] += 1
                color = green if keep else orange
                x, y, r, b = map(round, p["box"])
                cv2.rectangle(frame, (x - 2, y - 2), (r + 2, b + 2), (20, 20, 20), 6)
                cv2.rectangle(frame, (x - 2, y - 2), (r + 2, b + 2), color, 3)
                writer.writerow(
                    [
                        i,
                        round(i / fps, 4),
                        p["car"],
                        *p["box"],
                        p["confidence"],
                        p["score"],
                        int(keep),
                    ]
                )
            cv2.rectangle(frame, (36, 34), (850, 151), (31, 25, 18), -1)
            for msg, x, y, c in [
                (
                    f"V4  /  ALL BOXES    {len(boxes)}     {i / fps:05.2f} s",
                    58,
                    80,
                    (255, 255, 255),
                ),
                ("V5  KEPT", 58, 128, green),
                ("V5  REJECTED", 350, 128, orange),
            ]:
                cv2.putText(frame, msg, (x, y), 0, 1.08, c, 2, cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
            if i % 300 == 0:
                print(i, totals, flush=True)
    proc.stdin.close()
    assert proc.wait() == 0
    print(totals)


if __name__ == "__main__":
    main()
