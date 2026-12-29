"""Audit one representative frame per track and decision, including missing proposals."""

from evaluation.benchmarks.windows import out, sources, check
import numpy as np
import cv2
import csv
import json
import hashlib
from collections import Counter

from trafficvision.verification.recovery import recover, apply


def audit(name, threshold, tiles, records):
    f = out / (name + ".jsonl")
    frames = [json.loads(line) for line in f.open()]
    assert [r[0] for r in frames] == list(range(100))
    before = apply(frames, threshold=threshold)
    after = recover(frames, threshold)
    decisions = iter(zip(before, after))
    picks = {}
    counts = Counter()
    tracks = set()
    changes = [0, 0]
    previous = {}
    for i, cars, boxes in frames:
        match = {}
        for p in boxes:
            a, b = next(decisions)
            t = p["car"]
            match[t] = (p, "kept" if a else "added" if b else "rejected")
            old = previous.get(t)
            if old and old[0] == i - 1:
                changes[0] += a != old[1]
                changes[1] += b != old[2]
            previous[t] = (i, a, b)
        for t, xy in cars:
            tracks.add(t)
            p, tag = match.get(t, (None, "no box"))
            w = xy[2] - xy[0]
            key = t, tag
            counts[key] += 1
            if key not in picks or w > picks[key][0]:
                picks[key] = (w, i, xy, p)
    src = next(out.glob(sources[name]))
    cap = cv2.VideoCapture(str(src))
    for i in range(100):
        ok, im = cap.read()
        assert ok
        for key, (width, j, xy, p) in picks.items():
            t, tag = key
            if j != i or (tag == "no box" and (width < 90 or counts[key] < 3)):
                continue
            x, y, r, b = map(round, xy)
            x, y = max(0, x), max(0, y)
            patch = im[y:b, x:r]
            k = min(207 / patch.shape[1], 101 / patch.shape[0])
            crop = cv2.resize(patch, None, fx=k, fy=k)
            tile = np.full((131, 212, 3), 23, np.uint8)
            color = {
                "added": (255, 215, 100),
                "kept": (110, 255, 90),
                "rejected": (50, 150, 255),
                "no box": (215, 215, 215),
            }[tag]
            if p:
                left, u, a, s = p["box"]
                cv2.rectangle(
                    crop,
                    (round((left - x) * k) - 1, round((u - y) * k) - 1),
                    (round((a - x) * k) + 1, round((s - y) * k) + 1),
                    color,
                    1,
                )
            tile[: crop.shape[0], : crop.shape[1]] = crop
            idx = len(tiles)
            cv2.putText(
                tile,
                f"{idx} {name} #{t} {tag} {counts[key]}",
                (2, 120),
                0,
                0.41,
                color,
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
            records.append([idx, name, t, i, tag, counts[key], round(width)])
    print(name, len(tracks), len(after), sum(before), sum(after), changes, flush=True)
    return [
        name,
        100,
        round(cap.get(5), 3),
        len(tracks),
        len(after),
        sum(before),
        sum(after),
        *changes,
        hashlib.sha256(src.read_bytes()).hexdigest(),
    ]


def main():
    threshold = check()["threshold"]
    tiles = []
    records = []
    with (out / "metrics.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "scene frames fps tracks V4 V5 recovery changes_before changes_after sha256".split()
        )
        for name in sources:
            writer.writerow(audit(name, threshold, tiles, records))
    with (out / "tracks.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "id scene track representative_frame decision occurrences vehicle_width".split()
        )
        writer.writerows(records)
    print(len(tiles))
    for j in range(0, len(tiles), 40):
        page = tiles[j : j + 40]
        while len(page) % 5:
            page.append(np.zeros_like(tiles[0]))
        cv2.imwrite(
            str(out / f"review-{j}.jpg"),
            np.vstack([np.hstack(page[k : k + 5]) for k in range(0, len(page), 5)]),
        )


if __name__ == "__main__":
    main()
