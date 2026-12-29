"""Summarize --plate-audit JSONL and optionally score independently reviewed frames.

Reference JSONL: {"frame":0,"plates":[{"id":"abc","box":[x1,y1,x2,y2]}]}.
Include empty reviewed frames. IDs are anonymous vehicle tracks within one video.
"""

import argparse
import json
from collections import Counter, defaultdict


def iou(a, b):
    def area(x):
        return (x[2] - x[0]) * (x[3] - x[1])

    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / max(1e-9, area(a) + area(b) - overlap)


def evaluate(rows, labels=None, min_width=8):
    detections = defaultdict(list)
    vehicles = defaultdict(list)
    reasons = Counter()
    tracks = Counter()
    for row in rows:
        f = row["frame"]
        vehicles[f].append(row["vehicle"])
        if not row["candidates"]:
            reasons["no_candidate"] += 1
        for c in row["candidates"]:
            reasons[c["reason"]] += 1
            if (
                c["reason"] in ("ocr_eligible", "detection_only")
                and c["box"][2] - c["box"][0] >= min_width
            ):
                detections[f].append(c)
                tracks[row["track"]] += 1
    result = dict(
        decisions=dict(reasons),
        boxes=sum(tracks.values()),
        tracks=len(tracks),
        top_three_boxes=sum(n for _, n in tracks.most_common(3)),
    )
    if labels is None:
        return result
    seen, found, frames = set(), set(), set()
    counts = Counter(tp=0, fp=0, fn=0)
    for row in labels:
        f = row["frame"]
        if f in frames:
            raise ValueError("duplicate reference frame")
        frames.add(f)
        remaining = list(row["plates"])
        seen.update(p["id"] for p in remaining)
        for c in sorted(detections[f], key=lambda c: -c["score"]):
            p = max(remaining, key=lambda p: iou(c["box"], p["box"]), default=None)
            if p is None or iou(c["box"], p["box"]) < 0.5:
                counts["fp"] += 1
                continue
            remaining.remove(p)
            found.add(p["id"])
            counts["tp"] += 1
        for p in remaining:
            counts["fn"] += 1
            left, t, r, b = p["box"]
            covered = any(
                x <= (left + r) / 2 <= u and y <= (t + b) / 2 <= v
                for x, y, u, v in vehicles[f]
            )
            counts["miss_inside_vehicle" if covered else "miss_outside_vehicle"] += 1

    def ratio(n, d):
        return n / d if d else None

    result["reviewed"] = dict(
        counts,
        frames=len(frames),
        visible_tracks=len(seen),
        track_recall=ratio(len(found), len(seen)),
        precision=ratio(counts["tp"], counts["tp"] + counts["fp"]),
        recall=ratio(counts["tp"], counts["tp"] + counts["fn"]),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=argparse.FileType("r"))
    parser.add_argument("--labels", type=argparse.FileType("r"))
    parser.add_argument("--min-width", type=float, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                map(json.loads, args.audit),
                map(json.loads, args.labels) if args.labels else None,
                args.min_width,
            ),
            indent=2,
        )
    )
