"""Join per-piece vehicle tracks of one long video and draw the annotated video.

A long video can be processed in pieces in parallel (annotate_traffic_video.py --no-video --tracks-out ...).
This script reads all pieces' JSON lines, links each vehicle across the cuts between pieces, merges a vehicle that
got two track IDs (same plate text, back within a few seconds), numbers vehicles 1, 2, 3... in order of
appearance (only tracks seen in enough frames), and draws the video with a running vehicle count.

Drawing can itself run in parallel: give each worker one piece of the video with --frame-offset; the joining step
is deterministic, so every worker numbers the vehicles the same way.
"""

import argparse
import csv
import json
import time
from collections import defaultdict


import cv2
from trafficvision.visualization.overlay import draw_frame, CarPlates, iou


class Union:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def bridge_boxes(frames, max_gap=2):
    """Fill short gaps for display only. Never count them as detections or OCR."""
    previous = {}
    recovered = defaultdict(list)
    for f in sorted(frames):
        for p in frames[f]["p"]:
            track = p[0]
            if track < 0:
                continue
            if track in previous:
                start, box = previous[track]
                if 1 < f - start <= max_gap + 1 and iou(box, p[1:5]) >= 0.5:
                    for k in range(start + 1, f):
                        vehicles = frames.get(k, {}).get("v", [])
                        xy = [
                            a + (b - a) * (k - start) / (f - start)
                            for a, b in zip(box, p[1:5])
                        ]
                        x, y = (xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2
                        if any(
                            v[0] == track and v[1] <= x <= v[3] and v[2] <= y <= v[4]
                            for v in vehicles
                        ):
                            recovered[k].append({"box": xy})
            previous[track] = f, p[1:5]
    return recovered


def plan(track_files, fps, min_track_frames=5, merge_gap_s=10.0, min_reads=3):
    """Return frames {frame: record}, vehicle number per track id, and per-vehicle summaries."""
    frames, piece_ranges = {}, []
    for tf in track_files:
        fs = []
        for line in open(tf):
            r = json.loads(line)
            frames[r["f"]] = r
            fs.append(r["f"])
        if fs:
            piece_ranges.append((min(fs), max(fs)))
    U = Union()
    # 1. link tracks across each cut: boxes in the last frame before the cut and the first frame after it
    for (s0, e0), (s1, e1) in zip(piece_ranges, piece_ranges[1:]):
        a, b = frames.get(e0), frames.get(s1)
        if not a or not b:
            continue
        pairs = sorted(
            (
                (iou(va[1:5], vb[1:5]), va[0], vb[0])
                for va in a["v"]
                for vb in b["v"]
                if va[5] == vb[5]
            ),
            reverse=True,
        )
        used_a, used_b = set(), set()
        for o, ta, tb in pairs:
            if o < 0.3:
                break
            if ta in used_a or tb in used_b:
                continue
            U.join(ta, tb)
            used_a.add(ta)
            used_b.add(tb)
    # 2. frames seen and plate readings per joined vehicle
    seen, first, last = defaultdict(int), {}, {}
    for f in sorted(frames):
        for v in frames[f]["v"]:
            g = U.find(v[0])
            seen[g] += 1
            first.setdefault(g, f)
            last[g] = f
    votes = CarPlates(min_reads)
    for f in sorted(frames):
        for p in frames[f]["p"]:
            if p[0] >= 0:
                votes.add(
                    U.find(p[0]), p[6], (p[3] - p[1]) * (p[7] if len(p) > 7 else 1)
                )
    # 3. merge a vehicle that came back with a new ID: same plate text (5+ characters), no overlap in time, short gap
    by_text = defaultdict(list)
    for g in list(seen):
        t = votes.text(g)
        if len(t) >= 5:
            by_text[t].append(g)
    for t, gs in by_text.items():
        gs.sort(key=lambda g: first[g])
        cur = gs[0]
        for g in gs[1:]:
            if first[g] > last[cur] and (first[g] - last[cur]) <= merge_gap_s * fps:
                U.join(cur, g)
                last[cur] = max(last[cur], last[g])
            else:
                cur = g
    # recount after merging
    seen2, first2, last2 = defaultdict(int), {}, {}
    for g in seen:
        r = U.find(g)
        seen2[r] += seen[g]
        first2[r] = min(first2.get(r, first[g]), first[g])
        last2[r] = max(last2.get(r, last[g]), last[g])
    # 4. number vehicles in order of first appearance
    numbered = sorted(
        (r for r in seen2 if seen2[r] >= min_track_frames), key=lambda r: (first2[r], r)
    )
    num = {r: i + 1 for i, r in enumerate(numbered)}
    track_num = {t: num.get(U.find(t)) for t in U.p}
    for f in frames:
        for v in frames[f]["v"]:
            track_num.setdefault(v[0], num.get(U.find(v[0])))
    starts = sorted(first2[r] for r in numbered)
    return frames, track_num, U, num, first2, last2, seen2, starts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", help="the video (or one piece of it; see --frame-offset)")
    ap.add_argument(
        "output", help='annotated video to write (use "-" to only write the summary)'
    )
    ap.add_argument(
        "--tracks",
        nargs="+",
        required=True,
        help="JSON lines files from every piece, in video order",
    )
    ap.add_argument(
        "--frame-offset",
        type=int,
        default=0,
        help="frame number of the first frame of this video piece",
    )
    ap.add_argument("--min-track-frames", type=int, default=5)
    ap.add_argument("--merge-gap-seconds", type=float, default=10.0)
    ap.add_argument("--min-plate-reads", type=int, default=3)
    ap.add_argument(
        "--summary-csv", default=None, help="write one row per numbered vehicle"
    )
    ap.add_argument(
        "--readings-csv",
        default=None,
        help="write every plate reading with its vehicle number",
    )
    ap.add_argument(
        "--bridge-frames",
        type=int,
        default=0,
        help="interpolate short plate gaps for display only",
    )
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t0 = time.monotonic()
    frames, track_num, U, num, first, last, seen, starts = plan(
        a.tracks, fps, a.min_track_frames, a.merge_gap_seconds, a.min_plate_reads
    )
    print(
        f"Joined tracks: {len(frames)} frames, {len(num)} vehicles numbered ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    if a.summary_csv:
        final = CarPlates(a.min_plate_reads)
        reads = defaultdict(int)
        for f in sorted(frames):
            for p in frames[f]["p"]:
                n = track_num.get(p[0]) if p[0] >= 0 else None
                if n and p[6]:
                    final.add(n, p[6], (p[3] - p[1]) * (p[7] if len(p) > 7 else 1))
                    reads[n] += 1
        root_of = {n: r for r, n in num.items()}
        with open(a.summary_csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(
                [
                    "vehicle",
                    "first_frame",
                    "last_frame",
                    "frames_seen",
                    "plate_reads",
                    "plate_text",
                ]
            )
            for n in sorted(root_of):
                r = root_of[n]
                wr.writerow([n, first[r], last[r], seen[r], reads[n], final.text(n)])
        print("Summary written:", a.summary_csv, flush=True)
    if a.readings_csv:
        with open(a.readings_csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(
                [
                    "frame",
                    "vehicle",
                    "track_id",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "det_conf",
                    "text",
                ]
            )
            for f in sorted(frames):
                for p in frames[f]["p"]:
                    wr.writerow(
                        [
                            f,
                            track_num.get(p[0]) or "",
                            p[0],
                            *[round(c) for c in p[1:5]],
                            p[5],
                            p[6],
                        ]
                    )
        print("Readings written:", a.readings_csv, flush=True)
    if a.output == "-":
        return
    recovered = bridge_boxes(frames, a.bridge_frames) if a.bridge_frames else {}
    # replay plate readings before this piece so the shown text is the same as in one continuous run
    votes = CarPlates(a.min_plate_reads)
    for f in sorted(frames):
        if f >= a.frame_offset:
            break
        for p in frames[f]["p"]:
            n = track_num.get(p[0]) if p[0] >= 0 else None
            if n:
                votes.add(n, p[6], (p[3] - p[1]) * (p[7] if len(p) > 7 else 1))
    import bisect

    out = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not out.isOpened():
        raise RuntimeError("Cannot open video writer")
    i = 0
    last_rec = {"v": [], "p": []}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f = a.frame_offset + i
        rec = frames.get(f)
        if rec is not None:
            last_rec = rec
            for p in rec["p"]:
                n = track_num.get(p[0]) if p[0] >= 0 else None
                if n:
                    votes.add(n, p[6], (p[3] - p[1]) * (p[7] if len(p) > 7 else 1))
        items = []
        for v in last_rec["v"]:
            n = track_num.get(v[0])
            items.append(
                {
                    "xy": v[1:5],
                    "label": v[5],
                    "num": n,
                    "text": votes.text(n) if n else "",
                }
            )
        plates = [{"box": p[1:5]} for p in last_rec["p"]] + recovered.get(f, [])
        draw_frame(frame, items, plates, bisect.bisect_right(starts, f))
        out.write(frame)
        i += 1
        if i % 300 == 0:
            print(f"Drawn {i} frames ({time.monotonic() - t0:.0f}s)", flush=True)
    cap.release()
    out.release()
    print(f"Completed: {i} frames drawn", flush=True)


if __name__ == "__main__":
    main()
