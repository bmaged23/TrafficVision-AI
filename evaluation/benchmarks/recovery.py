"""Evaluate short-window plate recovery without tuning on external footage."""

import json
import csv
from pathlib import Path
from collections import Counter

from trafficvision.verification.recovery import recover, apply

d = Path("data/staged/v5")
out = d / "check"


def replay(name):
    threshold = json.loads((d / "baseline-vertical/manifest.json").read_text())[
        "threshold"
    ]
    frames = list(
        map(json.loads, ((d if name == "minute" else out) / (name + ".jsonl")).open())
    )
    assert [i for i, _, _ in frames] == list(range(1799 if name == "minute" else 120))
    flat = [(i, p) for i, _, ps in frames for p in ps]
    if name == "minute":
        rows = list(
            csv.DictReader((d / "baseline-vertical/V5-scaled-decisions.csv").open())
        )
        for (i, p), r in zip(flat, rows, strict=True):
            assert (i, p["car"]) == (int(r["frame"]), int(r["track"]))
            p["score"] = float(r["scaled_score"])
    old = apply(frames, threshold=threshold)
    if name == "minute":
        assert old == [bool(int(r["calibrated_history_kept"])) for r in rows]
    new = recover(frames, threshold)

    def flips(decisions):
        prev = {}
        changes = 0
        for (i, p), yes in zip(flat, decisions):
            t = p["car"]
            changes += prev.get(t) == (i - 1, not yes)
            prev[t] = (i, yes)
        return changes

    added = Counter()
    examples = {}
    with (out / (name + "-review.csv")).open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "track",
                "x",
                "y",
                "right",
                "bottom",
                "score",
                "baseline",
                "recovery",
            ]
        )
        for (i, p), a, b in zip(flat, old, new, strict=True):
            writer.writerow([i, p["car"], *p["box"], p["score"], int(a), int(b)])
            if a != b:
                added[p["car"]] += 1
            if a != b or (name != "minute" and b):
                examples.setdefault((p["car"], a), []).append((i, p))
    print(
        name, len(flat), sum(old), sum(new), flips(old), flips(new), added, flush=True
    )
    stats = [name, len(frames), len(flat), sum(old), sum(new), flips(old), flips(new)]
    return stats, frames, examples


if __name__ == "__main__":
    with (out / "V5-recovery.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "clip",
                "frames",
                "V4 boxes",
                "V5 kept",
                "candidate kept",
                "V5 changes",
                "candidate changes",
            ]
        )
        for name in ("minute", "street", "highway"):
            writer.writerow(replay(name)[0])
