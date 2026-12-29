"""Cross-check rendered clip metadata and decisions against the native run."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import subprocess


def main():
    root = Path("data/staged/v5")
    movie = root / "V5-comparison.mp4"
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames,duration",
                "-of",
                "json",
                str(movie),
            ]
        )
    )["streams"][0]
    print(stream)
    assert (
        stream["width"],
        stream["height"],
        stream["r_frame_rate"],
        stream["nb_read_frames"],
    ) == (2562, 1440, "30000/1001", "1799")
    frames = [json.loads(row) for row in (root / "minute.jsonl").open()]
    assert [r[0] for r in frames] == list(range(1799))
    counts = Counter()
    groups = defaultdict(list)
    with (root / "V5-decisions.csv").open() as f:
        rows = csv.DictReader(f)
        for i, vehicles, boxes in frames:
            for p in boxes:
                row = next(rows)
                t = p["car"]
                assert (int(row["frame"]), int(row["track"])) == (i, t)
                assert all(
                    float(row[k]) == v
                    for k, v in zip(("x1", "y1", "x2", "y2"), p["box"])
                )
                assert (
                    float(row["v5_score"]) == p["score"]
                    and float(row["v4_conf"]) == p["confidence"]
                )
                kept = p["score"] >= 0.5
                assert int(row["kept"]) == kept
                counts[kept] += 1
                groups[t].append((i, kept))
        assert next(rows, None) is None
    adjacent = [
        x != y
        for seq in groups.values()
        for (i, x), (j, y) in zip(seq, seq[1:])
        if j == i + 1
    ]
    print(
        "kept/rejected",
        counts,
        "tracks",
        len(groups),
        "mixed",
        sum(len(set(k for i, k in seq)) == 2 for seq in groups.values()),
    )
    print("consecutive decision changes", sum(adjacent), "of", len(adjacent))
    print(
        "three or more V4 vs V5",
        sum(len(seq) >= 3 for seq in groups.values()),
        sum(sum(k for i, k in seq) >= 3 for seq in groups.values()),
    )


if __name__ == "__main__":
    main()
