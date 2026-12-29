"""Export reviewed V4 regions for local inspection. Use --pilot for the grouped validation split."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot", action="store_true", help="Export the grouped verifier pilot"
    )
    pilot = parser.parse_args().pilot
    root = Path(__file__).resolve().parents[2]
    data = root / "data/staged/v5"
    output = data / ("verifier-pilot" if pilot else "seed")
    (output / "patches").mkdir(parents=True, exist_ok=True)
    records = json.loads(
        (
            root
            / "docs"
            / ("v5-verifier-pilot.json" if pilot else "v5-pilot-region-labels.json")
        ).read_text()
    )
    rows = []
    seen = set()
    for item in records:
        raw = (data / "crops" / item["file"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != item["sha256"] or digest in seen:
            raise ValueError(item["file"])
        seen.add(digest)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(item["file"])
        h, w = image.shape[:2]
        x, y, right, bottom = item["box"]
        x, y = max(0, math.floor(x)), max(0, math.floor(y))
        right, bottom = min(w, math.ceil(right)), min(h, math.ceil(bottom))
        if right <= x or bottom <= y:
            raise ValueError(item["box"])
        patch = image[y:bottom, x:right]
        name = f"patches/{digest}.png"
        path = str(output / name)
        if not cv2.imwrite(path, patch) or not np.array_equal(cv2.imread(path), patch):
            raise OSError(path)
        rows.append(
            (name, item["label"], item["group"], item["split"] if pilot else "train")
        )
    with (output / "reviewed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "label", "group", "split"))
        writer.writerows(rows)
    print(Counter(row[1] for row in rows))


if __name__ == "__main__":
    main()
