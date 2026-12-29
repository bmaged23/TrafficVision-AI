"""Prepare numbered vehicle crops for targeted negative review."""

import json
import csv
import cv2
import numpy as np
from pathlib import Path


def main():
    d = Path("data/staged/v5")
    out = d / "fronts"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    exclude = {r["group"] for r in csv.DictReader((d / "expanded/reviewed.csv").open())}
    rows = []

    def save(im, key):
        if min(im.shape[:2]) < 70:
            return
        idx = len(rows)
        rows.append(key)
        assert cv2.imwrite(str(out / f"{idx}.png"), im)

    for f in sorted((d / "decisions").glob("*.json")):
        row = json.loads(f.read_text())
        if row["key"] in exclude or row["key"].startswith("montreal"):
            continue
        im = cv2.imread(str(d / "crops" / row["file"]))
        save(im, row["file"])
    print("OI", len(rows), flush=True)
    src = d.parent / "vehicle-finetune/dataset"
    for f in sorted((src / "labels/train").glob("*.txt")):
        if "bdd-" + f.stem in exclude:
            continue
        boxes = []
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, w, h = map(float, line.split())
            if (
                c in [1, 3, 4]
                and w > 0.12
                and h > 0.13
                and 0.65 < w * 1.78 / h < 1.85
                and x - w / 2 > 0.005
                and x + w / 2 < 0.995
            ):
                boxes.append((x, y, w, h))
        if not boxes:
            continue
        im = cv2.imread(str(src / "images/train" / (f.stem + ".jpg")))
        H, W = im.shape[:2]
        for x, y, w, h in boxes:
            save(
                im[
                    max(0, int(H * (y - h / 2))) : int(H * (y + h / 2)),
                    int(W * (x - w / 2)) : int(W * (x + w / 2)),
                ],
                f.stem,
            )
        if len(rows) >= 850:
            break
    (out / "sources.json").write_text(json.dumps(rows))
    for start in range(0, len(rows), 100):
        canvas = np.zeros((900, 1200, 3), np.uint8)
        for i in range(start, min(len(rows), start + 100)):
            x = (i % 10) * 120
            y = ((i - start) // 10) * 90
            im = cv2.imread(str(out / f"{i}.png"))
            canvas[y : y + 88, x : x + 118] = cv2.resize(im, (118, 88))
            cv2.rectangle(canvas, (x, y), (x + 34, y + 15), (0, 0, 0), -1)
            cv2.putText(canvas, str(i), (x, y + 13), 0, 0.46, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"sheet{start}.jpg"), canvas)
    print(len(rows))


if __name__ == "__main__":
    main()
