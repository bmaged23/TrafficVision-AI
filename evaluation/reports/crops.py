"""Audit only crops referenced by source manifests and write local contact sheets."""

import hashlib
import json
from pathlib import Path
from collections import Counter
import cv2
import numpy as np


def main():
    d = Path("data/staged/v5")
    rows = []
    seen = set()
    missing = 0
    for manifest in sorted((d / "crops").glob("*.json")):
        for entry in json.loads(manifest.read_text()):
            path = d / "crops" / entry["file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert path.stat().st_size and cv2.imread(str(path)) is not None, path
            if digest in seen:
                continue
            seen.add(digest)
            f = d / "decisions" / (path.stem + ".json")
            if not f.exists():
                missing += 1
                continue
            row = json.loads(f.read_text())
            assert row["sha256"] == digest and row["key"] == manifest.stem
            rows.append(row)
    print("Crops", len(seen), "pending", missing, Counter(r["queue"] for r in rows))
    for group in ["hard_review", "conflict", "video_review", "quiet_candidate"]:
        items = sorted(
            [r for r in rows if r["queue"] == group],
            key=lambda r: (-(r["v4"] or [None, 0])[1], r["file"]),
        )
        if not items:
            continue
        print(group, len(items), "V4 hits", sum(bool(r["v4"]) for r in items))
        (d / (group + ".json")).write_text(json.dumps(items, indent=1))
        for page in range(0, len(items), 20):
            sample = items[page : page + 20]
            sheet = np.zeros((((len(sample) + 3) // 4) * 135, 800, 3), np.uint8)
            for j, row in enumerate(sample):
                im = cv2.imread(str(d / "crops" / row["file"]))
                h, w = im.shape[:2]
                scale = min(198 / w, 111 / h)
                width, height = max(1, round(w * scale)), max(1, round(h * scale))
                left, top = (198 - width) // 2, 22 + (111 - height) // 2
                tile = np.full((133, 198, 3), 20, np.uint8)
                tile[top : top + height, left : left + width] = cv2.resize(
                    im, (width, height)
                )
                im = tile
                caption = str(j + page)
                boxes = []
                if row["v4"]:
                    box, score = row["v4"]
                    boxes.append((box, (0, 196, 255), 2))
                    caption += f" V4 {score:.2f}"
                if row["other"]:
                    caption += f" V9 {max(t[1] for t in row['other']):.2f}"
                    boxes.extend((box, (245, 220, 35), 0) for box, _ in row["other"])
                for box, colour, pad in boxes:
                    x, y, r, b = [
                        round(a * k) for a, k in zip(box, [width / w, height / h] * 2)
                    ]
                    cv2.rectangle(
                        im,
                        (left + x - pad, top + y - pad),
                        (left + r + pad, top + b + pad),
                        colour,
                        1,
                    )
                cv2.putText(
                    im, caption, (4, 17), 0, 0.43, (224, 240, 240), 1, cv2.LINE_AA
                )
                a, c = divmod(j, 4)
                sheet[a * 135 : a * 135 + 133, c * 200 : c * 200 + 198] = im
            cv2.imwrite(str(d / f"{group}-{page}.jpg"), sheet)
    if missing:
        print("PARTIAL review only")


if __name__ == "__main__":
    main()
