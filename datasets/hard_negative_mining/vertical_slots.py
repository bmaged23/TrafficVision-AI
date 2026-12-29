"""Grille-only regions annotated on 138 x 98 Stanford Cars train thumbnails."""

import cv2
import json
import hashlib
import numpy as np
from pathlib import Path

root = Path("data/staged/v5/vertical")


def regions(split):
    seen = set()
    for i, x, y, r, b in json.loads(Path("docs/v5-jeep-boxes.json").read_text()):
        image = cv2.imread(str(root / str(i)))
        h, w = image.shape[:2]
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        group = "test" if int(digest[:8], 16) % 5 == 0 else "train"
        if split not in (group, "all"):
            continue
        patch = image[
            round(y * h / 98) : round(b * h / 98),
            round(x * w / 138) : round(r * w / 138),
        ]
        yield patch, group, i


if __name__ == "__main__":
    rows = list(regions("all"))
    sheet = np.zeros((((len(rows) + 9) // 10) * 62, 1200, 3), np.uint8)
    for j, (im, split, i) in enumerate(rows):
        x = j % 10 * 120
        y = j // 10 * 62
        sheet[y : y + 44, x : x + 118] = cv2.resize(im, (118, 44))
        cv2.putText(
            sheet,
            f"{i - 2127} {split}",
            (x, y + 58),
            0,
            0.42,
            (0, 255, 255) if split == "test" else (160, 240, 160),
            1,
        )
    print(len(rows), sum(s == "test" for _, s, _ in rows))
    cv2.imwrite(str(root / "contact300.jpg"), sheet, [1, 80])
