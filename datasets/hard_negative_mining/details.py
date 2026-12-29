"""Generate candidate vehicle details for visual review. Only train split is eligible."""

from pathlib import Path
import cv2
import json
import numpy as np
import hashlib

base = Path("data/staged")
src = base / "vehicle-finetune/dataset"
out = base / "v5/expanded"


def generate():
    out.mkdir(exist_ok=True, parents=True)
    records = []
    cv2.setNumThreads(1)
    for f in sorted((src / "labels/train").glob("*.txt")):
        vehicles = []
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, w, h = map(float, line.split())
            if (
                c in (1, 3, 4)
                and w > 0.09
                and h > 0.09
                and x - w / 2 > 0.005
                and x + w / 2 < 0.995
            ):
                vehicles.append((w * h, x, y, w, h))
        if not vehicles:
            continue
        im = cv2.imread(str(src / "images/train" / (f.stem + ".jpg")))
        H, W = im.shape[:2]
        for _, x, y, w, h in sorted(vehicles, reverse=True)[:2]:
            a, b = int(W * (x - 0.165 * w)), int(H * (y + 0.015 * h))
            r, s = int(W * (x + 0.165 * w)), int(H * (y + 0.165 * h))
            patch = im[b:s, a:r]
            if min(patch.shape[:2]) < 10:
                continue
            idx = len(records)
            assert cv2.imwrite(str(out / f"{idx}.png"), patch)
            records.append(
                dict(
                    source=f.stem,
                    box=[a, b, r, s],
                    sha256=hashlib.sha256(patch.tobytes()).hexdigest(),
                )
            )
        if len(records) >= 400:
            break
    (out / "candidates.json").write_text(json.dumps(records))
    print(len(records))
    for k in range(0, len(records), 100):
        sheet = np.zeros((600, 1150, 3), np.uint8)
        for i in range(k, min(k + 100, len(records))):
            a, b = divmod(i - k, 10)
            y, x = a * 60, b * 115
            patch = cv2.imread(str(out / f"{i}.png"))
            sheet[y : y + 44, x : x + 112] = cv2.resize(patch, (112, 44))
            cv2.putText(sheet, str(i), (x, y + 57), 0, 0.43, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"review{k}.jpg"), sheet)


if __name__ == "__main__":
    generate()
