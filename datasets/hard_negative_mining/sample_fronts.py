"""Sample additional train-only Open Images for front and mount review."""

from pathlib import Path
import cv2
import json
import hashlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from datasets.hard_negative_mining.open_images import download


def main():
    d = Path("data/staged/v5")
    out = d / "fronts"
    src = out / "extra"
    src.mkdir(exist_ok=True)
    ids = set((d / "train-ids.txt").read_text().splitlines()) - {
        f.stem for f in (d / "oi-train").glob("*.jpg")
    }
    sample = sorted(ids, key=lambda x: hashlib.sha256(x.encode()).digest())[:400]
    with ThreadPoolExecutor(5) as pool:
        ok = list(pool.map(lambda key: download(key, src), sample))
    (out / "extra.json").write_text(json.dumps(sample))
    for k in range(0, len(sample), 100):
        canvas = np.zeros((900, 1200, 3), np.uint8)
        for i in range(k, k + 100):
            if not ok[i]:
                continue
            im = cv2.imread(str(src / (sample[i] + ".jpg")))
            j = i - k
            x = j % 10 * 120
            y = j // 10 * 90
            canvas[y : y + 88, x : x + 118] = cv2.resize(im, (118, 88))
            cv2.putText(canvas, str(i), (x, y + 13), 0, 0.46, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"sheet{1000 + k}.jpg"), canvas)
    print(sum(ok))


if __name__ == "__main__":
    main()
