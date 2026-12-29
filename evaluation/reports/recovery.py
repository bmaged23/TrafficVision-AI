from evaluation.benchmarks.recovery import replay, out, d
import cv2
import numpy as np


def main():
    tiles = []
    for name in ("minute", "street", "highway"):
        _, frames, examples = replay(name)
        picks = {}
        for (track, kept), items in examples.items():
            if kept and name == "highway":
                continue
            for ix in sorted(set([0, len(items) // 2, len(items) - 1])):
                i, p = items[ix]
                picks.setdefault(i, []).append((track, p, kept))
        cap = cv2.VideoCapture(
            str(
                d.parent / "video-demo/traffic-full.mp4"
                if name == "minute"
                else out / (name + ".mp4")
            )
        )
        for i in range(max(picks, default=-1) + 1):
            assert cap.grab()
            if i not in picks:
                continue
            ok, im = cap.retrieve()
            assert ok
            for track, p, kept in picks[i]:
                x, y, r, b = map(round, dict(frames[i][1])[track])
                x, y = max(0, x), max(0, y)
                crop = im[y:b, x:r]
                k = min(282 / crop.shape[1], 128 / crop.shape[0])
                crop = cv2.resize(crop, None, fx=k, fy=k)
                left, top, right, bottom = p["box"]
                cv2.rectangle(
                    crop,
                    (round((left - x) * k) - 2, round((top - y) * k) - 2),
                    (round((right - x) * k) + 2, round((bottom - y) * k) + 2),
                    (110, 255, 90),
                    1,
                )
                tile = np.full((160, 290, 3), 23, np.uint8)
                tile[: crop.shape[0], : crop.shape[1]] = crop
                cv2.putText(
                    tile,
                    f"{name} #{track} f{i} " + ("kept" if kept else "added"),
                    (5, 150),
                    0,
                    0.51,
                    (215, 235, 240),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
        cap.release()
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(
        str(out / "V5-recovery-review.jpg"),
        np.vstack([np.hstack(tiles[j : j + 4]) for j in range(0, len(tiles), 4)]),
    )


if __name__ == "__main__":
    main()
