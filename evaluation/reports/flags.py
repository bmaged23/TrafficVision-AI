"""Flag persistent rejections and inspect repeated accepted and recovered regions."""

from evaluation.benchmarks.windows import sources, check, out
from trafficvision.verification.recovery import recover
from trafficvision.verification.temporal import apply
import json
import cv2
import csv
import numpy as np
from collections import defaultdict


def main():
    threshold = check()["threshold"]
    panels = []
    with (out / "flags.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow("id scene track flag count frame1 frame2 frame3".split())
        for name in sources:
            frames = list(map(json.loads, (out / (name + ".jsonl")).open()))
            old = apply(frames, threshold=threshold)
            new = recover(frames, threshold)
            groups = defaultdict(list)
            for (i, p), a, b in zip(
                ((i, p) for i, _, ps in frames for p in ps), old, new, strict=True
            ):
                groups[p["car"]].append((i, p, a, b))
            picks = defaultdict(list)
            for t, events in groups.items():
                kept = [e for e in events if e[3]]
                added = [e for e in kept if not e[2]]
                if len(kept) >= 3:
                    flag = "recovered" if len(added) >= 3 else "accepted"
                    samples = added if flag == "recovered" else kept
                elif not kept and len(events) >= 10:
                    flag = "blocked"
                    samples = events
                else:
                    continue
                idx = len(panels)
                panel = np.full((99, 510, 3), 23, np.uint8)
                cv2.putText(
                    panel,
                    f"{idx}  {name} #{t}  {flag}  {len(samples)}",
                    (4, 94),
                    0,
                    0.46,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(panel)
                chosen = [samples[k] for k in (0, len(samples) // 2, len(samples) - 1)]
                writer.writerow(
                    [idx, name, t, flag, len(samples), *[e[0] for e in chosen]]
                )
                for j, (i, p, _, _) in enumerate(chosen):
                    picks[i].append((panel, j, p))
            cap = cv2.VideoCapture(str(next(out.glob(sources[name]))))
            for i in range(100):
                assert cap.grab()
                if i not in picks:
                    continue
                ok, im = cap.retrieve()
                assert ok
                for panel, j, p in picks[i]:
                    x, y, r, b = p["box"]
                    w = max(8, r - x)
                    left, u = (
                        max(0, int(x - w * 0.5)),
                        max(0, int((y + b) / 2 - w * 0.48)),
                    )
                    patch = im[u : int((y + b) / 2 + w * 0.48), left : int(r + w * 0.5)]
                    panel[:76, j * 170 : j * 170 + 166] = cv2.resize(patch, (166, 76))
            cap.release()
    print(len(panels))
    for n in range(0, len(panels), 18):
        items = panels[n : n + 18]
        if len(items) % 2:
            items.append(np.zeros_like(items[0]))
        cv2.imwrite(
            str(out / f"flags-{n}.jpg"),
            np.vstack([np.hstack(items[i : i + 2]) for i in range(0, len(items), 2)]),
        )


if __name__ == "__main__":
    main()
