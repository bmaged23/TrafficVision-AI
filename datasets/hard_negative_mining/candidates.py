"""Mine candidates without ever writing training labels."""

from pathlib import Path
import os
import json
import hashlib
from collections import Counter
from types import SimpleNamespace

from trafficvision.detection.selection import select_plate


def route(key, best, other):
    if key.startswith("montreal-"):
        return "video_review" if best else "unlabelled"
    if other:
        return "conflict"
    return "hard_review" if best else "quiet_candidate"


def main():
    import cv2
    import torch
    from ultralytics import YOLO
    from open_image_models import create_detector

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root = Path("data/staged/v5")
    d = root / "crops"
    out = root / "decisions"
    out.mkdir(exist_ok=True)
    a = SimpleNamespace(
        **json.loads(Path("configs/inference/video-demo.json").read_text())
    )
    v4 = Path("data/staged/v4/download/plate_v4/weights/best.pt")
    assert (
        hashlib.sha256(v4.read_bytes()).hexdigest()
        == "db2acf4b28ba7091b53e9236bcaddb510d3803b781f734c7754590c93d2a6eb8"
    )
    detector = YOLO(str(v4))
    check = create_detector(
        "yolo-v9-s-608-license-plate-end2end",
        conf_thresh=0.15,
        providers=["CPUExecutionProvider"],
    )
    seen = set()
    stats = Counter()
    for i, record in enumerate(sorted(d.glob("*.json"))):
        for row in json.loads(record.read_text()):
            f = d / row["file"]
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            if digest in seen:
                stats["duplicate"] += 1
                continue
            seen.add(digest)
            dst = out / (f.stem + ".json")
            if (
                dst.exists()
                and dst.stat().st_size
                and json.loads(dst.read_text())["sha256"] == digest
            ):
                stats[json.loads(dst.read_text())["queue"]] += 1
                continue
            im = cv2.imread(str(f))
            pred = detector.predict(
                im, device="cpu", conf=a.plate_conf, imgsz=640, verbose=False
            )[0]
            best, _ = select_plate(
                row["vehicle"], [(x[:4], x[4]) for x in pred.boxes.data.tolist()], a
            )
            other = [
                [list(map(float, q.bounding_box.xyxy)), float(q.confidence)]
                for q in check.predict(im)
            ]
            row.update(
                sha256=digest,
                v4=best,
                other=other,
                queue=route(row["key"], best, other),
            )
            stats[row["queue"]] += 1
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            with tmp.open("rb") as fp:
                os.fsync(fp.fileno())
            tmp.replace(dst)
        if i % 50 == 0:
            print(i, stats, flush=True)
    assert seen
    print("DONE", stats)
    (root / "pilot.json").write_text(json.dumps(stats, indent=2))
    os.sync()


if __name__ == "__main__":
    main()
