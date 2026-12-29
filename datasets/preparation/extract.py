from pathlib import Path
import os
import json
import cv2
import torch
from ultralytics import YOLO


def main():
    d = Path("data/staged/v5")
    out = d / "crops"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    detector = YOLO("data/staged/vehicle-runs-local-v1/yolo26n/weights/best.pt")
    print(detector.names, flush=True)

    def model(images):
        pred = detector.predict(
            images, device="cpu", imgsz=640, conf=0.6, verbose=False
        )[0]
        return [
            [
                (row[:4], detector.names[int(row[5])], row[4])
                for row in pred.boxes.data.tolist()
                if detector.names[int(row[5])]
                in {"car", "truck", "bus", "motorcycle", "motorbike", "van"}
            ]
        ]

    def save(im, key):
        record = out / (key + ".json")
        if record.exists() and record.stat().st_size:
            try:
                if all(
                    (out / r["file"]).stat().st_size
                    for r in json.loads(record.read_text())
                ):
                    return
            except (OSError, ValueError):
                pass
        H, W = im.shape[:2]
        items = []
        for j, (box, label, score) in enumerate(model([im])[0]):
            x, y, r, b = box
            if score < 0.6 or label == "bicycle" or min(r - x, b - y) < 16:
                continue
            dx, dy = (r - x) * 0.05, (b - y) * 0.05
            left, t = max(0, int(x - dx)), max(0, int(y - dy))
            crop = im[t : min(H, int(b + dy)), left : min(W, int(r + dx))]
            name = f"{key}-{j}.jpg"
            assert cv2.imwrite(str(out / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 96])
            with (out / name).open("rb") as image:
                os.fsync(image.fileno())
            items.append(
                dict(
                    key=key,
                    file=name,
                    vehicle=[x - left, y - t, r - left, b - t],
                    label=label,
                )
            )
        temp = record.with_suffix(".tmp")
        temp.write_text(json.dumps(items))
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        temp.replace(record)

    allowed = set((d / "train-ids.txt").read_text().splitlines())
    for sp in ("validation", "test"):
        allowed -= set((d / (sp + "-ids.txt")).read_text().splitlines())
    for i, f in enumerate(sorted((d / "oi-train").glob("*.jpg"))):
        assert f.stem in allowed
        save(cv2.imread(str(f)), f.stem)
        if i % 20 == 0:
            print("oi", i + 1, flush=True)
    for s in range(90, 210):
        f = d / "frames" / f"{s:03d}.jpg"
        im = cv2.imread(str(f))
        if im is None:
            raise ValueError(f)
        save(im, "montreal-" + str(s))
        if s % 10 == 0:
            print("Montreal", s, flush=True)
    os.sync()
    print("DONE")


if __name__ == "__main__":
    main()
