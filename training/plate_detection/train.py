"""V4 crop experiment adapted from the Kaggle job for an extracted scratch tree."""

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    initial = args.initial.resolve(strict=True)
    output = args.output.resolve()
    if not __debug__:
        raise RuntimeError("Run without -O for split checks")
    output.mkdir(parents=True, exist_ok=False)
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available()
    splits = {}
    for split, expected in (("train", 26725), ("val", 3338), ("test", 3573)):
        files = sorted((root / "images" / split).rglob("*.jpg"))
        assert len(files) == expected, (split, len(files))
        assert all(
            (root / "labels" / f.relative_to(root / "images"))
            .with_suffix(".txt")
            .is_file()
            for f in files
        )
        splits[split] = files
    # Keep every original and add a fixed, reproducible degraded training subset.
    rng = random.Random(42)
    for f in rng.sample(splits["train"], 5345):
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        mode = rng.randrange(3)
        if mode == 0:
            k = rng.choice([3, 5, 7])
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1 / k
            im = cv2.filter2D(im, -1, kernel)
        elif mode == 1:
            scale = rng.uniform(0.45, 0.8)
            im = cv2.resize(
                cv2.resize(
                    im,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                ),
                (w, h),
            )
        else:
            im = np.clip(
                im.astype(np.float32) * rng.uniform(0.55, 1.35), 0, 255
            ).astype(np.uint8)
        out = f.with_name(f.stem + "_v4.jpg")
        assert not out.exists()
        assert cv2.imwrite(
            str(out), im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 85)]
        )
        label = (root / "labels" / f.relative_to(root / "images")).with_suffix(".txt")
        label.with_name(out.stem + ".txt").write_bytes(label.read_bytes())
    data = root / "v4.yaml"
    data.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [plate]\n"
    )
    model = YOLO(str(initial))
    print("Training 32070 images, validation 3338", flush=True)
    model.train(
        data=str(data),
        epochs=12,
        patience=4,
        imgsz=640,
        batch=32,
        device=0,
        workers=2,
        project=str(output),
        name="plate_v4",
        optimizer="AdamW",
        lr0=0.0003,
        warmup_epochs=1,
        mosaic=0.15,
        close_mosaic=3,
        fliplr=0,
        scale=0.25,
        translate=0.06,
        degrees=3,
        perspective=0.0001,
        seed=42,
        plots=False,
        verbose=False,
    )
    results = {}
    for name, weights in (("baseline", initial), ("v4", model.trainer.best)):
        m = YOLO(str(weights)).val(
            data=str(data),
            split="test",
            imgsz=640,
            batch=32,
            device=0,
            workers=2,
            plots=False,
            project=str(output),
            name=name + "_test",
        )
        results[name] = {k: float(v) for k, v in m.results_dict.items()}
        print(name, results[name], flush=True)
        (output / "comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
