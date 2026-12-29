"""Train RF-DETR or score vehicle predictions against COCO-format labels."""

import argparse
from pathlib import Path

CLASSES = ("bicycle", "car", "motorcycle", "bus", "truck")
ROAD = {"car", "bus", "truck"}


def evaluate(args):
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from rfdetr import RFDETR, RFDETRMedium

    truth = COCO(str(args.dataset / "_annotations.coco.json"))
    ids = {cat["name"]: i for i, cat in truth.cats.items()}
    if set(ids) != set(CLASSES):
        raise ValueError(f"Expected {CLASSES}")
    if args.model == "yolo":
        from ultralytics import YOLO

        model = YOLO("yolo26m.pt")
    else:
        model = (
            RFDETRMedium()
            if args.model == "base"
            else RFDETR.from_checkpoint(str(args.weights))
        )
    detections = []
    for image_id, meta in truth.imgs.items():
        with Image.open(args.dataset / meta["file_name"]) as image:
            rgb = image.convert("RGB")
        if args.model == "yolo":
            result = model.predict(
                rgb, imgsz=960, conf=0.001, max_det=100, verbose=False
            )[0]
            rows = result.boxes.data.tolist()
            names = result.names
        else:
            result = model.predict(rgb, threshold=0.001)
            rows = (
                [*box, score, cls]
                for box, score, cls in zip(
                    result.xyxy, result.confidence, result.class_id, strict=True
                )
            )
            names = model.class_names
        for x, y, right, bottom, score, cls in rows:
            name = names[int(cls)]
            if name in ids:
                detections.append(
                    {
                        "image_id": image_id,
                        "category_id": ids[name],
                        "bbox": list(map(float, [x, y, right - x, bottom - y])),
                        "score": float(score),
                    }
                )
    if not detections:
        raise ValueError("No matching predictions. Check class names.")
    pred = truth.loadRes(detections)
    for merged in (False, True):
        if merged:
            for data in (truth, pred):
                data.dataset["annotations"] = [
                    a
                    for a in data.dataset["annotations"]
                    if a["category_id"] in {ids[n] for n in ROAD}
                ]
                for a in data.dataset["annotations"]:
                    a["category_id"] = ids["car"]
                data.createIndex()
        scorer = COCOeval(truth, pred, "bbox")
        if merged:
            scorer.params.catIds = [ids["car"]]
        scorer.evaluate()
        scorer.accumulate()
        scorer.summarize()
        if merged:
            tp = fp = total = 0
            for record in scorer.evalImgs:
                if record is None or record["aRng"] != scorer.params.areaRng[0]:
                    continue
                total += int((record["gtIgnore"] == 0).sum())
                for score, match, ignore in zip(
                    record["dtScores"],
                    record["dtMatches"][0],
                    record["dtIgnore"][0],
                    strict=True,
                ):
                    if score >= 0.25 and not ignore:
                        tp += int(bool(match))
                        fp += int(not match)
            print(
                {
                    "recall": tp / total if total else None,
                    "false_alarms": fp,
                    "matched": tp,
                    "references": total,
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--model", choices=["base", "adapted", "yolo"], default="adapted"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", default="runs/vehicles")
    args = parser.parse_args()
    if args.mode == "train":
        if args.model != "adapted" or args.weights:
            parser.error("Training starts from RF-DETR Medium")
        from rfdetr import RFDETRMedium

        RFDETRMedium().train(
            resolution=960,
            dataset_dir=str(args.dataset),
            epochs=4,
            batch_size="auto",
            num_workers=3,
            output_dir=args.output,
            use_ema=True,
        )
    else:
        if args.model == "adapted" and not args.weights:
            parser.error("Supply --weights for adapted RF-DETR")
        evaluate(args)


if __name__ == "__main__":
    main()
