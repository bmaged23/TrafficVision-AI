"""Train CCT-S, blend compatible checkpoints or measure exact plate accuracy."""

import argparse
import csv
import os
import subprocess
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")


def blend(base, adapted):
    if not base or len(base) != len(adapted):
        raise ValueError("Incompatible checkpoint lengths")
    result = []
    for a, b in zip(base, adapted, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Incompatible weight tensors")
        result.append(
            (0.30 * a + 0.70 * b).astype(a.dtype) if a.dtype.kind == "f" else b
        )
    return result


def evaluate(model, config, annotations):
    import keras
    import numpy as np
    from fast_plate_ocr.core.process import postprocess_output, preprocess_image
    from fast_plate_ocr.inference.plate_recognizer import _load_image_from_source
    from fast_plate_ocr.train.model.config import load_plate_config_from_yaml
    from PIL import Image

    cfg = load_plate_config_from_yaml(config)
    total = correct = 0
    with annotations.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = row["plate_text"].strip()
            if not label:
                raise ValueError("Empty reference")
            with Image.open(annotations.parent / row["image_path"]) as image:
                batch = preprocess_image(
                    _load_image_from_source(np.asarray(image.convert("RGB")), cfg)
                )
            output = model(batch, training=False)
            if isinstance(output, dict):
                output = output["plate"]
            elif isinstance(output, (tuple, list)):
                output = output[0]
            text = postprocess_output(
                keras.ops.convert_to_numpy(output),
                cfg.max_plate_slots,
                cfg.alphabet,
                pad_char=cfg.pad_char,
            )[0].plate
            correct += int(text == label)
            total += 1
    if not total:
        raise ValueError("No test crops")
    print({"correct": correct, "total": total, "exact_match": correct / total})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, fields in {
        "train": "data output",
        "blend": "base adapted output",
        "evaluate": "checkpoint config annotations",
    }.items():
        sub = commands.add_parser(action)
        for field in fields.split():
            sub.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "train":
        data = args.data.resolve()
        models = data / "models"
        subprocess.run(
            [
                "fast-plate-ocr",
                "train",
                "--model-config-file",
                models / "model.yaml",
                "--plate-config-file",
                models / "plate.yaml",
                "--annotations",
                data / "train.csv",
                "--val-annotations",
                data / "validation.csv",
                "--weights-path",
                models / "pretrained.keras",
                "--use-ema",
                "--region-loss-weight",
                "0",
                "--epochs",
                "3",
                "--lr",
                "0.0001",
                "--batch-size",
                "16",
                "--seed",
                "42",
                "--output-dir",
                args.output.resolve(),
                "--validate-dataset",
                "error",
            ],
            cwd=data,
            check=True,
        )
        return
    import keras
    from fast_plate_ocr.train.model import model_builders  # noqa: F401

    def load(path):
        return keras.saving.load_model(path, compile=False)

    if args.action == "blend":
        if args.output.exists():
            raise FileExistsError(args.output)
        base = load(args.base)
        adapted = load(args.adapted)
        adapted.set_weights(blend(base.get_weights(), adapted.get_weights()))
        adapted.save(args.output)
    else:
        evaluate(load(args.checkpoint), args.config, args.annotations)


if __name__ == "__main__":
    main()
