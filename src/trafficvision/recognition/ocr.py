"""Plate detection followed by locally fine-tuned Latin OCR."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np
import keras
import torch
from ultralytics import YOLO
from fast_plate_ocr.train.model.config import load_plate_config_from_yaml
from fast_plate_ocr.train.model.model_schema import load_model_config_from_yaml
from fast_plate_ocr.train.model.model_builders import build_model
from fast_plate_ocr.inference.plate_recognizer import _load_image_from_source
from fast_plate_ocr.core.process import preprocess_image, postprocess_output
from trafficvision.paths import ASSETS as ROOT


class PlateOCR:
    def __init__(
        self,
        confidence=0.25,
        padding=0.05,
        device="cpu",
        ocr_model=None,
        compare_ocr_model=None,
        imgsz=640,
        plate_model=None,
    ):
        self.imgsz = imgsz
        self.confidence = confidence
        self.padding = padding
        self.device = device
        if device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("GPU requested but CUDA is unavailable")
        onnx_ok = (
            ROOT / "data/staged/models/license-plate-finetune-v1n.onnx"
        ).exists()  # CPU uses the ONNX copy when it exists, else the .pt
        model = (
            "license-plate-finetune-v1n.onnx"
            if device == "cpu" and onnx_ok
            else "license-plate-finetune-v1n.pt"
        )
        self.detector = YOLO(
            str(plate_model or ROOT / "data/staged/models" / model), task="detect"
        )
        self.cfg = load_plate_config_from_yaml(
            ROOT / "data/staged/ocr-finetune/models/plate.yaml"
        )
        from keras.src.backend.torch.core import device_scope

        with device_scope("cpu"):
            self.ocr = build_model(
                load_model_config_from_yaml(
                    ROOT / "data/staged/ocr-finetune/models/model.yaml"
                ),
                self.cfg,
                enable_region_head=False,
            )
            self.ocr.load_weights(ROOT / "experiments/m2/ocr-model/best.keras")
        self.full = self.alt = (
            None  # optional full .keras models (fast-plate-ocr trainer output: plate + region heads)
        )
        if ocr_model:
            self.full = keras.saving.load_model(ocr_model, compile=False)
        if compare_ocr_model:
            self.alt = (
                self.ocr
                if compare_ocr_model == "default"
                else keras.saving.load_model(compare_ocr_model, compile=False)
            )
        if device != "cpu":
            self.ocr.to("cuda:0")
            if next(self.ocr.parameters()).device.type != "cuda":
                raise RuntimeError("OCR model is not on GPU")

    def _read_batch(self, model, batch):
        output = model(batch, training=False)
        output = (
            output["plate"]
            if isinstance(output, dict)
            else (output[0] if isinstance(output, (list, tuple)) else output)
        )
        predictions = postprocess_output(
            keras.ops.convert_to_numpy(output),
            self.cfg.max_plate_slots,
            self.cfg.alphabet,
            pad_char=self.cfg.pad_char,
        )
        return [prediction.plate for prediction in predictions]

    def _prepare_box(self, image, xyxy):
        w, h = image.size
        x0, y0, x1, y1 = xyxy
        dx, dy = (x1 - x0) * self.padding, (y1 - y0) * self.padding
        crop = (
            max(0, int(x0 - dx)),
            max(0, int(y0 - dy)),
            min(w, int(x1 + dx + 0.999)),
            min(h, int(y1 + dy + 0.999)),
        )
        if crop[0] >= crop[2] or crop[1] >= crop[3]:
            return None
        pixels = np.asarray(image.crop(crop), dtype=np.uint8)
        return preprocess_image(_load_image_from_source(pixels, self.cfg))

    def read_boxes(self, boxes):
        """Read (PIL image, box) pairs in one batch, preserving invalid crops as None."""
        outputs, valid, crops = [], [], []
        for image, box in boxes:
            crop = self._prepare_box(image, box)
            if crop is not None:
                valid.append(len(outputs))
                crops.append(crop)
            outputs.append(None)
        if crops:
            batch = crops[0] if len(crops) == 1 else np.concatenate(crops, axis=0)
            with torch.inference_mode():
                text = self._read_batch(
                    self.full if self.full is not None else self.ocr, batch
                )
                alt = (
                    self._read_batch(self.alt, batch)
                    if self.alt is not None
                    else [None] * len(text)
                )
            for index, primary, alternative in zip(valid, text, alt, strict=True):
                outputs[index] = (primary, alternative)
        return outputs

    def read_box(self, image, xyxy):
        """Read one full-resolution box using the same preprocessing as the batch reader."""
        return self.read_boxes([(image, xyxy)])[0]

    def __call__(self, image):
        """Process a PIL image, returning pixel boxes, detection confidence and plate text."""
        image = image.convert("RGB")
        w, h = image.size
        detections = self.detector.predict(
            source=np.asarray(image)[:, :, ::-1].copy(),
            device=self.device,
            imgsz=self.imgsz,
            conf=self.confidence,
            verbose=False,
        )[0]
        out = []
        for b in detections.boxes:
            x0, y0, x1, y1 = [float(x) for x in b.xyxy[0].tolist()]
            r = self.read_box(image, (x0, y0, x1, y1))
            if r is None:
                continue
            text, alt = r
            out.append(
                {
                    "box": [x0, y0, x1, y1],
                    "confidence": float(b.conf[0]),
                    "text": text,
                    "text_alt": alt,
                }
            )
        return out
