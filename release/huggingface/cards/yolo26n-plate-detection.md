---
pipeline_tag: object-detection
tags:
- yolo26n
- ultralytics
- license-plate
- computer-vision
---

# YOLO26n — Plate Detection

[Vehicle detection](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) → **Plate detection** → [Plate verification](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) → [Plate OCR](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s)

Locate plates inside vehicle crops. The fine-tuned YOLO26n detector returns bounding boxes and confidence scores for one class. Pass each proposed crop to the verifier before reading its characters.

## Download

```bash
python -m pip install -U huggingface_hub
hf download bola23/yolo26n-plate-detection plate-detector-v4.pt --local-dir .
```

Check the SHA-256 digest before loading the checkpoint.

```text
0849f46b1af5de46351fc62b65854a2f4e66690be3b6e74ff2d5786c7d067007  plate-detector-v4.pt
```

## Usage

```python
# pip install ultralytics==8.4.231
from ultralytics import YOLO

model = YOLO("plate-detector-v4.pt")
result = model.predict("vehicle.jpg", imgsz=640, conf=0.20)[0]
for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
    print(box, score)
```

## Training, evaluation and limitations

The V4 training run fine-tuned YOLO26n at 640 pixels. The V5 pipeline uses 0.20 as the proposal threshold. Grilles, lettering and empty mounts can pass this threshold. Small or blurred plates can be missed.

The release removes machine paths and training history. All 708 state tensors matched the source checkpoint. This is an integrity check. End-to-end OCR scores and verifier recall cannot be attributed to this detector alone.

Review the [Ultralytics terms](https://www.ultralytics.com/license) and training-source permissions before redistribution.

Use authorized imagery and protect identifying information. This card grants no rights to the underlying training data.
