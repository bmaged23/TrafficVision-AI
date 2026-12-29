---
license: agpl-3.0
pipeline_tag: object-detection
tags:
- computer-vision
- license-plate-detection
- yolo26n
library_name: ultralytics
---

<div align="center">

# YOLO26n · Plate detection on vehicle crops

**Locate license plates inside a vehicle image and return their pixel coordinates.**

![Ultralytics](https://img.shields.io/badge/Ultralytics-334155) ![YOLO26n](https://img.shields.io/badge/YOLO26n-2563eb) ![Object detection](https://img.shields.io/badge/Object%20detection-0f766e) ![640 px · 1 class](https://img.shields.io/badge/640%20px%20%C2%B7%201%20class-6554b6) [![AGPL-3.0](https://img.shields.io/badge/AGPL--3.0-23733c)](https://huggingface.co/bola23/yolo26n-plate-detection/blob/main/LICENSE.md)

[Files and versions](https://huggingface.co/bola23/yolo26n-plate-detection/tree/main) · [Inference](#usage) · [Results](#results) · [License](https://huggingface.co/bola23/yolo26n-plate-detection/blob/main/LICENSE.md)



</div>

## Architecture

![YOLO26n · Plate detection on vehicle crops inference stages](https://huggingface.co/bola23/yolo26n-plate-detection/resolve/main/assets/architecture.svg)

The nano [YOLO26](https://docs.ultralytics.com/models/yolo26/) network extracts features at multiple scales and predicts a single class, `plate`. Feed a vehicle crop and use `xyxy` coordinates in that crop. Add the crop origin to map the box back to its source frame.

| Setting | Value |
| --- | --- |
| Initialization | Round 1 vehicle-crop checkpoint |
| Training / validation | 32,070 / 3,338 images |
| Optimizer | AdamW, initial LR 0.0003, one warmup epoch |
| Schedule | Up to 12 epochs, patience 4, batch 32, seed 42 |
| Augmentation | Mosaic 0.15, rotation ±3°, scale 0.25, no horizontal flip |
| Inference | 640 px, confidence 0.20 as a proposal floor |
| Export | 708 state tensors matched the source after metadata removal |

## Results

![3,573 test images · 3,243 annotated plates · Ultralytics validation at 640 px · percent](https://huggingface.co/bola23/yolo26n-plate-detection/resolve/main/assets/results.svg)

**mAP50–95 improved by 2.55 percentage points.** Both runs used the same test split, evaluator and input size.

| Metric | Round 1 | V4 |
| --- | ---: | ---: |
| Precision | 97.66% | 98.10% |
| Recall | 95.29% | 97.17% |
| mAP50 | 97.87% | 98.63% |
| mAP50–95 | 74.26% | 76.81% |

These are validation summaries. The precision and recall rows are not measurements at the example’s fixed 0.20 cutoff. Grilles and empty mounts can produce false detections. The COCO model has no license plate class. It cannot provide a like-for-like plate AP baseline without a task-specific head.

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

## License and attribution

The YOLO26n fine-tune is offered under [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). Retain notices and follow the [Ultralytics terms](https://www.ultralytics.com/license), including corresponding source obligations where applicable.

Review source-specific permissions before redistribution. The COCO initialization and the training data are separate from this grant. These grants cover only rights held by the author. Training images and third-party components retain their own terms.

Suggested credit: **Bola Maged**, [YOLO26n · Plate detection on vehicle crops](https://huggingface.co/bola23/yolo26n-plate-detection).
