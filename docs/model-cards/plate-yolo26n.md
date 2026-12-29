---
license: other
license_name: non-commercial-research-only
license_link: https://github.com/bmaged23/TrafficVision-AI
pipeline_tag: object-detection
library_name: ultralytics
tags:
  - object-detection
  - yolo26
  - license-plate
  - traffic
  - beta
base_model: Ultralytics/YOLO26
---

# TrafficVision licence plate detector: YOLO26n (beta)

> **Public beta.** Numbers come from a development evaluation, not a confirmatory benchmark. The licence is under review: Ultralytics YOLO weights are AGPL-3.0 and some training sources are non-commercial or share-alike. Use for non-commercial research only.

Finds licence plates in a frame; the plate crops are then read by the OCR stage of [TrafficVision AI](https://github.com/bmaged23/TrafficVision-AI).

| | |
|---|---|
| Base model | Ultralytics YOLO26n (COCO-pretrained), fine-tuned |
| Input size | 640 px (trained and used at 640) |
| Classes | 1 (`plate`) |
| File | `plate-yolo26n-finetuned-best.pt`, 5,436,741 bytes |
| SHA-256 | `dffe9f1c05be5f1dc85c0ab744421cef07362960725a252c786e1d4b2eb7fd60` |

## Training

Combined plate dataset of about 20.9 thousand training images from five sources: LPR (Roboflow), UC3M-LP, a UAE plate set, a European plate set and Open Images. Near-duplicates between splits were removed. Trained on Kaggle (a first run, then a continued run; the checkpoint records 50 epochs).

## Results

Test split of the same five sources (2,597 images, 640 px, IoU 0.5):

| Confidence | Precision | Recall | False plates | Missed |
|---|---|---|---|---|
| 0.15 | 87.2% | 95.5% | 466 | 150 |
| **0.20 (project default)** | 89.1% | 95.0% | 383 | 166 |
| 0.25 | 90.6% | 94.6% | 325 | 179 |
| 0.40 | 93.9% | 93.0% | 201 | 232 |

Ultralytics validation at 640 px: mAP50 96.1%, mAP50-95 72.3%. At 960 px mAP50-95 was lower (70.2%) and scoring took twice as long, so 640 px is recommended.

Open Images is the hardest source (recall 87% at 0.2); LPR is the easiest (98%).

## Usage

```python
from ultralytics import YOLO   # pip install ultralytics

model = YOLO("plate-yolo26n-finetuned-best.pt")
result = model.predict("frame.jpg", imgsz=640, conf=0.2)[0]
print(result.boxes.xyxy)
```

## Limitations

- Test images are plate photos, not dashcam video; results on moving traffic video may differ.
- Lower confidence finds a few more plates but adds about 4 to 5 false plates for every real one gained.
- Beta: no evaluation on other countries' plate styles beyond the sources above.
