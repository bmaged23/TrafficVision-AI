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

# YOLO26n · Plate detection in still images

**Find license plate boxes in photographs with a single-class detector.**

[![bola23/trafficvision-plate-yolo26n](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--plate--yolo26n-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-yolo26n)

[Files and versions](https://huggingface.co/bola23/trafficvision-plate-yolo26n/tree/main) · [Inference](#usage) · [Results](#results) · [License](https://huggingface.co/bola23/trafficvision-plate-yolo26n/blob/main/LICENSE.md)



</div>

## Architecture

![YOLO26n · Plate detection in still images inference stages](https://huggingface.co/bola23/trafficvision-plate-yolo26n/resolve/main/assets/architecture.svg)

The [YOLO26n](https://docs.ultralytics.com/models/yolo26/) backbone and feature pyramid feed a plate-specific detection head. This checkpoint was trained on still images.

| | |
|---|---|
| Base model | Ultralytics YOLO26n (COCO-pretrained), fine-tuned |
| Input size | 640 px (trained and used at 640) |
| Classes | 1 (`plate`) |
| File | `plate-yolo26n-finetuned-best.pt`, 5,436,741 bytes |
| SHA-256 | `dffe9f1c05be5f1dc85c0ab744421cef07362960725a252c786e1d4b2eb7fd60` |

### Training

Combined plate dataset of about 20.9 thousand training images from five sources: LPR (Roboflow), UC3M-LP, a UAE plate set, a European plate set and Open Images. Near-duplicates between splits were removed. Trained on Kaggle (a first run, then a continued run; the checkpoint records 50 epochs).

## Results

![Confidence sweep on 2,597 test images · precision and recall in percent](https://huggingface.co/bola23/trafficvision-plate-yolo26n/resolve/main/assets/results.svg)

The COCO model has no license plate class. It cannot provide a like-for-like plate AP baseline without a task-specific head. The chart compares two operating points of this checkpoint.

Test split of the same five sources (2,597 images, 640 px, IoU 0.5):

| Confidence | Precision | Recall | False plates | Missed |
|---|---|---|---|---|
| 0.15 | 87.2% | 95.5% | 466 | 150 |
| **0.20 (example cutoff)** | 89.1% | 95.0% | 383 | 166 |
| 0.25 | 90.6% | 94.6% | 325 | 179 |
| 0.40 | 93.9% | 93.0% | 201 | 232 |

Ultralytics validation at 640 px: mAP50 96.1%, mAP50-95 72.3%. At 960 px mAP50-95 was lower (70.2%) and scoring took twice as long, so 640 px is recommended.

Open Images is the hardest source (recall 87% at 0.2); LPR is the easiest (98%).

## Download

```bash
python -m pip install huggingface_hub ultralytics
hf download bola23/trafficvision-plate-yolo26n plate-yolo26n-finetuned-best.pt --local-dir .
```

## Usage

```python
from ultralytics import YOLO   # pip install ultralytics

model = YOLO("plate-yolo26n-finetuned-best.pt")
result = model.predict("frame.jpg", imgsz=640, conf=0.2)[0]
print(result.boxes.xyxy)
```

## License and attribution

The YOLO26n fine-tune is offered under [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). Retain notices and follow the [Ultralytics terms](https://www.ultralytics.com/license), including corresponding source obligations where applicable.

Review source-specific permissions before redistribution. The COCO initialization and the training data are separate from this grant. These grants cover only rights held by the author. Training images and third-party components retain their own terms.

Suggested credit: **Bola Maged**, [YOLO26n · Plate detection in still images](https://huggingface.co/bola23/trafficvision-plate-yolo26n).
