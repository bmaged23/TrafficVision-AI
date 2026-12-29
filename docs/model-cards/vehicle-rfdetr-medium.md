---
license: other
license_name: cc-by-4.0-contributions
license_link: LICENSE.md
pipeline_tag: object-detection
tags:
- computer-vision
- vehicle-detection
- rf-detr
base_model: Roboflow/rf-detr-medium
---

<div align="center">

# RF-DETR Medium · Vehicle detection

**Detect bicycles, cars, motorcycles, buses and trucks in a road image.**

![PyTorch](https://img.shields.io/badge/PyTorch-334155) ![RF-DETR Medium](https://img.shields.io/badge/RF--DETR%20Medium-2563eb) ![Object detection](https://img.shields.io/badge/Object%20detection-0f766e) ![960 px · 5 classes](https://img.shields.io/badge/960%20px%20%C2%B7%205%20classes-6554b6) [![CC BY · contributions](https://img.shields.io/badge/CC%20BY%20%C2%B7%20contributions-23733c)](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium/blob/main/LICENSE.md)

[Files and versions](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium/tree/main) · [Inference](#usage) · [Results](#results) · [License](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium/blob/main/LICENSE.md)



</div>

## Architecture

![RF-DETR Medium · Vehicle detection inference stages](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium/resolve/main/assets/architecture.svg)

The [RF-DETR](https://github.com/roboflow/rf-detr) encoder extracts visual features. The decoder refines object queries, then predicts class scores and bounding boxes. IDs 0–4 map to bicycle, car, motorcycle, bus and truck.

| | |
|---|---|
| Base model | RF-DETR Medium (COCO-pretrained, Apache-2.0 code) |
| Input size | 960 px (trained and evaluated at 960) |
| Parameters | 34.27 M |
| Classes | 5 (ids 0 to 4 in the order above) |
| File | `best_vehicle_rfdetr_medium.pth`, 137,399,259 bytes |
| SHA-256 | `432807dbb09ee2f161017fec56e7b67f00079b9b81125c71418e3ec334645df7` |

### Training

- Data: a class-balanced combination of BDD100K, COCO, MIO-TCD, nuImages, Objects365 and Open Images (74,480 training images per epoch, 3,876 validation and 7,114 test images).
- Whole training set, 4 epochs, two Tesla T4 GPUs, 8 h 29 min. The saved checkpoint is the best epoch by validation score (EMA weights).


## Results

![7,114 test images · scores in percent · vehicle recall at confidence 0.25 and IoU 0.50](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium/resolve/main/assets/results.svg)

**Five-class mAP improved by 7.4 percentage points.** The same scorer merged cars, buses and trucks for the vehicle metrics. At 0.25 confidence, vehicle recall gained 13 points and false alarms increased from 15,552 to 18,197. T4 batch-one latency rose from 52.7 to 118.4 ms in these runs.

| RF-DETR Medium | Five-class mAP50–95 | Car AP | Bus AP | Truck AP |
| --- | ---: | ---: | ---: | ---: |
| COCO pretrained | 55.3% | 43.9% | 67.0% | 53.9% |
| Fine-tuned | 62.7% | 53.6% | 74.9% | 60.2% |

### Choosing an operating point

On a separate 2,000-image BDD100K evaluation, recall rose from 73.0% to 81.9% at 0.25. Raising the cutoff reduces both false alarms and recall. Start at 0.60 for conservative detections and validate on your own images.

| Confidence | Recall | False alarms |
|---|---|---|
| 0.25 | 81.9% | 10,909 |
| 0.4 | 72.0% | 2,921 |
| 0.5 | 64.5% | 1,295 |
| **0.6 (example)** | 56.4% | 533 |

## Download

The following command downloads the [files for this example](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium/tree/18776c6a2a73db4404f4c4efb70bb1169bdf1d35) into the current directory using a pinned revision.

```bash
python -m pip install -U huggingface_hub
hf download bola23/trafficvision-vehicle-rfdetr-medium \
  best_vehicle_rfdetr_medium.pth \
  --revision 18776c6a2a73db4404f4c4efb70bb1169bdf1d35 --local-dir .
```

## Usage

Place a traffic frame named `frame.jpg` in the working directory. The example prints the class, confidence and bounding box for each detection.

```python
from PIL import Image
from rfdetr import RFDETR   # pip install "rfdetr==1.13.0"

model = RFDETR.from_checkpoint("best_vehicle_rfdetr_medium.pth")
det = model.predict(Image.open("frame.jpg").convert("RGB"), threshold=0.6)
for box, cls, score in zip(det.xyxy, det.class_id, det.confidence):
    print(["bicycle", "car", "motorcycle", "bus", "truck"][int(cls)], float(score), box)
```

## License and attribution

Bola Maged licenses the original fine-tuning contributions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing, credit the author, link this card and the license, and describe changes.

Training used sources with non-commercial terms, including [nuImages](https://www.nuscenes.org/nuimages) and MIO-TCD. Verify permissions before commercial use. These grants cover only rights held by the author. Training images and third-party components retain their own terms.

Suggested credit: **Bola Maged**, [RF-DETR Medium · Vehicle detection](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium).
