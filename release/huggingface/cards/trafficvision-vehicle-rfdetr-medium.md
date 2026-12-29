---
license: other
license_name: non-commercial-research-only
license_link: https://github.com/bmaged23/TrafficVision-AI
pipeline_tag: object-detection
tags:
  - object-detection
  - rf-detr
  - vehicle-detection
  - traffic
  - beta
base_model: roboflow/rf-detr
---

# RF-DETR-M — Vehicle Detection

**Vehicle detection** → [Plate detection](https://huggingface.co/bola23/yolo26n-plate-detection) → [Plate verification](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) → [Plate OCR](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s)

> **Public beta.** Numbers come from a development evaluation and are not a confirmatory benchmark. The licence is under review. Use for non-commercial research only.

Detects five road-user classes in traffic video and photos: `bicycle`, `car`, `motorcycle`, `bus`, `truck`.
It is the vehicle detector of [TrafficVision AI](https://github.com/bmaged23/TrafficVision-AI), where it feeds a licence-plate reading pipeline.

| | |
|---|---|
| Base model | RF-DETR Medium (COCO-pretrained, Apache-2.0 code) |
| Input size | 960 px (trained and evaluated at 960) |
| Parameters | 34.27 M |
| Classes | 5 (ids 0 to 4 in the order above) |
| File | `best_vehicle_rfdetr_medium.pth`, 137,399,259 bytes |
| SHA-256 | `432807dbb09ee2f161017fec56e7b67f00079b9b81125c71418e3ec334645df7` |

## Training

- Data: a class-balanced combination of BDD100K, COCO, MIO-TCD, nuImages, Objects365 and Open Images (74,480 training images per epoch, 3,876 validation and 7,114 test images).
- Whole training set, 4 epochs, two Tesla T4 GPUs, 8 h 29 min. The saved checkpoint is the best epoch by validation score (EMA weights).
- Several sources carry non-commercial terms (for example MIO-TCD and nuImages), so the model is for non-commercial research use with attribution. Per-source licences have not been fully audited.

## Results

Test split, 7,114 images, one scorer for every model (pycocotools; recall and false alarms at confidence 0.25 and IoU 0.5):

| Model | 5-class mAP50-95 | Any-vehicle mAP50-95 | Any-vehicle recall | T4 latency, batch 1 |
|---|---|---|---|---|
| YOLO26m, COCO-pretrained | 0.360 | 0.431 | 61.6% | 19.6 ms |
| **This model** | **0.627** | **0.562** | **85.0%** | 118.4 ms |

Per class AP50-95: car 0.536, bus 0.749, truck 0.602. Any-vehicle merges car, bus and truck.

BDD100K-only check (2,000 images, laptop GTX 1660 Ti, 960 px, same scorer):

| Model | 5-class mAP50-95 | Any-vehicle recall at 0.25 | Latency |
|---|---|---|---|
| YOLO26n pretrained | 21.0% | 45.9% | 18.4 ms |
| YOLO26x pretrained | 34.5% | 61.8% | 86.3 ms |
| YOLO26n fine-tuned (earlier pilot) | 25.0% | 70.2% | 18.3 ms |
| RF-DETR Medium pretrained (960 px) | 37.7% | 73.0% | 130.3 ms |
| **This model** | **38.3%** | **81.9%** | 132.9 ms |

### Choosing a confidence threshold

The model gives many low-confidence boxes, so 0.25 produces many false alarms. Any-vehicle recall and false alarms on the 2,000 BDD images:

| Confidence | Recall | False alarms |
|---|---|---|
| 0.25 | 81.9% | 10,909 |
| 0.4 | 72.0% | 2,921 |
| 0.5 | 64.5% | 1,295 |
| **0.6 (project default)** | 56.4% | 533 |

At every matched false-alarm level it finds more vehicles than the YOLO26 models tested, by 3 to 6 points. Some "false alarms" are real vehicles that BDD never labelled.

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

## Limitations

- About 6 times slower than YOLO26m (about 130 ms per image on a GTX 1660 Ti); not real-time on small GPUs.
- Weakest on bicycles and motorcycles (BDD: recall 48% and 54% at 0.25) and on very small, distant vehicles.
- Labels in the training and test sources are incomplete, so measured precision is pessimistic.
- Beta: not evaluated on independent scenes, other countries or night footage beyond what the sources contain.
