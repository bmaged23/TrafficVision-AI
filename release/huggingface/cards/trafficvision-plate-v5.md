---
license: other
license_name: mixed-model-licenses
license_link: LICENSE.md
pipeline_tag: object-detection
tags:
- computer-vision
- license-plate-detection
- two-stage
---

<div align="center">

# TrafficVision V5 · Plate detection and verification

**Find plate candidates with YOLO26n and score each crop with MobileNetV3-Small.**

![PyTorch](https://img.shields.io/badge/PyTorch-334155) ![YOLO26n + MobileNetV3](https://img.shields.io/badge/YOLO26n%20%2B%20MobileNetV3-2563eb) ![Detection + verification](https://img.shields.io/badge/Detection%20%2B%20verification-0f766e) ![2 checkpoints](https://img.shields.io/badge/2%20checkpoints-6554b6) [![Mixed licenses](https://img.shields.io/badge/Mixed%20licenses-23733c)](https://huggingface.co/bola23/trafficvision-plate-v5/blob/main/LICENSE.md)

[Files and versions](https://huggingface.co/bola23/trafficvision-plate-v5/tree/main) · [Inference](#usage) · [Results](#results) · [License](https://huggingface.co/bola23/trafficvision-plate-v5/blob/main/LICENSE.md)

[GitHub](https://github.com/bmaged23/TrafficVision-AI) · [Docker image](https://hub.docker.com/r/bmaged23/trafficvision) · [Evaluation tables](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/evaluation/README.md)

</div>

## Architecture

![TrafficVision V5 · Plate detection and verification inference stages](https://huggingface.co/bola23/trafficvision-plate-v5/resolve/main/assets/architecture.svg)

Two checkpoints are included. The first finds possible plates inside vehicle crops. The second filters visually similar objects before temporal recovery and OCR.

| File | Purpose |
| --- | --- |
| plate-detector-v4.pt | YOLO26n, one plate class, 640-pixel inference, detector floor 0.20 |
| plate-verifier-v5.pt | MobileNetV3 Small, 96 × 160 RGB input, ImageNet normalization, two-class linear head |
| SHA256SUMS | Integrity checks for this distribution |

The detector proposes plate boxes inside tracked vehicles. The verifier scores each crop to filter common lookalikes such as grilles and empty plate mounts. The full V5 pipeline also uses nearby frames to recover uncertain detections. OCR runs separately on accepted crops at least 25 pixels wide.

[Detector weights](https://huggingface.co/bola23/yolo26n-plate-detection) · [Verifier weights](https://huggingface.co/bola23/mobilenetv3-small-plate-verification)

## Results

### Baseline and adapted models

| Model and metric | Baseline | Adapted | Change | Test set |
| --- | --- | ---: | ---: | --- |
| RF-DETR Medium · five-class mAP50–95 | COCO pretrained 55.3% | **62.7%** | +7.4 pp | 7,114 images |
| YOLO26n · plate mAP50–95 | Round 1 crop detector 74.26% | **76.81%** V4 | +2.55 pp | 3,573 images |
| MobileNetV3-Small · positives kept at 0.50 | Pilot head 96/152 | **125/152** V5 | +29 crops | 152 positive crops |
| CCT-S · exact match | Original v2 76.1% | **80.1%** blended | +4.0 pp | 841 crops from 270 plates |

**How to read the table.** Changes in percentage points (pp) compare scores within a row. RF-DETR and CCT-S have direct pretrained baselines. Stock COCO YOLO has no plate class, and ImageNet MobileNet has no binary plate head. Their baselines are earlier task-specific checkpoints. CCT-S uses a blend of 70% fine-tuned and 30% original weights.

**Calibration is a separate comparison.** Lowering the same V5 verifier’s cutoff from 0.50 to 0.1380 kept 142 instead of 125 positives. These counts do not measure false positives or end-to-end accuracy.

The bundle includes YOLO26n and MobileNetV3-Small. The vehicle detector and OCR reader are separate downloads used by the full application.

### Temporal replay

![Adjacent keep / reject changes by track · fewer changes indicate a steadier overlay](https://huggingface.co/bola23/trafficvision-plate-v5/resolve/main/assets/results.svg)

The detector scored 76.81% mAP50–95 on 3,573 crop-test images. Independently, the verifier retained 142 of 152 known plates at 0.1380. The chart measures the effect of the additional temporal recovery code in the linked application. It needs track IDs and adjacent frames.

On a one-minute replay, the temporal filter accepted 3,310 of 5,178 proposals. Recovery raised that count to 3,393 and reduced decision changes from 54 to 44. Repeated observations of one vehicle count separately. The replay has no exhaustive labels for estimating precision.

## Download

The following command downloads the [files for this example](https://huggingface.co/bola23/trafficvision-plate-v5/tree/11deb4f2674c8498cf17eee0cb6d87b3d89b820d) into the current directory using a pinned revision.

```bash
python -m pip install -U huggingface_hub
hf download bola23/trafficvision-plate-v5 \
  plate-detector-v4.pt plate-verifier-v5.pt SHA256SUMS \
  --revision 11deb4f2674c8498cf17eee0cb6d87b3d89b820d --local-dir .
```

## Usage

Run from the [source checkout](https://github.com/bmaged23/TrafficVision-AI). Verify both checkpoints with `sha256sum -c SHA256SUMS` before loading them.

Run from the [TrafficVision project](https://github.com/bmaged23/TrafficVision-AI) with the remaining RF-DETR and OCR assets installed. Check the hashes before loading trusted PyTorch files.

```bash
python scripts/annotate_traffic_v5.py input.mp4 output.mp4 --device cuda:0 \
  --plate-model plate-detector-v4.pt --verifier plate-verifier-v5.pt
```

## License and attribution

The detector uses [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) under [Ultralytics terms](https://www.ultralytics.com/license). The author’s verifier contributions use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Apply each license to its respective file.

Review source-specific permissions before redistribution. The COCO initialization and the training data are separate from this grant. These grants cover only rights held by the author. Training images and third-party components retain their own terms.

Suggested credit: **Bola Maged**, [TrafficVision V5 · Plate detection and verification](https://huggingface.co/bola23/trafficvision-plate-v5).
