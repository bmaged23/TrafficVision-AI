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

[![bola23/trafficvision-plate-v5](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--plate--v5-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-v5)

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
