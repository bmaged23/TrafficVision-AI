---
pipeline_tag: object-detection
tags:
- trafficvision
- ultralytics
- mobile-net
- license-plate-detection
---

# TrafficVision AI | License Plate Detection and Verification with YOLO26n V4 and MobileNetV3 V5

[Vehicle detection](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) → **Plate detection and verification** → [Plate recognition](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s)

Two stages from the V5 research pipeline. The first finds possible plates inside vehicle crops. The second filters visually similar objects before temporal recovery and OCR.

| File | Purpose |
| --- | --- |
| plate-detector-v4.pt | YOLO26n, one plate class, 640-pixel inference, detector floor 0.20 |
| plate-verifier-v5.pt | MobileNetV3 Small, 96 × 160 RGB input, ImageNet normalization, two-class linear head |
| SHA256SUMS | Integrity checks for this distribution |

## How the two stages work

The detector proposes plate boxes inside tracked vehicles. The verifier scores each crop to filter common lookalikes such as grilles and empty plate mounts. The full V5 pipeline also uses nearby frames to recover uncertain detections. OCR runs separately on accepted crops at least 25 pixels wide.

## Download

The following command downloads the [files for this example](https://huggingface.co/bola23/trafficvision-plate-v5/tree/11deb4f2674c8498cf17eee0cb6d87b3d89b820d) into the current directory using a pinned revision.

```bash
python -m pip install -U huggingface_hub
hf download bola23/trafficvision-plate-v5 \
  plate-detector-v4.pt plate-verifier-v5.pt SHA256SUMS \
  --revision 11deb4f2674c8498cf17eee0cb6d87b3d89b820d --local-dir .
```

## Usage

Run the download commands from the TrafficVision project root. Verify both checkpoints with `sha256sum -c SHA256SUMS` before loading them.

Run from the [TrafficVision project](https://github.com/bmaged23/TrafficVision-AI) with the remaining RF-DETR and OCR assets installed. Check the hashes before loading trusted PyTorch files.

```bash
python scripts/annotate_traffic_v5.py input.mp4 output.mp4 --device cuda:0 \
  --plate-model plate-detector-v4.pt --verifier plate-verifier-v5.pt
```

The detector was reserialized to omit training history and machine paths. All 708 detector state tensors matched the source after loading with Ultralytics 8.4.231. The verifier is byte-identical to the frozen checkpoint. The detector file hash differs from the internal baseline. Use explicit overrides and keep the original manifest intact.

## Evaluation and limitations

At a threshold of 0.13802316784858704 the verifier kept 142 of 152 positive crops on a plate-identity grouped split. This does not measure false positive rate or end-to-end accuracy. Truck lettering, empty mounts, glare and occlusions can mislead the system. The workflow needs separate models for tracking and OCR. Treat recognized identifiers as sensitive and verify readings manually.

## Distribution review

Research candidate. Review the [Ultralytics terms](https://www.ultralytics.com/license), applicable training-source permissions and pretrained weight notices before redistribution. This card does not grant independent rights to the training data.
