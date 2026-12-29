# TrafficVision AI

**Track vehicles through traffic, find their plates and combine readings across frames.**

| [![GitHub](https://img.shields.io/badge/GitHub-bmaged23%2FTrafficVision--AI-24292f?logo=github&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI) [![Docker%20Hub](https://img.shields.io/badge/Docker%20Hub-bmaged23%2Ftrafficvision-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/bmaged23/trafficvision) |
| :---: |
| [![CI](https://github.com/bmaged23/TrafficVision-AI/actions/workflows/trafficvision.yml/badge.svg)](https://github.com/bmaged23/TrafficVision-AI/actions/workflows/trafficvision.yml) [![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI#api) [![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![CUDA](https://img.shields.io/badge/CUDA-GPU-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone) [![License](https://img.shields.io/badge/License-AGPL--3.0-238636?logo=gnu&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI/blob/master/LICENSE) |
| [![bola23/trafficvision-vehicle-rfdetr-medium](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--vehicle--rfdetr--medium-FFD21E)](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) [![bola23/yolo26n-plate-detection](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Fyolo26n--plate--detection-FFD21E)](https://huggingface.co/bola23/yolo26n-plate-detection) |
| [![bola23/mobilenetv3-small-plate-verification](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Fmobilenetv3--small--plate--verification-FFD21E)](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) [![bola23/trafficvision-plate-ocr-cct-s](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--plate--ocr--cct--s-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s) |
| [![bola23/trafficvision-plate-v5](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--plate--v5-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-v5) |
| [GitHub repository](https://github.com/bmaged23/TrafficVision-AI) · [Docker image](https://hub.docker.com/r/bmaged23/trafficvision) · [Version tags](https://hub.docker.com/r/bmaged23/trafficvision/tags) · [API](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/api/README.md) |

[![TrafficVision V5 tracking vehicles and reading plates in Full HD](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/media/trafficvision-v1.avif)](https://github.com/bmaged23/TrafficVision-AI#readme)

**Three minutes at 1080p30.** Follow each vehicle ID from the box to the plate reading in the right-hand panel. [Open the demo on GitHub](https://github.com/bmaged23/TrafficVision-AI#readme) · [Scene timestamps](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/demo/README.md)

A grille can look like a plate in a single frame. TrafficVision checks each proposal inside a tracked vehicle, uses nearby frames to recover brief misses and combines OCR readings into one vote per track. It writes an annotated MP4 and, optionally, a CSV of observations.

![V5 retained 142 of 152 positive crops. Two T4s processed 35,964 frames at 5.7 fps.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/at_a_glance.svg)

## Highlights

- **Small plates.** The plate detector searches full-resolution vehicle crops so distant vehicles keep more detail.
- **Hard negatives.** The verifier learned from grilles, empty mounts and other plate-like regions. Its calibrated cutoff kept 17 more known plates on the crop test.
- **Stable readings.** The overlay waits for three nonempty reads before showing a vote. On the highway replay, recovery reduced decision changes from 48 to 36.
- **Offline inference.** The Docker image includes seven model and configuration files. After pulling it, process local video with networking disabled.

## Run the image

**[Open the public Docker image](https://hub.docker.com/r/bmaged23/trafficvision)** · [View tags](https://hub.docker.com/r/bmaged23/trafficvision/tags) · [Build guide](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/docker/README.md)


Use Docker on Linux x86-64 with an NVIDIA GPU and a compatible driver. The image includes the models and can process video offline after the initial pull.

```bash
docker pull bmaged23/trafficvision:v5
mkdir -p input output
# Place clip.mp4 in input before running.
docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  bmaged23/trafficvision:v5 /input/clip.mp4 /output/annotated.mp4 --log-csv /output/plates.csv
```

The output MP4 preserves the source frame rate and contains no audio. The CSV records plate boxes, scores, text and the current vote for each accepted observation. See the [Docker guide](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/docker/README.md) for the model paths and build instructions.

## Architecture

![RF-DETR and ByteTrack locate vehicles. YOLO26n, MobileNetV3 and temporal checks select plates. CCT-S reads and votes.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/architecture.svg)

**Detection and tracking.** RF-DETR Medium finds vehicles. ByteTrack gives each one a local ID. YOLO26n searches each vehicle crop, and MobileNetV3-Small scores the proposed plate regions.

**Verification and recognition.** V5 compares proposals on the same track and can look ahead eight frames. CCT-S reads eligible crops at least 25 pixels wide. A box can appear before its text. [Pipeline details](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/pipeline/README.md)

## Evaluation

![Separate protocols for grouped plate crops, fixed proposal replays and visual inspection.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/protocol.svg)

### Verifier selection

![Positive crops kept before and after calibration. Pilot 96 to 147, expanded 128 to 126, scale 125 to 142.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/model_comparison.svg)

At its calibrated cutoff the pilot retained five more positive crops than V5. It also accepted 5,151 observations on the replay, compared with 3,310 for V5. The two measurements answer different questions.

![Replay observations accepted before and after calibration for the pilot, expanded and scale verifiers.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/threshold_tradeoff.svg)

**What 93.4% means.** The frozen verifier kept 142 of 152 known plate crops at a cutoff of 0.1380. The test contains only positives. It cannot establish false-positive rate, full-pipeline recall or OCR accuracy. Replay counts include repeated observations of the same vehicle.

### Temporal recovery

![Decision flips fell from 54 to 44 on the development clip and from 48 to 36 on the highway. Street stayed at zero.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/recovery.svg)

A decision flip occurs when the same track changes between keep and reject in adjacent frames with proposals. Fewer flips can make the overlay steadier. A persistent incorrect prediction can also be steady. [Full evaluation tables and definitions](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/evaluation/README.md)

## Frozen models

| Stage | Source | Status |
| --- | --- | --- |
| Vehicle detection | [RF-DETR-M](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) | Public checkpoint matches the frozen SHA-256 |
| Plate proposals | [YOLO26n](https://huggingface.co/bola23/yolo26n-plate-detection) | Public export matches all 708 frozen tensors. Its file hash differs because training metadata was removed. |
| Plate verification | [MobileNetV3-Small](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) | Public checkpoint matches the frozen file. Cutoff 0.13802316784858704 |
| Recognition | [CCT-S](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s) | Public model.keras matches the frozen blend |

The public image includes seven inference assets. The V4 detector uses the metadata-stripped export with the same 708 tensors as the frozen detector. The original research checkpoint has a different file hash.

## Performance

![35,964 frames in 1 hour 45 minutes 16 seconds with two Tesla T4 workers, including rendering.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/performance.svg)

The 4K benchmark processed ten one-minute segments in parallel across two T4s. The video plays at normal speed, while processing ran at about 5.7 fps combined. The dual-worker renderer used NVENC. The packaged CLI processes one input per invocation with libx264. Its timing and overlays can differ.

## CI/CD

![GitHub Actions verifies the image, tests and CLI. Version tags publish a versioned Docker image.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/cicd.svg)

The [workflow](https://github.com/bmaged23/TrafficVision-AI/blob/master/.github/workflows/trafficvision.yml) verifies model hashes, runs the test suite and documentation checks offline, then exercises the packaged command. A successful version tag such as `v5.0.2` publishes that specific tag. A branch push leaves Docker tags unchanged.

## License and attribution

Software by [Bola Maged](https://github.com/bmaged23) · [GNU AGPL-3.0](https://github.com/bmaged23/TrafficVision-AI/blob/master/LICENSE) · [Model licenses and attribution](https://github.com/bmaged23/TrafficVision-AI/blob/master/NOTICE.md)

Credit Bola Maged when sharing this work and retain the applicable notices. The detector and verifier have separate licenses. Footage and training data retain their own terms. See the [evaluation guide](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/evaluation/README.md#field-observations) for observed failure cases and guidance on handling plate data.
