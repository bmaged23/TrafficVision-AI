<div align="center">

# TrafficVision AI

**Track vehicles through traffic, find their plates and combine readings across frames.**

[![CI](https://github.com/bmaged23/TrafficVision-AI/actions/workflows/trafficvision.yml/badge.svg)](https://github.com/bmaged23/TrafficVision-AI/actions/workflows/trafficvision.yml) [![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI#api) [![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![CUDA](https://img.shields.io/badge/CUDA-GPU-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone) [![Docker%20Hub](https://img.shields.io/badge/Docker%20Hub-bmaged23%2Ftrafficvision-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/bmaged23/trafficvision) [![License](https://img.shields.io/badge/License-AGPL--3.0-238636?logo=gnu&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI/blob/master/LICENSE)

[![bola23/trafficvision-vehicle-rfdetr-medium](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--vehicle--rfdetr--medium-FFD21E)](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) [![bola23/yolo26n-plate-detection](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Fyolo26n--plate--detection-FFD21E)](https://huggingface.co/bola23/yolo26n-plate-detection)

[![bola23/mobilenetv3-small-plate-verification](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Fmobilenetv3--small--plate--verification-FFD21E)](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) [![bola23/trafficvision-plate-ocr-cct-s](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--plate--ocr--cct--s-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s)

[![bola23/trafficvision-plate-v5](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Ftrafficvision--plate--v5-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-v5)

<p align="center">
  <a href="https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/media/trafficvision-v1.avif"><img src="docs/media/trafficvision-v1.avif" width="800" alt="Three-minute Full HD loop of vehicle IDs, detected plates and OCR readings across nine traffic scenes"></a>
  <br><sub><b>Three minutes of V5 in traffic · 1080p · 30 fps · looping</b><br>
  Follow a vehicle ID from its box to the plate reading in the right-hand panel.
  Nine 20-second scenes come from the same ten-minute 4K run.
  <a href="docs/demo/README.md">Scene timestamps</a> · <a href="https://www.kaggle.com/code/bolamaged/trafficvision-v5-three-minute-highlights/output?scriptVersionId=389968891">Original 1080p60 video (Kaggle project access)</a></sub>
</p>

</div>

A grille can look like a plate in a single frame. TrafficVision checks each proposal inside a tracked vehicle, uses nearby frames to recover brief misses and combines OCR readings into one vote per track. It writes an annotated MP4 and, optionally, a CSV of observations.

<p align="center"><img src="docs/assets/at_a_glance.svg" width="100%" alt="V5 retained 142 of 152 positive crops. Two T4s processed 35,964 frames at 5.7 fps."></p>

## Highlights

- **Small plates.** The plate detector searches full-resolution vehicle crops so distant vehicles keep more detail.
- **Hard negatives.** The verifier learned from grilles, empty mounts and other plate-like regions. Its calibrated cutoff kept 17 more known plates on the crop test.
- **Stable readings.** The overlay waits for three nonempty reads before showing a vote. On the highway replay, recovery reduced decision changes from 48 to 36.
- **Offline inference.** The Docker image includes seven model and configuration files. After pulling it, process local video with networking disabled.

## Contents

[Architecture](#architecture) · [Evaluation](#evaluation) · [Design decisions](#design-decisions) · [Models](#frozen-models) · [Docker](#docker) · [API](#api) · [Performance](#performance) · [CI/CD](#cicd) · [Reproduce](#develop-and-reproduce) · [Repository](#repository-structure) · [License](#license-and-attribution)

## Architecture

<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="RF-DETR and ByteTrack locate vehicles. YOLO26n, MobileNetV3 and temporal checks select plates. CCT-S reads and votes."></p>

**Detection and tracking.** RF-DETR Medium finds vehicles. ByteTrack gives each one a local ID. YOLO26n searches each vehicle crop, and MobileNetV3-Small scores the proposed plate regions.

**Verification and recognition.** V5 compares proposals on the same track and can look ahead eight frames. CCT-S reads eligible crops at least 25 pixels wide. A box can appear before its text. [Pipeline details](docs/pipeline/README.md)

## Evaluation

<p align="center"><img src="docs/assets/protocol.svg" width="100%" alt="Separate protocols for grouped plate crops, fixed proposal replays and visual inspection."></p>

### Verifier selection

<p align="center"><img src="docs/assets/model_comparison.svg" width="100%" alt="Positive crops kept before and after calibration. Pilot 96 to 147, expanded 128 to 126, scale 125 to 142."></p>

At its calibrated cutoff the pilot retained five more positive crops than V5. It also accepted 5,151 observations on the replay, compared with 3,310 for V5. The two measurements answer different questions.

<p align="center"><img src="docs/assets/threshold_tradeoff.svg" width="100%" alt="Replay observations accepted before and after calibration for the pilot, expanded and scale verifiers."></p>

**What 93.4% means.** The frozen verifier kept 142 of 152 known plate crops at a cutoff of 0.1380. The test contains only positives. It cannot establish false-positive rate, full-pipeline recall or OCR accuracy. Replay counts include repeated observations of the same vehicle.

### Temporal recovery

<p align="center"><img src="docs/assets/recovery.svg" width="100%" alt="Decision flips fell from 54 to 44 on the development clip and from 48 to 36 on the highway. Street stayed at zero."></p>

A decision flip occurs when the same track changes between keep and reject in adjacent frames with proposals. Fewer flips can make the overlay steadier. A persistent incorrect prediction can also be steady. [Full evaluation tables and definitions](docs/evaluation/README.md)

## Design decisions

| Decision | Benefit | Cost |
| --- | --- | --- |
| Detect plates inside vehicle crops | Preserves small details and links boxes to IDs | A missed vehicle can hide its plate |
| Verify proposals before OCR | Filters distracting vehicle features | The verifier can reject real plates |
| Recover short gaps from nearby frames | Reduces flicker | Requires buffering and adds delay |
| Vote within each track | Reduces isolated OCR mistakes | Repeated errors can dominate the vote |

## Frozen models

| Stage | Source | Status |
| --- | --- | --- |
| Vehicle detection | [RF-DETR-M](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) | Public checkpoint matches the frozen SHA-256 |
| Plate proposals | [YOLO26n](https://huggingface.co/bola23/yolo26n-plate-detection) | Public export matches all 708 frozen tensors. Its file hash differs because training metadata was removed. |
| Plate verification | [MobileNetV3-Small](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) | Public checkpoint matches the frozen file. Cutoff 0.13802316784858704 |
| Recognition | [CCT-S](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s) | Public model.keras matches the frozen blend |

The public image includes seven inference assets. The V4 detector uses the metadata-stripped export with the same 708 tensors as the frozen detector. The original research checkpoint has a different file hash.

## Docker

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

The output MP4 preserves the source frame rate and contains no audio. The CSV records plate boxes, scores, text and the current vote for each accepted observation. See the [Docker guide](docs/docker/README.md) for the model paths and build instructions.

## API

In the inference environment, run from the project root.

```python
from trafficvision.api import annotate_video

video = annotate_video("traffic.mp4", "out/demo.mp4", device="cuda:0",
                       log_csv="out/plates.csv")
```

[API reference](docs/api/README.md) covers inputs, errors, CSV fields and the command-line equivalent.

## Performance

<p align="center"><img src="docs/assets/performance.svg" width="100%" alt="35,964 frames in 1 hour 45 minutes 16 seconds with two Tesla T4 workers, including rendering."></p>

The 4K benchmark processed ten one-minute segments in parallel across two T4s. The video plays at normal speed, while processing ran at about 5.7 fps combined. The Kaggle renderer used NVENC. The packaged CLI processes one input per invocation with libx264. Its timing and overlays can differ.

## CI/CD

<p align="center"><img src="docs/assets/cicd.svg" width="100%" alt="GitHub Actions verifies the image, tests and CLI. Version tags publish a versioned Docker image."></p>

The [workflow](.github/workflows/trafficvision.yml) verifies model hashes, runs the test suite and documentation checks offline, then exercises the packaged command. A successful version tag such as `v5.0.2` publishes that specific tag. A branch push leaves Docker tags unchanged.

## Develop and reproduce

1. Start with the [Docker runtime](docs/docker/README.md) for inference or prepare the Python environment described there.
2. Run `python -m unittest discover -s tests` and `python scripts/release/check_docs.py` from the repository root.
3. Follow the [fine-tuning guide](docs/fine-tuning/README.md) to prepare crops, train a verifier and calibrate on development identities.
4. Compare candidates on fixed proposals and labeled vehicles. Regenerate the charts with `python scripts/release/figures.py`.

## Repository structure

| Path | Purpose |
| --- | --- |
| [trafficvision/](trafficvision/) | Python API, plate selection, temporal recovery, OCR and overlays |
| [scripts/](scripts/README.md) | Video commands, data preparation, training and evaluation |
| [configs/](configs/) · [data/manifests/](data/manifests/) | Video settings and validation lists |
| [docker/](docker/README.md) · [release/](release/README.md) | Image build, model cards and checksums |
| [tests/](tests/) · [docs/](docs/README.md) | Regression tests and engineering guides |

## Engineering

The [public manifest](release/v5-public.json) records the packaged checkpoints. The [research manifest](release/v5-manifest.json) preserves the original detector hash for reproducibility. Use the manifest that corresponds to your artifacts.

## License and attribution

Software by [Bola Maged](https://github.com/bmaged23) · [GNU AGPL-3.0](LICENSE) · [Model licenses and attribution](NOTICE.md)

Credit Bola Maged when sharing this work and retain the applicable notices. The detector and verifier have separate licenses. Footage and training data retain their own terms. See the [evaluation guide](docs/evaluation/README.md#field-observations) for observed failure cases and guidance on handling plate data.
