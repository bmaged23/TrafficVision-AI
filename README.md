<div align="center">

# TrafficVision AI

**Track vehicles through traffic, find their plates and combine readings across frames.**

[![CI](https://github.com/bmaged23/TrafficVision-AI/actions/workflows/trafficvision.yml/badge.svg)](https://github.com/bmaged23/TrafficVision-AI/actions/workflows/trafficvision.yml) [![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI#api) [![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![CUDA](https://img.shields.io/badge/CUDA-GPU-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone) [![Docker%20Hub](https://img.shields.io/badge/Docker%20Hub-bmaged23%2Ftrafficvision-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/bmaged23/trafficvision) [![License](https://img.shields.io/badge/License-AGPL--3.0-238636?logo=gnu&logoColor=white)](https://github.com/bmaged23/TrafficVision-AI/blob/master/LICENSE)

[![Vehicles · RF-DETR-M](https://img.shields.io/badge/%F0%9F%A4%97%20Vehicles-RF--DETR--M-FFD21E)](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) [![Plates · YOLO26n](https://img.shields.io/badge/%F0%9F%A4%97%20Plates-YOLO26n-FFD21E)](https://huggingface.co/bola23/yolo26n-plate-detection) [![Verify · MobileNetV3](https://img.shields.io/badge/%F0%9F%A4%97%20Verify-MobileNetV3-FFD21E)](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) [![OCR · CCT-S](https://img.shields.io/badge/%F0%9F%A4%97%20OCR-CCT--S-FFD21E)](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s)

<p align="center">
  <a href="https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/media/trafficvision-v1.avif"><img src="docs/media/trafficvision-v1.avif" width="800" alt="Three-minute Full HD loop of vehicle IDs, detected plates and OCR readings across nine traffic scenes"></a>
  <br><sub><b>Three minutes of V5 in traffic · 1080p · 30 fps · looping</b><br>
  Follow a vehicle ID from its box to the plate reading in the right-hand panel.
  Nine 20-second scenes come from the same ten-minute 4K run.
  <a href="docs/demo/README.md">Scene timestamps</a> · <a href="https://www.kaggle.com/code/bolamaged/trafficvision-v5-three-minute-highlights/output?scriptVersionId=389968891">Original 1080p60 video (Kaggle project access)</a></sub>
</p>

</div>

**[Training](training/README.md)** · [Training history](training/README.md#training-history) · [Datasets](training/README.md#dataset-sources)

**[Evaluation](evaluation/README.md)** · [Fine-tuned model comparisons](evaluation/README.md#vehicle-detection) · [Final benchmarks](docs/evaluation/README.md)

[GitHub releases](https://github.com/bmaged23/TrafficVision-AI/releases) · [GitHub Packages](https://github.com/bmaged23/TrafficVision-AI/pkgs/container/trafficvision-ai) · [Docker Hub](https://hub.docker.com/r/bmaged23/trafficvision)

## Project overview

TrafficVision AI turns recorded road footage into an annotated video and an optional CSV of plate observations. You can follow each vehicle through a scene, see which plate belongs to its track and inspect the readings behind the displayed text. Tracking IDs are local to the clip.

A single frame can be misleading. A grille can resemble a plate, and glare can hide a character a moment later. V5 searches for plates inside each vehicle at the source resolution, checks likely matches against plate lookalikes and uses nearby frames to recover brief gaps. Once a track has three nonempty OCR readings, the overlay shows its leading vote. The vote can change as clearer views arrive.

In the demo, match the ID above a vehicle to the same ID in the right-hand panel. The CSV lets you review the individual observations and see when the vote changed.

**[Run V5 on your own video →](#quick-start)** · [Explore the pipeline](#architecture) · [See evaluation results](#evaluation)

<p align="center"><img src="docs/assets/at_a_glance.svg" width="100%" alt="V5 retained 142 of 152 positive crops. Two T4s processed 35,964 frames at 5.7 fps."></p>

## Highlights

- **Small plates.** The plate detector searches full-resolution vehicle crops so distant vehicles keep more detail.
- **Hard negatives.** The verifier learned from grilles, empty mounts and other plate-like regions. Its calibrated cutoff kept 17 more known plates on the crop test.
- **Stable readings.** The overlay waits for three nonempty reads before showing a vote. On the highway replay, recovery reduced decision changes from 48 to 36.
- **Offline inference.** The Docker image includes seven model and configuration files. After pulling it, process local video with networking disabled.

## Contents

| Goal | Sections |
| --- | --- |
| Understand the pipeline | [Architecture](#architecture) · [Models](#frozen-models) · [Configuration and inference thresholds](#configuration) · [Design decisions](#design-decisions) |
| Review the evidence | [Training](#training) · [Evaluation](#evaluation) · [Performance](#performance) |
| Process a video | [Quick start](#quick-start) · [Docker](#docker) · [Python API](#api) · [Troubleshooting](#troubleshooting) |
| Work with the source | [Repository structure](#repository-structure) · [Develop and reproduce](#develop-and-reproduce) · [CI/CD](#cicd) · [License](#license-and-attribution) |

## Architecture

<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="RF-DETR and ByteTrack locate vehicles. YOLO26n, MobileNetV3 and temporal checks select plates. CCT-S reads and votes."></p>

**Detection and tracking.** RF-DETR Medium finds vehicles. ByteTrack gives each one a local ID. YOLO26n searches each vehicle crop, and MobileNetV3-Small scores the proposed plate regions.

**Verification and recognition.** V5 compares proposals on the same track and can look ahead eight frames. CCT-S reads eligible crops at least 25 pixels wide. A box can appear before its text. [Pipeline details](docs/pipeline/README.md)

## Frozen models

V5 uses **one plate detector**. YOLO26n V4 proposes boxes, MobileNetV3-Small verifies each selected crop and CCT-S reads the text. The [V5 plate bundle](https://huggingface.co/bola23/trafficvision-plate-v5) contains the same detector and verifier listed below.

| Stage | Source | Status |
| --- | --- | --- |
| Vehicle detection | [RF-DETR-M](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) | Public checkpoint matches the frozen SHA-256 |
| Plate proposals | [YOLO26n](https://huggingface.co/bola23/yolo26n-plate-detection) | Public export matches all 708 frozen tensors. Its file hash differs because training metadata was removed. |
| Plate verification | [MobileNetV3-Small](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) | Public checkpoint matches the frozen file. Cutoff 0.13802316784858704 |
| Recognition | [CCT-S](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s) | Public model.keras matches the frozen blend |

The public image includes seven inference assets. The V4 detector uses the metadata-stripped export with the same 708 tensors as the frozen detector. The original research checkpoint has a different file hash.

## Configuration

These defaults apply to the shipped V5 command. Each confidence score belongs to a different stage.

| Stage | Default | What it controls |
| --- | --- | --- |
| Video | Every frame, source dimensions and FPS | No frame skipping. The output is silent H.264. |
| RF-DETR + ByteTrack | 0.60 new track, 0.30 association floor | Existing IDs can survive a weaker detection. |
| YOLO26n V4 | 640 px, confidence 0.20 | Propose plates inside each vehicle crop. |
| Geometry | At least 8 px wide, aspect ratio 1–6 | Keep at most one valid candidate per vehicle. |
| MobileNetV3-Small | 96 × 160 RGB, threshold ≈ 0.1380 | Filter plate lookalikes before OCR. |
| Temporal recovery | 55% history weight, 8-frame lookahead | Recover short gaps from consistent neighbors. |
| CCT-S and voting | 25 px minimum width, 16-frame batches, 3 reads | Weight character votes by plate width. |

**Which file controls inference?** V5 reads geometry and detection thresholds from [video-demo.json](configs/inference/video-demo.json), its verifier cutoff from [v5-baseline.json](docs/v5-baseline.json) and model paths from the [V5 command](src/trafficvision/cli/annotate.py). The shared JSON lists an earlier detector. V5 loads the V4 weights unless you pass `--plate-model`.

[Configuration guide · every CLI override and a worked example changing the OCR gate →](docs/configuration/README.md)

## Design decisions

| Decision | Benefit | Cost |
| --- | --- | --- |
| Detect plates inside vehicle crops | Preserves small details and links boxes to IDs | A missed vehicle can hide its plate |
| Verify proposals before OCR | Filters distracting vehicle features | The verifier can reject real plates |
| Recover short gaps from nearby frames | Reduces flicker | Requires buffering and adds delay |
| Vote within each track | Reduces isolated OCR mistakes | Repeated errors can dominate the vote |

## Training

[All training runs](training/README.md#training-history) · [Dataset sources](training/README.md#dataset-sources) · [Recipes and settings](docs/fine-tuning/README.md)

The four components were trained separately. The plate detector learns **where** to look. The verifier learns **which crops** resemble a real plate, including difficult negatives such as empty mounts and vertical grilles.

| Component | Training input | Key settings |
| --- | --- | --- |
| RF-DETR Medium | Five road-user classes, 74,480 training images per epoch | 960 px, 4 epochs, two T4s, best validation EMA checkpoint |
| YOLO26n V4 | 32,070 training images, 3,338 validation images | 640 px, AdamW, initial LR 0.0003, batch 32, up to 12 epochs |
| MobileNetV3-Small | Reviewed plate and nonplate crops plus weighted auxiliary examples | Frozen ImageNet features, binary head, AdamW, LR 0.01, 50 updates |
| CCT-S | Real and synthetic plate crops | 3 epochs, LR 0.0001, 70% adapted weights blended with 30% original |

Keep related images and plate identities in the same split. Select settings on development data and reserve independent labels for final comparisons. The repository includes training tools and model cards. The original private datasets are separate.

[Training guide · data layout, crop generation, training commands and calibration →](docs/fine-tuning/README.md)

## Evaluation

[All model comparisons](evaluation/README.md) · [Test protocols](docs/evaluation/README.md) · [Run the scorers](evaluation/README.md#run-the-scorers)

### How we selected the models

| Decision | Matched evidence | Why it mattered |
| --- | --- | --- |
| [RF-DETR Medium over YOLO26m](evaluation/README.md#vehicle-detection) | **59.0% vs 47.8%** merged vehicle validation mAP50–95 after fine-tuning both | Better coverage before the plate search |
| [YOLO26n over YOLO26s for further training](evaluation/README.md#plate-detection) | **73% vs 70%** tiny-plate recall and **12.6 vs 14.9 ms** per image | The nano model gave up 0.1 point of overall AP for better tiny-plate recall and lower latency |
| [Vertical over hard-negative verifier](evaluation/README.md#plate-verification) | **2 vs 15** false accepts on 25 grille crops | Retained 142 vs 141 of 152 positive crops |
| [Blended CCT-S over original CCT-S](evaluation/README.md#ocr) | **80.1% vs 76.1%** local exact match | Better local reading accuracy, with regressions on three external sets |

The selection runs and the final evaluation below use different checkpoints or splits. In particular, both vehicle candidates above were fine-tuned. The following table compares the full RF-DETR run with its original COCO weights.

### Baseline and adapted models

| Model and metric | Baseline | Adapted | Change | Test set |
| --- | --- | ---: | ---: | --- |
| RF-DETR Medium · five-class mAP50–95 | COCO pretrained 55.3% | **62.7%** | +7.4 pp | 7,114 images |
| YOLO26n · plate mAP50–95 | Round 1 crop detector 74.26% | **76.81%** V4 | +2.55 pp | 3,573 images |
| MobileNetV3-Small · positives kept at 0.50 | Pilot head 96/152 | **125/152** V5 | +29 crops | 152 positive crops |
| CCT-S · exact match | Original v2 76.1% | **80.1%** blended | +4.0 pp | 841 crops from 270 plates |

**How to read the table.** Changes in percentage points (pp) compare scores within a row. RF-DETR and CCT-S have direct pretrained baselines. Stock COCO YOLO has no plate class, and ImageNet MobileNet has no binary plate head. Their baselines are earlier task-specific checkpoints. CCT-S uses a blend of 70% fine-tuned and 30% original weights.

**Calibration is a separate comparison.** Lowering the same V5 verifier’s cutoff from 0.50 to 0.1380 kept 142 instead of 125 positives. These counts do not measure false positives or end-to-end accuracy.

[Evaluation guide · test protocols, calibration tables and a runnable scoring example →](docs/evaluation/README.md)

<p align="center"><img src="docs/assets/protocol.svg" width="100%" alt="Separate protocols for grouped plate crops, fixed proposal replays and visual inspection."></p>

### Verifier selection

<p align="center"><img src="docs/assets/model_comparison.svg" width="100%" alt="Positive crops kept before and after calibration. Pilot 96 to 147, expanded 128 to 126, scale 125 to 142."></p>

At its calibrated cutoff the pilot retained five more positive crops than V5. It also accepted 5,151 observations on the replay, compared with 3,310 for V5. The two measurements answer different questions.

<p align="center"><img src="docs/assets/threshold_tradeoff.svg" width="100%" alt="Replay observations accepted before and after calibration for the pilot, expanded and scale verifiers."></p>

**What 93.4% means.** The frozen verifier kept 142 of 152 known plate crops at a cutoff of 0.1380. The test contains only positives. It cannot establish false-positive rate, full-pipeline recall or OCR accuracy. Replay counts include repeated observations of the same vehicle.

### Temporal recovery

<p align="center"><img src="docs/assets/recovery.svg" width="100%" alt="Decision flips fell from 54 to 44 on the development clip and from 48 to 36 on the highway. Street stayed at zero."></p>

A decision flip occurs when the same track changes between keep and reject in adjacent frames with proposals. Fewer flips can make the overlay steadier. A persistent incorrect prediction can also be steady. [Full evaluation tables and definitions](docs/evaluation/README.md)

## Performance

<p align="center"><img src="docs/assets/performance.svg" width="100%" alt="35,964 frames in 1 hour 45 minutes 16 seconds with two Tesla T4 workers, including rendering."></p>

The 4K benchmark processed ten one-minute segments in parallel across two T4s. The video plays at normal speed, while processing ran at about 5.7 fps combined. The Kaggle renderer used NVENC. The packaged CLI processes one input per invocation with libx264. Its timing and overlays can differ.

## Quick start

**Run a ten-second preview.** The public image includes the models and dependencies. You can run it without cloning the repository or downloading weights separately.

Use Bash on Linux x86-64 or WSL 2 with Docker and an NVIDIA GPU accessible to containers. Open a fresh directory, place an even-sized, constant-frame-rate video there as `clip.mp4` and run the following commands. Use a fresh output directory for each run because the CLI can overwrite files.

```bash
docker pull bmaged23/trafficvision:v5
mkdir -p input output
cp ./clip.mp4 input/clip.mp4
docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  bmaged23/trafficvision:v5 /input/clip.mp4 /output/annotated.mp4 --seconds 10 --log-csv /output/plates.csv
```

The output MP4 preserves the source frame rate and contains no audio. The CSV records plate boxes, scores, text and the current vote for each accepted observation.

Open `output/annotated.mp4` and inspect `output/plates.csv` after the ten-second preview. Remove `--seconds 10` for a full run. Use new paths for the second run.

## Docker

**[Open the public Docker image](https://hub.docker.com/r/bmaged23/trafficvision)** · [View tags](https://hub.docker.com/r/bmaged23/trafficvision/tags) · [Build guide](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/docker/README.md)

The `v5` tag selects the packaged release. After the pull, inference runs offline with `--network none`. The input directory is mounted read-only and the output files belong to your current user. For repeatable deployments, record the image digest and check GPU access before processing a long video.

```bash
docker image inspect bmaged23/trafficvision:v5 --format '{{index .RepoDigests 0}}'
docker run --rm --gpus all --network none --entrypoint python \
  bmaged23/trafficvision:v5 -c 'import torch; print(torch.cuda.get_device_name(0))'
```

[Docker guide · GPU checks, mounts, image builds and troubleshooting →](docs/docker/README.md)

## API

Run from a checkout with the dependencies and seven assets installed, or [use Python inside the image](docs/api/README.md#run-python-inside-the-image). Each call starts a separate worker.

```python
from trafficvision.api import annotate_video

video = annotate_video(
    "traffic.mp4", "out/demo.mp4", device="cuda:0", log_csv="out/plates.csv"
)
```

The call returns the absolute output path and refuses to overwrite an existing destination. Omit `log_csv` to produce video only.

[API guide · parameters, CSV schema, errors and batch jobs →](docs/api/README.md)

## Troubleshooting

| Symptom | First check |
| --- | --- |
| No GPU visible | Run the [GPU diagnostic](docs/docker/README.md#gpu-and-output-checks). |
| Plate box with no text | Check width, nonempty reads and the [vote rules](docs/configuration/README.md#frame-and-crop-decisions). |
| Missing model file | Use the public image or stage all seven [required files](docs/docker/README.md#build). |
| Python refuses an output | Supply fresh paths for both the video and CSV. |

[Browse all documentation →](docs/README.md)

## Repository structure

| Path | Purpose |
| --- | --- |
| [src/trafficvision/](src/trafficvision/) | Runtime package, CLI, Python API and video pipeline |
| [datasets/](datasets/README.md) | Split manifests, crop preparation and hard-negative mining |
| [training/](training/README.md) | Training history, datasets, settings and reproduction commands |
| [evaluation/](evaluation/README.md) | Metrics, benchmarks, comparisons and review reports |
| [configs/](configs/) | Inference defaults and evaluation protocols |
| [tests/](tests/) | Unit, integration and V5 regression checks |
| [tools/](tools/README.md) | Documentation, asset verification and release tooling |
| [docker/](docker/README.md) · [release/](release/README.md) | Container builds, model cards and checksums |
| [experiments/](experiments/README.md) | Archived alternatives excluded from inference |

## Develop and reproduce

For a source checkout, use Python 3.13 and FFmpeg. The [Docker quick start](#quick-start) is the shortest path to inference with weights included. To work on the code, create a virtual environment and run the following from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference,development]'
trafficvision --help
python -m unittest discover -s tests
python tools/documentation/check_docs.py
```

Install `.[inference,training]` in editable mode for the [training recipes](training/README.md). For matching CUDA builds use the [pinned runtime](docker/requirements-v5.txt). The CLI requires [verified assets](release/README.md) for video processing. Set `TRAFFICVISION_ASSETS` to a directory containing the seven files in the manifest layout. For a non-editable install, set `TRAFFICVISION_ROOT` to the checkout containing the inference config and baseline.

<a id="engineering"></a>

### Checkpoint manifests

The [public manifest](release/v5-public.json) records the packaged checkpoints. The [research manifest](release/v5-manifest.json) preserves the original detector hash for reproducibility. Use the manifest that corresponds to your artifacts.

## CI/CD

<p align="center"><img src="docs/assets/cicd.svg" width="100%" alt="GitHub Actions verifies the image, tests and CLI. Version tags publish a versioned Docker image."></p>

The [workflow](.github/workflows/trafficvision.yml) verifies model hashes, runs the test suite and documentation checks offline, then exercises the packaged command. A successful version tag such as `v5.0.2` publishes that specific tag to GitHub Container Registry and Docker Hub. A branch push leaves Docker tags unchanged.

## License and attribution

Software by [Bola Maged](https://github.com/bmaged23) · [GNU AGPL-3.0](LICENSE) · [Model licenses and attribution](NOTICE.md)

Credit Bola Maged when sharing this work and retain the applicable notices. The detector and verifier have separate licenses. Footage and training data retain their own terms. See the [evaluation guide](docs/evaluation/README.md#field-observations) for observed failure cases and guidance on handling plate data.
