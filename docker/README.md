# TrafficVision AI

**Track vehicles through traffic, find their plates and combine readings across frames.**

| [![GitHub](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docker/badges/github.svg)](https://github.com/bmaged23/TrafficVision-AI) | [![bola23/trafficvision-vehicle-rfdetr-medium](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docker/badges/trafficvision-vehicle-rfdetr-medium.svg)](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) | [![bola23/yolo26n-plate-detection](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docker/badges/yolo26n-plate-detection.svg)](https://huggingface.co/bola23/yolo26n-plate-detection) |
| :---: | :---: | :---: |
| [![Docker Hub](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docker/badges/docker.svg)](https://hub.docker.com/r/bmaged23/trafficvision) | [![bola23/mobilenetv3-small-plate-verification](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docker/badges/mobilenetv3-small-plate-verification.svg)](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) | [![bola23/trafficvision-plate-ocr-cct-s](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docker/badges/trafficvision-plate-ocr-cct-s.svg)](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s) |

[GitHub repository](https://github.com/bmaged23/TrafficVision-AI) · [Docker image](https://hub.docker.com/r/bmaged23/trafficvision) · [Version tags](https://hub.docker.com/r/bmaged23/trafficvision/tags) · [API](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/api/README.md) · [V5 bundle](https://huggingface.co/bola23/trafficvision-plate-v5) · [CI checks](https://github.com/bmaged23/TrafficVision-AI/actions)

[![TrafficVision V5 tracking vehicles and reading plates in Full HD](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/media/trafficvision-v1.avif)](https://github.com/bmaged23/TrafficVision-AI#readme)

**Three minutes at 1080p30.** Follow each vehicle ID from the box to the plate reading in the right-hand panel. [Open the demo on GitHub](https://github.com/bmaged23/TrafficVision-AI#readme) · [Scene timestamps](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/demo/README.md)

## Project overview

TrafficVision AI turns recorded traffic footage into an annotated MP4 and an optional CSV of plate observations. Each vehicle gets a tracking ID for the clip. You can use that ID to follow a vehicle across frames and review the readings behind the plate number shown in the video.

A grille can resemble a plate, and glare can hide a character. V5 searches each vehicle at the original video resolution, checks candidate plates against common lookalikes and uses nearby frames to recover brief gaps. After three nonempty OCR readings, the overlay shows the leading vote for that vehicle. Clearer frames can change the vote.

The Docker image includes all four models and their configuration files. After pulling it, you can process a local video on an NVIDIA GPU with networking disabled. The input footage and results stay on your machine.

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

## Default settings

V5 reads every frame. ByteTrack starts tracks at 0.60, YOLO26n proposes plates at 0.20 and the verifier uses a calibrated cutoff of 0.1380. A box can appear at 8 pixels wide. OCR starts at 25 pixels and the overlay waits for three readings. Use `--seconds 10` for a preview.

[Configuration](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/configuration/README.md) · [Docker setup](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/docker/README.md) · [Python API](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/api/README.md) · [Training](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/fine-tuning/README.md) · [Evaluation](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/evaluation/README.md)

## Architecture

![RF-DETR and ByteTrack locate vehicles. YOLO26n, MobileNetV3 and temporal checks select plates. CCT-S reads and votes.](https://raw.githubusercontent.com/bmaged23/TrafficVision-AI/master/docs/assets/architecture.svg)

**Detection and tracking.** RF-DETR Medium finds vehicles. ByteTrack gives each one a local ID. YOLO26n searches each vehicle crop, and MobileNetV3-Small scores the proposed plate regions.

**Verification and recognition.** V5 compares proposals on the same track and can look ahead eight frames. CCT-S reads eligible crops at least 25 pixels wide. A box can appear before its text. [Pipeline details](https://github.com/bmaged23/TrafficVision-AI/blob/master/docs/pipeline/README.md)

## Evaluation

### Baseline and adapted models

| Model and metric | Baseline | Adapted | Change | Test set |
| --- | --- | ---: | ---: | --- |
| RF-DETR Medium · five-class mAP50–95 | COCO pretrained 55.3% | **62.7%** | +7.4 pp | 7,114 images |
| YOLO26n · plate mAP50–95 | Round 1 crop detector 74.26% | **76.81%** V4 | +2.55 pp | 3,573 images |
| MobileNetV3-Small · positives kept at 0.50 | Pilot head 96/152 | **125/152** V5 | +29 crops | 152 positive crops |
| CCT-S · exact match | Original v2 76.1% | **80.1%** blended | +4.0 pp | 841 crops from 270 plates |

**How to read the table.** Changes in percentage points (pp) compare scores within a row. RF-DETR and CCT-S have direct pretrained baselines. Stock COCO YOLO has no plate class, and ImageNet MobileNet has no binary plate head. Their baselines are earlier task-specific checkpoints. CCT-S uses a blend of 70% fine-tuned and 30% original weights.

**Calibration is a separate comparison.** Lowering the same V5 verifier’s cutoff from 0.50 to 0.1380 kept 142 instead of 125 positives. These counts do not measure false positives or end-to-end accuracy.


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
