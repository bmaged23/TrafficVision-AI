# TrafficVision V5 GPU container

Build from the active TrafficVision checkout in WSL or on a Linux x86-64 Docker host. The image uses Python 3.13, PyTorch with CUDA 12.6, Keras with its PyTorch backend, and FFmpeg with libx264. The host needs an NVIDIA GPU and a compatible driver. Docker Desktop uses the WSL 2 backend on Windows. On a standalone Linux host, configure the NVIDIA Container Toolkit for Docker. Leave enough free space for the CUDA wheels, unpacked image and build cache, and check the Windows volume that stores Docker's virtual disk if building from WSL.


![Image release checks](../assets/cicd.svg)

## Build

Run from the repository root with these local assets in place. The build context includes the model files so the image can process videos offline.

| Component | Local file |
| --- | --- |
| RF-DETR Medium vehicle detector | `data/staged/vehicle-runs-rfdetr-v1/best_vehicle_rfdetr_medium.pth` |
| V4 plate detector | `data/staged/v4/download/plate_v4/weights/best.pt` |
| V5 plate crop verifier | `data/staged/v5/vertical/trial.pt` |
| V4 blended OCR model | `experiments/m2/ocr-blend-v4e3-a70/model.keras` |
| Base OCR weights loaded at startup | `experiments/m2/ocr-model/best.keras` |
| OCR architecture and preprocessing | `data/staged/ocr-finetune/models/model.yaml` and `data/staged/ocr-finetune/models/plate.yaml` |

```bash
docker build --platform linux/amd64 -t trafficvision-v5 .
```

The build pulls the Python base image and installs system and Python dependencies. The final build step checks that the V5 CLI can load its imports without network access.

## Annotate a video

Set `INPUT_DIR` to the absolute path of a directory containing `clip.mp4` and `OUTPUT_DIR` to a separate writable directory.

```bash
mkdir -p "$OUTPUT_DIR"
docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$INPUT_DIR,dst=/input,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/output" \
  trafficvision-v5 /input/clip.mp4 /output/annotated.mp4 \
  --log-csv /output/plates.csv
```

The container runs the V5 annotator on `cuda:0`. It writes an annotated H.264 MP4 and, when requested, a CSV of accepted plate boxes, scores, OCR readings and votes. Add `--seconds 5` for a short GPU smoke test. Run `docker run --rm trafficvision-v5 --help` for CLI options.

## Release automation

Pull the public GPU image with `docker pull bmaged23/trafficvision:v5`. It includes the public detector export. The local Dockerfile above builds from the original frozen checkpoints.

GitHub Actions runs tests on pull requests, pushes to master and the release branch, and manual checks. The CI Dockerfile pins the public image by digest, reuses its CUDA dependencies and weights, and checks runtime files against `release/v5-public.json`. Changes to frozen inference code require a reviewed manifest update. Changes to weights or dependencies require a new base release and digest.

To publish a reviewed revision, push a new semantic version tag such as `v5.0.1`. The publish job uses the GitHub Actions secret `DOCKERHUB_TOKEN` for the bmaged23 account. Pull requests cannot run this job. Each release has its own tag. The original `v5` tag stays fixed.
