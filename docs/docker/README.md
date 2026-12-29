# TrafficVision V5 GPU container

Build from the active TrafficVision checkout in WSL or on a Linux x86-64 Docker host. The image uses Python 3.13, PyTorch with CUDA 12.6, Keras with its PyTorch backend, and FFmpeg with libx264. The host needs an NVIDIA GPU and a compatible driver. Docker Desktop uses the WSL 2 backend on Windows. On a standalone Linux host, configure the NVIDIA Container Toolkit for Docker. Leave enough free space for the CUDA wheels, unpacked image and build cache, and check the Windows volume that stores Docker's virtual disk if building from WSL.


![Image release checks](../assets/cicd.svg)

## Run the published image

The [public image and tags](https://hub.docker.com/r/bmaged23/trafficvision/tags) include all seven runtime assets. Use `v5` for the frozen demo environment. For a reproducible installation, record the digest returned by Docker.

```bash
docker pull bmaged23/trafficvision:v5
docker image inspect bmaged23/trafficvision:v5 --format '{{index .RepoDigests 0}}'
docker run --rm bmaged23/trafficvision:v5 --help
```

### GPU and output checks

This probe uses the same image and skips model initialization.

```bash
docker run --rm --gpus all --network none --entrypoint python \
  bmaged23/trafficvision:v5 -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

If the probe fails, check `nvidia-smi` on the host and Docker GPU integration. To select the second physical GPU, replace `--gpus all` with `--gpus device=1`. Inside the container that single visible GPU is `cuda:0`. Exposing two GPUs does not split a video automatically.

Place a clip at `input/clip.mp4` and run a preview from Linux or WSL.

```bash
mkdir -p input output
docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  bmaged23/trafficvision:v5 /input/clip.mp4 /output/preview.mp4 \
  --seconds 10 --log-csv /output/preview.csv
head -n 3 output/preview.csv
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames output/preview.mp4
```

The final command uses FFprobe on the host. Compare dimensions and FPS with the input. A header-only CSV after a successful run means there were no accepted boxes. For permission errors, check that the host user can write to `output`. If encoding fails, inspect free space and input dimensions. Use even dimensions for yuv420p.

### Try a different detector

Mount a trusted weights directory with `-v "$PWD/weights:/weights:ro"` before the image name. Append `--plate-model /weights/candidate.pt` after the video paths. Use distinct outputs and evaluate the same source intervals. [Configuration precedence](../configuration/README.md) covers every model override.

### Build from a public checkout

Use the CI Dockerfile to reuse the verified public base and update inference code. The default Dockerfile below requires original research checkpoints which are not part of a fresh clone.

```bash
docker build -f docker/Dockerfile.ci -t trafficvision-v5 .
docker run --rm --network none trafficvision-v5 --help
```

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
