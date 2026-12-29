# V5 configuration reference

[Quickstart](../../README.md#docker) · [API](../api/README.md) · [Model files](../docker/README.md) · [Evaluation](../evaluation/README.md)

Use this guide for `src/trafficvision/cli/annotate.py` and the published `bmaged23/trafficvision:v5` image. The older `annotate_traffic_video.py` has a different command surface. V5 reuses selected helpers and settings from it.

## Which setting wins?

1. The [V5 command](../../src/trafficvision/cli/annotate.py) accepts two positional paths plus the flags below. Run `docker run --rm bmaged23/trafficvision:v5 --help` for the installed interface.
2. V5 loads [video-demo.json](../../configs/inference/video-demo.json) for the detector thresholds, plate geometry, OCR eligibility and minimum read count.
3. [v5-baseline.json](../v5-baseline.json) supplies the verifier cutoff. The streaming implementation fixes the other temporal constants in code.
4. The [public manifest](../../release/v5-public.json) records the release for verification. Editing a manifest does not reconfigure a running model.

**Important:** V5 does not accept `--config`, `--stride` or `--plate-conf`. It ignores the legacy JSON checkpoint paths, `stride`, `vote_window`, `plate_on_vehicles` and `plate_voting`. It always searches vehicle crops and processes every decoded frame. Use a checkpoint flag for an explicit override. The packaged image reads its own configuration files.

## Command options

| Input | Default | Effect |
| --- | --- | --- |
| `input output` | Required | Read one local video and write an MP4. Use distinct paths. |
| `--seconds N` | Whole file | Positive finite number. Frame cap is the ceiling of FPS × N, bounded by the reported frame count when known. |
| `--device DEVICE` | Docker `cuda:0`, source CLI chooses CUDA if available | Plate detector and verifier device. RF-DETR uses its own loader. Expose one GPU to target a specific physical device. |
| `--log-csv FILE` | Off | Write one row per accepted box. Use a new destination. |
| `--vehicle-model FILE` | RF-DETR Medium | Five-class RF-DETR checkpoint with the expected class names. |
| `--plate-model FILE` | YOLO26n V4 | A compatible plate detector. The shared JSON lists an earlier checkpoint. |
| `--verifier FILE` | MobileNetV3-Small V5 | Binary classifier with the expected labels and normalization. A different head requires new calibration. |
| `--ocr-model FILE` | Blended CCT-S Keras model | The model loader also uses the base OCR weights and both YAML files. An ONNX export cannot replace the Keras path. |

## Frame and crop decisions

| Stage | Frozen settings | Practical effect |
| --- | --- | --- |
| [Vehicle tracking](../../experiments/archived/legacy_video.py) | RF-DETR Medium trained at 960 px. High and new-track scores 0.60, low 0.30. ByteTrack match 0.80, score fusion on, buffer `max(1, int(2 × fps))`. | Weaker boxes can sustain an existing track. A track ID applies within a job. |
| Vehicle crop | 5% padding per side clipped to image bounds. Skip bicycles and crops below 8 px on either axis. | The detector receives original-frame pixels. |
| Plate proposals | 640 px inference, confidence ≥ 0.20 | A permissive proposal floor lets later checks reject false candidates. |
| [Geometry](../../src/trafficvision/detection/selection.py) | Width ≥ 8 px and ≤ 70% of vehicle width, aspect ratio 1–6, center ≥ 35% down the vehicle | Keep the highest-confidence valid candidate per vehicle. An invalid top score need not discard the runner-up. |
| Verification | 96 × 160 RGB (height × width), ImageNet normalization, positive class 1, cutoff `0.13802316784858704` | A separate classifier scores the selected crop. Do not compare this score directly with the YOLO confidence. |
| OCR | Source width ≥ 25 px, CCT-S input 64 × 128, batches of up to 16 frames | An 8–24 px accepted plate can be drawn with no new OCR text. |
| [Voting](../../src/trafficvision/visualization/overlay.py) | At least 3 nonempty reads, weighted by crop width | Choose a length by total weight, then vote by character at that length. Suppress strings outside 4–8 characters or containing an underscore. |
| Encoding | FFmpeg libx264, veryfast, CRF 18, 4 threads, yuv420p, faststart | Silent H.264 MP4 with source dimensions and reported FPS. Use even dimensions and constant frame rate. |

## Temporal checks

V5 expresses the plate center relative to the vehicle. For a compatible observation within two frames and a center displacement at most 0.15, the smoothed score is `0.55 × previous + 0.45 × current`. Missing geometry or competing proposals reset the history for that vehicle.

[Offline recovery](../../src/trafficvision/verification/recovery.py) considers original accepted observations up to eight frames either side. An anchor must also clear the raw verifier threshold. The search stops at a gap over two frames, relative displacement over 0.065, or an anchor-to-candidate width ratio outside 0.60–1.65.

- A weak proposal can return with three or more anchors spanning both sides.
- At widths up to 60 px, a score at least 0.35 times the cutoff can also recover with four anchors and a peak score at least twice the cutoff.
- A recovered decision never becomes a new anchor. No recovery rule creates a missing detector box.

## Change one setting safely

For example, compare the default 25 px OCR gate with a stricter 32 px gate on a short clip. Copy the complete JSON and edit only `ocr_min_width`. Mount the copy read-only. This creates a separate experiment without rebuilding the image.

```bash
python3 - <<'PY'
import json
from pathlib import Path
settings = json.loads(Path("configs/inference/video-demo.json").read_text())
settings["ocr_min_width"] = 32
with open("ocr32.json", "x") as f:
    json.dump(settings, f, indent=2)
PY
mkdir -p output
docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  -v "$PWD/ocr32.json:/app/configs/video-demo.json:ro" \
  bmaged23/trafficvision:v5 /input/clip.mp4 /output/ocr32.mp4 \
  --seconds 10 --log-csv /output/ocr32.csv
```

The published `v5` image uses the original mount shown above. For a build from this checkout use `/app/configs/inference/video-demo.json` with the root Dockerfile or `/opt/trafficvision/configs/inference/video-demo.json` with the CI Dockerfile.

Compare nonempty reads and exact matches on the same labeled frames. A stricter gate can suppress bad readings and also discard useful text. Record the image digest, input, overrides and results with each run.
