# V5 video pipeline

For a ready-to-run environment use the [public Docker image](../docker/README.md#run-the-published-image). See the [configuration reference](../configuration/README.md) for all settings.

For local inference, run from the repository root with the local GPU environment and FFmpeg on the path. The Python environment needs PyTorch, TorchVision, RF-DETR, Ultralytics, OpenCV, Pillow, Keras with the Torch backend, and fast-plate-ocr. The annotator uses the following local model artifacts.

| Stage | Default checkpoint |
| --- | --- |
| Vehicle detection | `data/staged/vehicle-runs-rfdetr-v1/best_vehicle_rfdetr_medium.pth` |
| Plate proposals | `data/staged/v4/download/plate_v4/weights/best.pt` |
| V5 crop verifier | `data/staged/v5/vertical/trial.pt` |
| OCR | `experiments/m2/ocr-blend-v4e3-a70/model.keras` |

The annotator checks that all four files exist before opening the input. Supply equivalent local artifacts with `--vehicle-model`, `--plate-model`, `--verifier` or `--ocr-model` as needed. The frozen cutoff comes from [the baseline manifest](../v5-baseline.json), so alternate verifier checkpoints require independent calibration before using their results.

```bash
python -m trafficvision.cli.annotate \
  data/staged/video-demo/traffic-full.mp4 data/staged/v5/demo-v5.mp4 \
  --device cuda:0 --seconds 60
```

Omit `--seconds` to process the full input. Use `--device cpu` with a compatible CPU environment. Choose a fresh output filename because the encoder overwrites an existing file at the specified path. Optional `--log-csv` writes accepted boxes and raw and voted OCR text. Keep those logs and the source footage in local staging.


![V5 pipeline](../assets/architecture.svg)

## Frame processing

1. RF-DETR passes detections down to 0.30 to ByteTrack. The 0.60 setting controls high-confidence matches and new tracks. A lower-scoring box can maintain an existing ID.
2. YOLO runs on full-resolution tracked vehicle crops with 640-pixel inference sizing and a 0.20 confidence floor. The selection rules require a minimum full-frame box width of 8 pixels, plate aspect ratio from 1 to 6 and a center at least 35% of the way down the vehicle box.
3. MobileNetV3-small scores each selected crop using RGB input resized to 96 by 160 pixels and ImageNet normalization. V5 applies a short track-relative score history and compares the resulting score with the frozen cutoff. Recovery can restore an existing rejected proposal if nearby, geometrically consistent accepted anchors support it. The bounded lookahead is eight frames and recovered proposals cannot become anchors.
4. OCR batches accepted crops at least 25 pixels wide across up to 16 frames. The overlay displays a voted reading once a vehicle has three nonempty reads. Plate boxes can appear before the text or below the OCR width cutoff.
5. The encoder streams the overlay at the reported source frame rate to an H.264 MP4. The command processes each decoded frame and the generated MP4 carries a video stream only.

See the [V5 annotator](../../src/trafficvision/cli/annotate.py), [video settings](../../configs/inference/video-demo.json), [proposal selection](../../src/trafficvision/detection/selection.py) and [temporal recovery](../../src/trafficvision/verification/recovery.py). For the underlying replay and crop retention figures, see [evaluation](../evaluation/README.md).
