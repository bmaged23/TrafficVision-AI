---
license: other
license_name: non-commercial-research-only
license_link: https://github.com/bmaged23/TrafficVision-AI
pipeline_tag: image-to-text
library_name: keras
tags:
  - ocr
  - license-plate
  - traffic
  - onnx
  - beta
---

# CCT-S — Plate OCR

[Vehicle detection](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) → [Plate detection](https://huggingface.co/bola23/yolo26n-plate-detection) → [Plate verification](https://huggingface.co/bola23/mobilenetv3-small-plate-verification) → **Plate OCR**

> **Public beta.** Numbers come from a development evaluation, not a confirmatory benchmark. Training data includes sources that allow non-commercial research use only. Use for non-commercial research only.

Reads the characters of a cropped licence plate (Latin letters and digits, up to 10 characters). It is the OCR stage of [TrafficVision AI](https://github.com/bmaged23/TrafficVision-AI), after the [plate detector](https://huggingface.co/bola23/trafficvision-plate-yolo26n).

| | |
|---|---|
| Base model | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) CCT-S v2 global (MIT), about 1 M parameters |
| How it was made | Fine-tuned on a mix of real, Chinese and synthetic plates, then the weights were blended: 70% fine-tuned (epoch 3) + 30% original, to keep the original's skill on plate styles it was not fine-tuned on |
| Input | 64 x 128 pixels, RGB crop of one plate |
| Output | 10 character slots over `0-9 A-Z` plus a pad character (`_`) |
| Files | `model.keras` (full model, 4.7 MB), `cct_s_v2_global_v4e3_a70.onnx` (5.1 MB, batch size 1), plate and model config YAML files |
| SHA-256 `model.keras` | `2c6893a1f81e380b975cc025a06d4c2fd2ebdc7c377e2e769488cbab9e7e6b22` |
| SHA-256 `.onnx` | `106e30ecd48eade3810fd6cee6e0ebd4956ee36b37a227fef6c3a21759f05545` |

## Training data

Each epoch mixed three parts (3 epochs, learning rate 1e-4, EMA weights, plate-only loss):

- **Real plates, about 31%:** crops from five Roboflow Universe sets (v6, chars2, plateocr, saudi_full: CC BY 4.0; lp_ocr_v3: MIT), about 10.9 thousand plates, each seen 5 times per epoch. Labels were cleaned (3 fixed, 38 dropped).
- **Synthetic plates, about 57%:** 300,000 plates from the project's own generator (`scripts/synth_plates_v4.py`): 13 country-style layouts, 12 colour schemes, frames, screws and stickers, and five camera looks (sharp, soft, motion-blurred, low-resolution, compressed) with rotation up to 30 degrees, perspective, night, glare and shadow. Layouts are styled imitations, not official plate designs.
- **Chinese plates, about 12%:** [CCPD](https://github.com/detectRecog/CCPD) crops with the province character dropped (research use only).

The evaluation sets were never used for training: 680 real validation plates, an 841-crop test set (only 270 distinct plates, augmented copies), 249 Turkish plates and the OpenALPR EU, BR and US sets (AGPL-3.0, test only).

## Results

Exact-match percentage per crop, original model against this one (95% intervals from resampling distinct plates):

| Set | Original CCT-S v2 | This model |
|---|---|---|
| Real validation (680) | 64.9 | **81.8** [78.6, 84.6] |
| Test set (841 crops) | 76.1 | **80.1** [76.9, 83.2] |
| Test set, per distinct plate (lenient O/0, I/1) | 80.8 | **83.1** |
| Turkish (249) | 86.7 | 84.3 |
| OpenALPR EU (108) | 93.5 | 93.5 |
| OpenALPR BR (114) | 98.2 | 97.4 |
| OpenALPR US (222) | 89.2 | 86.9 |

Without blending, the fine-tuned model reads its own kind of plate better but falls by about 11 points on the unseen sets (Brazil 98% to 75%); the 70/30 blend keeps nearly all of the original's skill there.

On a 60-second Montreal traffic video (plates only 15 to 41 pixels wide, no labels), this model gave the same text for a plate in 34% of its readings, against 20% for the previous reader. That measures stability, not accuracy.

## Download

The following command downloads the [files for this example](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/tree/5d586b8294019ddfd7ac63a7d45a39ba295a029a) into the current directory using a pinned revision.

```bash
python -m pip install -U huggingface_hub
hf download bola23/trafficvision-plate-ocr-cct-s \
  cct_s_v2_global_v4e3_a70.onnx cct_s_v2_global_plate_config.yaml \
  --revision 5d586b8294019ddfd7ac63a7d45a39ba295a029a --local-dir .
```

## Usage

Save one tightly cropped plate as `plate_crop.jpg`. The example uses the ONNX export. The [Keras checkpoint](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/blob/main/model.keras) is available separately.

```python
# pip install "fast-plate-ocr[onnx]"
from fast_plate_ocr import LicensePlateRecognizer

reader = LicensePlateRecognizer(
    onnx_model_path="cct_s_v2_global_v4e3_a70.onnx",
    plate_config_path="cct_s_v2_global_plate_config.yaml",
    device="cpu",
)
print(reader.run_one("plate_crop.jpg").plate.replace("_", ""))   # one crop at a time
```

The ONNX file takes one crop per call; batch input is not supported. `model.keras` loads with `keras.saving.load_model(..., compile=False)` after importing `fast_plate_ocr.train.model.layers`, `.loss` and `.metric`.

## Limitations

- Latin letters and digits only, up to 10 characters; no Arabic or Chinese output.
- Tiny or blurred plates are often misread or come back blank; reading the same plate over several frames and voting works better than trusting one frame.
- Letters I and O are easy to confuse with 1 and 0. The unblended fine-tuned model read plates containing I or O worse than the original on the 841-crop test set (72.7% against 77.3%); the 70/30 blend was not scored separately on those plates.
- The test set has few distinct plates, so differences of one or two points are within noise.
- Beta: no evaluation on Canadian plate layouts, which appear in the demo video.
