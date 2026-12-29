---
license: other
license_name: cc-by-4.0-contributions
license_link: LICENSE.md
pipeline_tag: image-to-text
tags:
- computer-vision
- ocr
- cct
---

<div align="center">

# CCT-S · License plate OCR

**Read up to ten Latin letters and digits from a cropped plate.**

![Keras + ONNX](https://img.shields.io/badge/Keras%20%2B%20ONNX-334155) ![CCT-S](https://img.shields.io/badge/CCT--S-2563eb) ![Plate OCR](https://img.shields.io/badge/Plate%20OCR-0f766e) ![64×128 RGB](https://img.shields.io/badge/64%C3%97128%20RGB-6554b6) [![CC BY · contributions](https://img.shields.io/badge/CC%20BY%20%C2%B7%20contributions-23733c)](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/blob/main/LICENSE.md)

[Files and versions](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/tree/main) · [Inference](#usage) · [Results](#results) · [License](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/blob/main/LICENSE.md)



</div>

## Architecture

![CCT-S · License plate OCR inference stages](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/resolve/main/assets/architecture.svg)

Five convolutional layers and two blur-pooling stages tokenize the image. Three transformer layers with two attention heads and 96-dimensional projections mix features across the plate. Strip padding after decoding.

| | |
|---|---|
| Base model | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) CCT-S v2 global (MIT), about 1 M parameters |
| How it was made | Fine-tuned on a mix of real, Chinese and synthetic plates, then the weights were blended: 70% fine-tuned (epoch 3) + 30% original, to keep the original's skill on plate styles it was not fine-tuned on |
| Input | 64 x 128 pixels, RGB crop of one plate |
| Output | 10 character slots over `0-9 A-Z` plus a pad character (`_`) |
| Files | `model.keras` (full model, 4.7 MB), `cct_s_v2_global_v4e3_a70.onnx` (5.1 MB, batch size 1), plate and model config YAML files |
| SHA-256 `model.keras` | `2c6893a1f81e380b975cc025a06d4c2fd2ebdc7c377e2e769488cbab9e7e6b22` |
| SHA-256 `.onnx` | `106e30ecd48eade3810fd6cee6e0ebd4956ee36b37a227fef6c3a21759f05545` |

### Training

Each epoch mixed three parts (3 epochs, learning rate 1e-4, EMA weights, plate-only loss):

- **Real plates, about 31%:** crops from five Roboflow Universe sets (v6, chars2, plateocr, saudi_full: CC BY 4.0; lp_ocr_v3: MIT), about 10.9 thousand plates, each seen 5 times per epoch. Labels were cleaned (3 fixed, 38 dropped).
- **Synthetic plates, about 57%:** 300,000 plates from a synthetic plate generator: 13 country-style layouts, 12 colour schemes, frames, screws and stickers, and five camera looks (sharp, soft, motion-blurred, low-resolution, compressed) with rotation up to 30 degrees, perspective, night, glare and shadow. Layouts are styled imitations, not official plate designs.
- **Chinese plates, about 12%:** [CCPD](https://github.com/detectRecog/CCPD) crops with the province character dropped (research use only).

The evaluation sets were never used for training: 680 real validation plates, an 841-crop test set (only 270 distinct plates, augmented copies), 249 Turkish plates and the OpenALPR EU, BR and US sets (AGPL-3.0, test only).

## Results

![Exact plate matches in percent · one crop per prediction](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s/resolve/main/assets/results.svg)

**Exact match improved by 4.0 points** on 841 test crops from 270 distinct plates. Results fell on three of the four external sets. Use the rows below to judge transfer to your camera.

Exact-match percentage per crop, original model against this one (95% intervals from resampling distinct plates):

| Set | Original CCT-S v2 | 70/30 blend |
|---|---|---|
| Real validation (680) | 64.9 | **81.8** [78.6, 84.6] |
| Test set (841 crops) | 76.1 | **80.1** [76.9, 83.2] |
| Test set, per distinct plate (lenient O/0, I/1) | 80.8 | **83.1** |
| Turkish (249) | 86.7 | 84.3 |
| OpenALPR EU (108) | 93.5 | 93.5 |
| OpenALPR BR (114) | 98.2 | 97.4 |
| OpenALPR US (222) | 89.2 | 86.9 |

The lenient row counts distinct plates and treats O/0 and I/1 as equivalent. The chart uses strict per-crop scores. The recognizer does not transcribe non-Latin scripts.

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

## License and attribution

Bola Maged licenses the original fine-tuning contributions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing, credit the author, link this card and the license, and describe changes.

Check the [fast-plate-ocr terms](https://github.com/ankandrew/fast-plate-ocr) and the [CCPD](https://github.com/detectRecog/CCPD) training-source conditions before commercial use. These grants cover only rights held by the author. Training images and third-party components retain their own terms.

Suggested credit: **Bola Maged**, [CCT-S · License plate OCR](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s).
