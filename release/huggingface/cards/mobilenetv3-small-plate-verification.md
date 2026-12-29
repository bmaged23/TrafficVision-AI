---
license: other
license_name: cc-by-4.0-contributions
license_link: LICENSE.md
pipeline_tag: image-classification
tags:
- computer-vision
- license-plate
- mobilenet-v3
---

<div align="center">

# MobileNetV3-Small · Plate verification

**Score a candidate crop as a plate or a lookalike such as a grille or empty mount.**

![PyTorch](https://img.shields.io/badge/PyTorch-334155) ![MobileNetV3-Small](https://img.shields.io/badge/MobileNetV3--Small-2563eb) ![Binary classification](https://img.shields.io/badge/Binary%20classification-0f766e) ![96×160 RGB](https://img.shields.io/badge/96%C3%97160%20RGB-6554b6) [![CC BY · contributions](https://img.shields.io/badge/CC%20BY%20%C2%B7%20contributions-23733c)](https://huggingface.co/bola23/mobilenetv3-small-plate-verification/blob/main/LICENSE.md)

[Files and versions](https://huggingface.co/bola23/mobilenetv3-small-plate-verification/tree/main) · [Inference](#usage) · [Results](#results) · [License](https://huggingface.co/bola23/mobilenetv3-small-plate-verification/blob/main/LICENSE.md)



</div>

## Architecture

![MobileNetV3-Small · Plate verification inference stages](https://huggingface.co/bola23/mobilenetv3-small-plate-verification/resolve/main/assets/architecture.svg)

The ImageNet backbone stays frozen. Global pooling yields a 576-element vector, and a trained linear layer replaces the original classifier. Index 0 is `nonplate`, index 1 is `plate`. The output is a ranking score. Calibrate a cutoff on examples from your target camera.

| Setting | Value |
| --- | --- |
| Input | One tight crop, RGB, height 96 × width 160 |
| Normalization | ImageNet mean and standard deviation |
| Objective | Weighted cross-entropy on cached features |
| Training | AdamW, LR 0.01, 50 full-batch updates |
| Hard negatives | Vertical grilles, empty mounts and other plate-like regions |
| Operating cutoff | 0.13802316784858704 |

## Results

![Known plates retained out of 152 · identity-grouped test split · higher is better](https://huggingface.co/bola23/mobilenetv3-small-plate-verification/resolve/main/assets/results.svg)

**142 of 152 positive crops retained (93.4%).** The default cutoff kept 125. Calibration used the fifth percentile of 70 separate development crops. Splits were grouped by plate identity.

| Training variant | At 0.50 | Calibrated cutoff | At calibrated cutoff |
| --- | ---: | ---: | ---: |
| Pilot | 96 | 0.3904 | 147 |
| Expanded | 128 | 0.5238 | 126 |
| Vertical negatives (this checkpoint) | 125 | 0.1380 | 142 |

The [ImageNet classifier](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) has no binary plate head. The comparison uses trained heads and operating points. These positive-only counts cannot estimate rejection of false detections.

## Download

```bash
python -m pip install -U huggingface_hub
hf download bola23/mobilenetv3-small-plate-verification plate-verifier-v5.pt --local-dir .
```

Check the SHA-256 digest before loading the checkpoint.

```text
7f2715c40036ed44dfc48f6fd718ef15eba7b555e8eb0a957691a83f1e0c0840  plate-verifier-v5.pt
```

## Usage

```python
# pip install torch torchvision pillow
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

ckpt = torch.load("plate-verifier-v5.pt", map_location="cpu", weights_only=True)
model = mobilenet_v3_small(weights=None)
model.classifier = torch.nn.Linear(model.classifier[0].in_features, 2)
model.load_state_dict(ckpt["state_dict"])
model.eval()
prepare = T.Compose([
    T.Resize((96, 160)), T.ToTensor(),
    T.Normalize([.485, .456, .406], [.229, .224, .225]),
])
crop = ImageOps.exif_transpose(Image.open("candidate.jpg")).convert("RGB")
with torch.inference_mode():
    score = model(prepare(crop).unsqueeze(0)).softmax(1)[0, 1].item()
print(score, score >= 0.13802316784858704)
```

## License and attribution

Bola Maged licenses the original fine-tuning contributions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing, credit the author, link this card and the license, and describe changes.

The [TorchVision](https://github.com/pytorch/vision) backbone and the source imagery have separate terms. These grants cover only rights held by the author. Training images and third-party components retain their own terms.

Suggested credit: **Bola Maged**, [MobileNetV3-Small · Plate verification](https://huggingface.co/bola23/mobilenetv3-small-plate-verification).
