---
pipeline_tag: image-classification
tags:
- mobilenet-v3
- torchvision
- license-plate
- computer-vision
---

# MobileNetV3-Small — Plate Verification

[Vehicle detection](https://huggingface.co/bola23/trafficvision-vehicle-rfdetr-medium) → [Plate detection](https://huggingface.co/bola23/yolo26n-plate-detection) → **Plate verification** → [Plate OCR](https://huggingface.co/bola23/trafficvision-plate-ocr-cct-s)

Score a cropped detection as plate or nonplate. A two-class linear head trained on frozen ImageNet features helps filter lookalikes such as grilles and empty mounts. Supply a tight RGB crop, not a whole vehicle.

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

## Training, evaluation and limitations

The V5 cutoff of 0.13802316784858704 retained **142 of 152 positive crops (93.4%)** on a split grouped by plate identity. Ten real plates were rejected. These counts measure positive recall only. Estimating false positives requires negative examples.

The low cutoff favors recall. Validate it on the target camera before deployment. Glare, motion blur and partial occlusion can change scores. This standalone example omits temporal recovery and OCR.

Use authorized imagery and protect identifying information. This card grants no rights to the underlying training data.
