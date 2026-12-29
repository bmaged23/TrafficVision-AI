"""MobileNetV3 verifier, class order and shared crop transform."""

from dataclasses import dataclass
from pathlib import Path
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

LABELS = {"nonplate": 0, "plate": 1}
IMAGE_SIZE = (96, 160)


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


class Crops(Dataset):
    def __init__(self, samples: list[Sample], pretrained=False) -> None:
        self.samples = samples
        steps = [Resize(IMAGE_SIZE), ToTensor()]
        if pretrained:
            steps.append(Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        self.transform = Compose(steps)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            crop = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return crop, sample.label


def build_model(pretrained=False) -> nn.Module:
    if pretrained:
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        model.requires_grad_(False)
        model.classifier = nn.Linear(model.classifier[0].in_features, len(LABELS))
        return model
    return mobilenet_v3_small(weights=None, num_classes=len(LABELS))
