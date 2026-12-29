"""Train a MobileNetV3-small binary plate crop verifier.

Run from the repository root:
    .venv-local-gpu/bin/python scripts/v5_train_verifier.py reviewed.csv verifier.pt

The CSV requires file,label,group,split columns. File paths are relative to the
CSV. Labels are plate or nonplate. Splits are train or val. Assign each source
group wholly to one split. The output is a PyTorch state dict with preprocessing
metadata. Use the plate-minus-nonplate logit for calibration on separate data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision.transforms import Compose, Resize, ToTensor, Normalize


LABELS = {"nonplate": 0, "plate": 1}
IMAGE_SIZE = (96, 160)


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def read_manifest(path: Path) -> dict[str, list[Sample]]:
    samples: dict[str, list[Sample]] = {"train": [], "val": []}
    group_splits: dict[str, str] = {}
    hash_assignments: dict[bytes, tuple[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"file", "label", "group", "split"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns file,label,group,split")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            filename, label, group, split = (
                (row[key] or "").strip() for key in ("file", "label", "group", "split")
            )
            image_path = Path(filename)
            if not filename or image_path.is_absolute() or not group:
                raise ValueError(f"{location}: expected a relative file path and a nonempty group")
            if label not in LABELS or split not in samples:
                raise ValueError(f"{location}: expected plate/nonplate label and train/val split")
            if group_splits.setdefault(group, split) != split:
                raise ValueError(f"{location}: group leakage across splits for {group!r}")
            image_path = path.parent / image_path
            try:
                with image_path.open("rb") as image_file:
                    digest = hashlib.file_digest(image_file, "sha256").digest()
            except OSError as error:
                raise ValueError(f"{location}: cannot read {image_path}: {error}") from error
            prior_split, prior_label = hash_assignments.setdefault(digest, (split, label))
            if prior_split != split:
                raise ValueError(f"{location}: file hash leakage across splits")
            if prior_label != label:
                raise ValueError(f"{location}: identical file has conflicting labels")
            samples[split].append(Sample(image_path, LABELS[label]))
    for split, rows in samples.items():
        if {row.label for row in rows} != set(LABELS.values()):
            raise ValueError(f"{path}: {split} must contain both plate and nonplate samples")
    return samples


class Crops(Dataset):
    def __init__(self, samples: list[Sample], pretrained=False) -> None:
        self.samples = samples
        steps = [Resize(IMAGE_SIZE), ToTensor()]
        if pretrained:
            steps.append(Normalize([.485, .456, .406], [.229, .224, .225]))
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


def validation_score(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    totals = torch.zeros(len(LABELS), device=device)
    correct = torch.zeros_like(totals)
    with torch.inference_mode():
        for images, labels in loader:
            labels = labels.to(device)
            predictions = model(images.to(device)).argmax(dim=1)
            totals += torch.bincount(labels, minlength=len(LABELS))
            correct += torch.bincount(labels[predictions == labels], minlength=len(LABELS))
    return (correct / totals).mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrained", action="store_true", help="Download ImageNet weights and fit only a linear classifier")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    try:
        samples = read_manifest(args.manifest)
    except ValueError as error:
        parser.error(str(error))

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train = DataLoader(Crops(samples["train"], args.pretrained), batch_size=args.batch_size, shuffle=True)
    val = DataLoader(Crops(samples["val"], args.pretrained), batch_size=args.batch_size)
    model = build_model(args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_score = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.pretrained:
            model.features.eval()
        for images, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        score = validation_score(model, val, device)
        print(f"epoch={epoch} val_balanced_accuracy={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "architecture": "mobilenet_v3_small",
                    "labels": LABELS,
                    "imagenet_normalization": args.pretrained,
                    "linear_head": args.pretrained,
                    "image_size": IMAGE_SIZE,
                    "state_dict": model.state_dict(),
                    "val_balanced_accuracy": score,
                },
                args.output,
            )


if __name__ == "__main__":
    main()

