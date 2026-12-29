"""Report validation mistakes for the frozen-feature pilot."""

from pathlib import Path
import csv
import torch
from training.plate_verification.train import read_manifest
from trafficvision.verification.model import Crops, build_model, LABELS


def main():
    torch.set_num_threads(2)
    root = Path("data/staged/v5")
    samples = read_manifest(root / "verifier-pilot/reviewed.csv")["val"]
    model = build_model()
    model.classifier = torch.nn.Linear(model.classifier[0].in_features, len(LABELS))
    checkpoint = torch.load(root / "transfer.pt", map_location="cpu", weights_only=True)
    assert checkpoint["linear_head"] and checkpoint["imagenet_normalization"]
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    labels = {v: k for k, v in LABELS.items()}
    with (
        torch.inference_mode(),
        (root / "pilot-results.csv").open("w", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(["patch", "label", "prediction", "plate_score"])
        for sample, (image, label) in zip(samples, Crops(samples, True)):
            scores = model(image[None]).softmax(1)[0]
            pred = scores.argmax().item()
            writer.writerow(
                [sample.path.name, labels[label], labels[pred], float(scores[1])]
            )
            if pred != label:
                print(sample.path.stem[:10], labels[label], "predicted", labels[pred])


if __name__ == "__main__":
    main()
