"""Train an experimental linear head with auxiliary weak negatives and positives."""

from pathlib import Path
import cv2
import torch
import csv
import random
import json
import hashlib
from PIL import Image
from training.plate_verification.train import read_manifest
from trafficvision.verification.model import Crops, build_model, LABELS, IMAGE_SIZE

base = Path("data/staged")
d = base / "v5"
out = d / "scale"

transform = Crops([], True).transform
device = "cuda" if torch.cuda.is_available() else "cpu"


def auxiliary():
    ocr = base / "ocr-finetune"
    labels = list(csv.DictReader((ocr / "train.csv").open()))
    random.Random(42).shuffle(labels)
    used = {r["plate_text"] for r in csv.DictReader((ocr / "validation.csv").open())}
    original = {
        r["group"] for r in csv.DictReader((d / "expanded/reviewed.csv").open())
    }
    n = 0
    for row in labels:
        key = row["plate_text"]
        if len(key) < 4 or key in used:
            continue
        group = "ocr-" + Path(row["image_path"]).stem.split(".rf.")[0]
        used.add(key)
        if group in original:
            continue
        im = cv2.imread(str(ocr / row["image_path"]))
        if im is None or min(im.shape[:2]) < 14:
            continue
        yield im, 1, group
        n += 1
        if n == 1200:
            break
    print("extra positives", n, flush=True)
    bdd = base / "vehicle-finetune/dataset"
    groups = set()
    for f in sorted((bdd / "labels/train").glob("*.txt")):
        group = "bdd-" + f.stem
        if group in original:
            continue
        boxes = []
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, w, h = map(float, line.split())
            if (
                c in [1, 3, 4]
                and min(w, h) > 0.065
                and x - w / 2 > 0
                and x + w / 2 < 1
                and y - h / 2 > 0
            ):
                boxes.append((w * h, x, y, w, h))
        if not boxes:
            continue
        im = cv2.imread(str(bdd / "images/train" / (f.stem + ".jpg")))
        H, W = im.shape[:2]
        for _, x, y, w, h in sorted(boxes, reverse=True)[:2]:
            # Upper glass/body detail. This is a weak negative, never gold truth.
            left, t, r, b = (
                int((x - 0.19 * w) * W),
                int((y - 0.31 * h) * H),
                int((x + 0.19 * w) * W),
                int((y - 0.10 * h) * H),
            )
            patch = im[t:b, left:r]
            if min(patch.shape[:2]) < 9:
                continue
            yield patch, 0, group
            groups.add(group)
            n -= 1
            if n == 0:
                return
    print("unmatched positives", n)


def main(hard=False, vertical=False):
    out.mkdir(parents=True, exist_ok=True)
    dest = d / "vertical" if vertical else d / "hard" if hard else out
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(41)
    model = build_model(True).to(device).eval()

    def features(batch):
        with torch.no_grad():
            return (
                model.avgpool(model.features(torch.stack(batch).to(device)))
                .flatten(1)
                .cpu()
            )

    samples = read_manifest(d / "expanded/reviewed.csv")
    train = Crops(samples["train"], True)
    base_x = torch.cat(
        [features(list(x)) for x, _ in torch.utils.data.DataLoader(train, 64)]
    )
    base_y = torch.tensor([s.label for s in samples["train"]])
    seen = set()
    batch = []
    chunks = []
    labels = []
    provenance = []
    for im, y, g in auxiliary():
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        provenance.append([g, y, digest])
        labels.append(y)
        batch.append(transform(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))))
        if len(batch) == 64:
            chunks.append(features(batch))
            batch = []
    if batch:
        chunks.append(features(batch))
    (dest / "auxiliary.json").write_text(json.dumps(provenance))
    print("auxiliary", len(labels), sum(labels), flush=True)
    X = torch.cat([base_x] + chunks)
    Y = torch.cat([base_y, torch.tensor(labels)])
    weights = torch.ones(len(Y))
    weights[len(base_y) :] = 0.15
    if hard:
        from datasets.hard_negative_mining.regions import regions

        patches = []
        for im, kind in regions("train"):
            for height in (None, 8, 14):
                patch = (
                    im
                    if height is None
                    else cv2.resize(
                        im,
                        (max(10, round(height * im.shape[1] / im.shape[0])), height),
                        interpolation=cv2.INTER_AREA,
                    )
                )
                patches.append(
                    transform(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
                )
        X = torch.cat([X, features(patches)])
        Y = torch.cat([Y, torch.zeros(len(patches), dtype=torch.long)])
        weights = torch.cat([weights, torch.full((len(patches),), 0.5)])
        print("hard regions", len(patches) // 3, flush=True)
    if vertical:
        from datasets.hard_negative_mining.vertical_slots import regions as slots

        extra = []
        for im, _, _ in slots("train"):
            for height in (None, 8, 14):
                patch = im
                if height:
                    patch = cv2.resize(
                        im, (height * 3, height), interpolation=cv2.INTER_AREA
                    )
                    patch = cv2.GaussianBlur(patch, (3, 3), 0.65)
                extra.append(
                    transform(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
                )
        X = torch.cat(
            [X] + [features(extra[i : i + 48]) for i in range(0, len(extra), 48)]
        )
        Y = torch.cat([Y, torch.zeros(len(extra), dtype=torch.long)])
        weights = torch.cat([weights, torch.full((len(extra),), 0.22)])
    head = model.classifier.cpu()
    opt = torch.optim.AdamW(head.parameters(), lr=0.01)
    for epoch in range(50):
        loss = (
            torch.nn.functional.cross_entropy(head(X), Y, reduction="none") * weights
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(
        dict(
            state_dict=model.cpu().state_dict(),
            labels=LABELS,
            image_size=IMAGE_SIZE,
            imagenet_normalization=True,
            linear_head=True,
        ),
        dest / "trial.pt",
    )
    print("training rows", len(Y))


if __name__ == "__main__":
    import sys

    main("--hard" in sys.argv or "--vertical" in sys.argv, "--vertical" in sys.argv)
