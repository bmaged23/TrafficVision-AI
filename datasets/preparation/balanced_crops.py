"""Build balanced local training data and preserve the original pilot validation split."""

from pathlib import Path
import csv
import json
import shutil
import hashlib
import random
from collections import Counter
import cv2
from datasets.hard_negative_mining.details import base, src, out

# Reviewed by patch, never inferred from a missing annotation.
NEG = [
    2,
    4,
    7,
    8,
    16,
    24,
    32,
    33,
    34,
    38,
    39,
    41,
    42,
    45,
    46,
    48,
    49,
    54,
    55,
    58,
    65,
    66,
    70,
    72,
    75,
    77,
    79,
    83,
    85,
    91,
    93,
    95,
    96,
    98,
    99,
    106,
    109,
    110,
    114,
    124,
    126,
    133,
    135,
    137,
    140,
    145,
    148,
    150,
    152,
    155,
    156,
    158,
    161,
    165,
    166,
    167,
    177,
    183,
    184,
    188,
    190,
    191,
    193,
    194,
    201,
    202,
    204,
    205,
    207,
    208,
    211,
    217,
    220,
    225,
    226,
    227,
    232,
    233,
    238,
    239,
    243,
    244,
    246,
    256,
    264,
    266,
    268,
    269,
    271,
    273,
    278,
    286,
    287,
    290,
    291,
    292,
    294,
    298,
    301,
    306,
    307,
    309,
    311,
    312,
    313,
    314,
    315,
    316,
    325,
    329,
    333,
    334,
    335,
    343,
    346,
    347,
    349,
    350,
    356,
    358,
    359,
    361,
    362,
    363,
    372,
    373,
    375,
    384,
    386,
    390,
    391,
    395,
    396,
]
POS = [28, 51, 144, 154, 178, 231, 235, 272, 321, 348, 385]


def main():
    pilot = base / "v5/verifier-pilot"
    rows = list(csv.DictReader((pilot / "reviewed.csv").open()))
    files = out / "patches"
    files.mkdir(exist_ok=True)
    for row in rows:
        shutil.copyfile(pilot / row["file"], out / row["file"])
    seen = set()
    candidates = json.loads((out / "candidates.json").read_text())

    def add(im, label, group):
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen:
            return False
        seen.add(digest)
        file = f"patches/{digest}.png"
        assert cv2.imwrite(str(out / file), im)
        rows.append(dict(file=file, label=label, group=group, split="train"))
        return True

    for i in POS + NEG:
        item = candidates[i]
        x, y, a, b = item["box"]
        im = cv2.imread(str(src / "images/train" / (item["source"] + ".jpg")))[y:b, x:a]
        assert hashlib.sha256(im.tobytes()).hexdigest() == item["sha256"]
        add(im, "plate" if i in POS else "nonplate", "bdd-" + item["source"])
    required = sum(1 if r["label"] == "nonplate" else -1 for r in rows)
    ocr = base / "ocr-finetune"
    labels = list(csv.DictReader((ocr / "train.csv").open()))
    random.Random(42).shuffle(labels)
    used = {r["plate_text"] for r in csv.DictReader((ocr / "validation.csv").open())}
    for r in labels:
        if not required:
            break
        text = r["plate_text"]
        if text in used or len(text) < 4:
            continue
        im = cv2.imread(str(ocr / r["image_path"]))
        if im is None or min(im.shape[:2]) < 14:
            continue
        if add(im, "plate", "ocr-" + Path(r["image_path"]).stem.split(".rf.")[0]):
            used.add(text)
            required -= 1
    assert required == 0
    with (out / "reviewed.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(Counter((r["split"], r["label"]) for r in rows))


if __name__ == "__main__":
    main()
