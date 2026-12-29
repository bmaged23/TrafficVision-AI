"""Index explicit Open Images negatives. Missing plate annotations never count."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import re

VEHICLES = {"/m/0k4j", "/m/01bjv", "/m/07r04", "/m/0h2r6", "/m/04_sv"}
PLATE = "/m/01jfm_"


def audit(rows):
    cars, absent, present = set(), set(), set()
    for key, source, label, value in rows:
        if label == PLATE:
            if value == "0" and source == "verification":
                absent.add(key)
            if value == "1":
                present.add(key)
        elif label in VEHICLES and value == "1":
            cars.add(key)
    ids = sorted((cars & absent) - present)
    return ids, dict(
        vehicles=len(cars),
        absent=len(absent),
        positives=len(present),
        conflicts=len(absent & present),
        eligible=len(ids),
    )


def download(key, dest):
    if not re.fullmatch("[0-9a-f]{16}", key):
        raise ValueError("Invalid image ID")
    path = dest / (key + ".jpg")
    try:
        if not path.exists():
            with urlopen(
                "https://open-images-dataset.s3.amazonaws.com/train/" + path.name,
                timeout=18,
            ) as req:
                data = req.read(16000000)
            if not data.startswith(bytes.fromhex("ffd8")) or not data.endswith(
                bytes.fromhex("ffd9")
            ):
                return False
            path.write_bytes(data)
        return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/staged/v5"))
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    root = args.root
    stats, used = {}, set()
    for split in ("test", "validation", "train"):
        with (root / "meta" / (split + ".csv")).open() as f:
            ids, stats[split] = audit(csv.reader(f))
        assert not used.intersection(ids)
        used.update(ids)
        (root / (split + "-ids.txt")).write_text("".join(k + "\n" for k in ids))
        print(split, stats[split], flush=True)
    (root / "sources.json").write_text(json.dumps(stats, indent=2))
    if args.sample > 0:
        dest = root / "oi-train"
        dest.mkdir(exist_ok=True)
        sample = sorted(ids, key=lambda x: hashlib.sha256(x.encode()).digest())[
            : args.sample
        ]
        with ThreadPoolExecutor(5) as pool:
            print(
                "Downloaded",
                sum(pool.map(lambda k: download(k, dest), sample)),
                "of",
                len(sample),
            )


if __name__ == "__main__":
    main()
