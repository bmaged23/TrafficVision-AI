"""Stage pinned BDD100K mirror images and matching COCO validation labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import random
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]


def download(url):
    for attempt in range(8):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except (URLError, TimeoutError) as error:
            if attempt == 7 or (
                isinstance(error, HTTPError)
                and error.code not in {429, 500, 502, 503, 504}
            ):
                raise
            retry_after = (
                error.headers.get("Retry-After")
                if isinstance(error, HTTPError)
                else None
            )
            try:
                delay = float(retry_after) if retry_after else 2**attempt
            except ValueError:
                delay = 2**attempt
            time.sleep(min(max(delay, 1), 120) + random.uniform(0, 1))


def read_inputs(root):
    config = json.loads((root / "configs/evaluation/vehicle-baseline.json").read_text())
    path = root / config["dataset_candidate"]["validation_manifest"]
    manifest = json.loads(path.read_text())
    content = (path.parent / manifest["image_list"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["image_list_sha256"]:
        raise ValueError("Validation image manifest checksum mismatch")
    paths = content.decode().splitlines()
    if len(paths) != manifest["record_count"] or len(set(paths)) != len(paths):
        raise ValueError("Validation image manifest has an invalid number of entries")
    source = manifest["source"]
    revision = manifest["revision"]
    return config, manifest, paths, f"{source}/resolve/{revision}"


def image_dimensions(data):
    with Image.open(BytesIO(data)) as image:
        dimensions = image.size
        image.verify()
    return dimensions


def prepare(root, output, limit, workers):
    config, manifest, paths, base_url = read_inputs(root)
    if limit is not None and not 1 <= limit <= len(paths):
        raise ValueError("Sample limit must be within the validation manifest size")
    paths = paths[:limit]
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "samples.json"
    index = (
        index_path.read_bytes()
        if index_path.exists()
        else download(f"{base_url}/samples.json")
    )
    if hashlib.sha256(index).hexdigest() != manifest["source_index_sha256"]:
        raise ValueError("Source annotation index checksum mismatch")
    if not index_path.exists():
        index_path.write_bytes(index)
    rows = json.loads(index)["samples"]
    by_path = {row["filepath"]: row for row in rows}
    if len(by_path) != len(rows) or any(path not in by_path for path in paths):
        raise ValueError("Source annotation index does not match the manifest")
    images_dir = output / "images"
    images_dir.mkdir(exist_ok=True)
    class_ids = config["coco_model_class_ids"]

    def stage(item):
        image_id, relative_path = item
        row = by_path[relative_path]
        width, height = (row["metadata"][key] for key in ("width", "height"))
        filename = Path(relative_path).name
        target = images_dir / filename
        if target.exists():
            data = target.read_bytes()
        else:
            data = download(f"{base_url}/{relative_path}")
        if len(data) != row["metadata"]["size_bytes"] or image_dimensions(data) != (
            width,
            height,
        ):
            raise ValueError(f"{filename}: image metadata mismatch")
        if not target.exists():
            partial = target.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(target)
        labels = []
        for detection in row["detections"]["detections"]:
            name = detection["label"]
            if name not in class_ids:
                continue
            x, y, w, h = detection["bounding_box"]
            left, top = max(0, x), max(0, y)
            right, bottom = min(1, x + w), min(1, y + h)
            if not (left < right and top < bottom):
                raise ValueError(f"{filename}: invalid {name} bounding box")
            box = [
                left * width,
                top * height,
                (right - left) * width,
                (bottom - top) * height,
            ]
            labels.append(
                {
                    "image_id": image_id,
                    "category_id": class_ids[name],
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
        return {
            "id": image_id,
            "file_name": filename,
            "width": width,
            "height": height,
        }, labels

    images, annotations = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for image, labels in pool.map(stage, enumerate(paths, 1)):
            images.append(image)
            if len(images) % 50 == 0 or len(images) == len(paths):
                print(f"Staged {len(images):,} / {len(paths):,} images", flush=True)
            for label in labels:
                annotations.append({"id": len(annotations) + 1, **label})
    categories = [{"id": number, "name": name} for name, number in class_ids.items()]
    payload = json.dumps(
        {"images": images, "annotations": annotations, "categories": categories}
    )
    (output / "annotations.json").write_text(payload + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "images": len(images),
                "boxes": len(annotations),
                "sample_only": limit is not None,
                "revision": manifest["revision"],
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 25))
    args = parser.parse_args()
    prepare(ROOT, args.output, args.limit, args.workers)


if __name__ == "__main__":
    main()
