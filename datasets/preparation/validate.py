"""Verify the frozen E01 and E02 validation image lists."""

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "datasets" / "manifests"


def validate(filename, list_key, hash_key, count_key, entry_pattern):
    path = MANIFEST_DIR / filename
    metadata = json.loads(path.read_text(encoding="utf-8"))
    payload = (path.parent / metadata[list_key]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata[hash_key]:
        raise ValueError(f"{filename}: image list digest mismatch")
    entries = payload.decode("utf-8").splitlines()
    if len(entries) != metadata[count_key] or len(entries) != len(set(entries)):
        raise ValueError(f"{filename}: unexpected number of unique entries")
    if not all(re.fullmatch(entry_pattern, entry) for entry in entries):
        raise ValueError(f"{filename}: invalid image list entry")
    return entries


def main():
    vehicles = validate(
        "bdd100k-mirror-validation.json",
        "image_list",
        "image_list_sha256",
        "record_count",
        r"data/[a-f0-9]{8}-[a-f0-9]{8}\.jpg",
    )
    plates = validate(
        "uc3m-lp-plate-validation.json",
        "id_list",
        "id_list_sha256",
        "validation_image_count",
        r"[0-9]{5}",
    )
    config = json.loads((ROOT / "configs/evaluation/vehicle-baseline.json").read_text())
    pilot = config.get("initial_pilot")
    if pilot is not None:
        count = pilot["image_count"]
        payload = ("\n".join(vehicles[:count]) + "\n").encode()
        if (
            count < 1
            or count > len(vehicles)
            or hashlib.sha256(payload).hexdigest() != pilot["selected_list_sha256"]
        ):
            raise ValueError("E01 vehicle validation pilot checksum mismatch")
    exclusions_path = ROOT / "datasets/manifests/uc3m-validation-exclusions.json"
    exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))["exclusions"]
    if any(entry["development_image_id"] in plates for entry in exclusions):
        raise ValueError("UC3M-LP validation contains a quarantined image")
    print(f"Verified vehicle validation list ({len(vehicles):,} images)")
    print(f"Verified plate validation list ({len(plates):,} images)")


if __name__ == "__main__":
    main()
