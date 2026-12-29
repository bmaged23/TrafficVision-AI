"""Stage the V4 detector and V5 verifier for review, leaving the frozen originals intact."""

import argparse
import hashlib
import json
from pathlib import Path
import pickletools
import shutil
import zipfile

import torch
from ultralytics import YOLO

from v5_artifacts import ROOT, MANIFEST_PATH, check_records

DETECTOR = "data/staged/v4/download/plate_v4/weights/best.pt"
VERIFIER = "data/staged/v5/vertical/trial.pt"


def inspect_archive(path):
    with zipfile.ZipFile(path) as archive:
        metadata = archive.read(
            next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        )
    for _, value, _ in pickletools.genops(metadata):
        if isinstance(value, str) and any(
            s in value.lower()
            for s in (
                "/home/",
                "/kaggle/",
                "/mnt/",
                "/content/",
                "c:\\users",
                "hf_",
                "wandb.ai/",
            )
        ):
            raise ValueError(f"Review path or credential-like metadata in {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    target = parser.parse_args().destination
    manifest = json.loads(MANIFEST_PATH.read_text())
    check_records(
        {k: manifest["assets"][k] for k in (DETECTOR, VERIFIER)}, ROOT, "local"
    )
    target.mkdir(parents=True, exist_ok=False)
    original = YOLO(str(ROOT / DETECTOR), task="detect")
    model = original.model
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    model.pt_path = "plate-detector-v4.pt"
    model.yaml["yaml_file"] = "yolo26n.yaml"
    model.args = {"task": "detect", "imgsz": 640, "model": model.pt_path}
    model.criterion = None
    detector = target / model.pt_path
    keep = {k: original.ckpt[k] for k in ("version", "license", "docs")}
    torch.save(dict(keep, model=model, train_args=model.args), detector)
    inspect_archive(detector)
    restored = YOLO(str(detector), task="detect").model
    state = restored.state_dict()
    if state.keys() != snapshot.keys() or any(
        not torch.equal(v, state[k]) for k, v in snapshot.items()
    ):
        raise ValueError("Detector weights changed")
    if restored.names != {0: "plate"}:
        raise ValueError("Unexpected class labels")
    verifier = target / "plate-verifier-v5.pt"
    shutil.copyfile(ROOT / VERIFIER, verifier)
    inspect_archive(verifier)
    if (
        hashlib.file_digest(verifier.open("rb"), "sha256").hexdigest()
        != manifest["assets"][VERIFIER]["sha256"]
    ):
        raise ValueError("Verifier copy mismatch")
    with (target / "SHA256SUMS").open("w") as hashes:
        for path in (detector, verifier):
            with path.open("rb") as stream:
                print(
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                    path.name,
                    file=hashes,
                )
    print("Exact detector tensors:", len(snapshot), "Verifier copy verified")


if __name__ == "__main__":
    main()
