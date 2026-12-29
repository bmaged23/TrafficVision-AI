"""Verify the frozen V5 checkout, stage its model assets, or restore them."""

import argparse
import hashlib
import os
import json
from pathlib import Path
import re
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "release/v5-manifest.json"
CARD_PATH = ROOT / "release/huggingface/README.md"
CHUNK_SIZE = 1024 * 1024


def check_file(path, expected, label):
    if not path.is_file():
        raise ValueError(f"{label}: missing {path}")
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"{label}: unexpected size for {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected["sha256"]:
        raise ValueError(f"{label}: SHA-256 mismatch for {path}")


def check_records(records, root, label):
    errors = []
    for path, expected in records.items():
        try:
            check_file(root / path, expected, label)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("\n".join(errors))


def check_checkout(manifest):
    check_records(manifest["runtime_source"], ROOT, "frozen source")


def stage_assets(assets, output):
    check_records(assets, ROOT, "local asset")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    try:
        for path in assets:
            target = output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        check_records(assets, output, "staged asset")
        shutil.copyfile(MANIFEST_PATH, output / MANIFEST_PATH.name)
        shutil.copyfile(CARD_PATH, output / "README.md")
    except (Exception, KeyboardInterrupt):
        shutil.rmtree(output)
        raise


def destination_for(path):
    destination = ROOT / path
    if destination.resolve() != destination:
        raise ValueError(f"asset destination resolves through a symlink: {destination}")
    if destination.is_symlink():
        raise ValueError(f"asset destination is a symlink: {destination}")
    return destination


def install_asset(source, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".v5-") as pending:
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, pending, length=CHUNK_SIZE)
        pending.flush()
        check_file(Path(pending.name), expected, "restore copy")
        try:
            destination.hardlink_to(Path(pending.name))
        except FileExistsError:
            check_file(destination, expected, "concurrently installed asset")


def restore_assets(assets, source, repo_id, revision):
    missing = {}
    for path, expected in assets.items():
        destination = destination_for(path)
        if destination.exists():
            check_file(destination, expected, "existing asset")
        else:
            missing[path] = destination

    inputs = {}
    for path in missing:
        if source is not None:
            inputs[path] = source / path
        else:
            from huggingface_hub import hf_hub_download

            inputs[path] = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=path,
                    revision=revision,
                    repo_type="model",
                    token=False,
                )
            )
        check_file(inputs[path], assets[path], "incoming asset")

    for path, destination in missing.items():
        install_asset(inputs[path], destination, assets[path])
    check_records(assets, ROOT, "restored asset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser(
        "verify", help="verify the frozen checkout and model assets"
    )
    verify.add_argument(
        "--with-evidence",
        action="store_true",
        help="also check private calibration CSVs",
    )
    stage = commands.add_parser(
        "stage", help="create a local, unpublished model bundle"
    )
    stage.add_argument("--output", required=True, type=Path)
    restore = commands.add_parser(
        "restore", help="restore missing model assets without replacing existing files"
    )
    location = restore.add_mutually_exclusive_group(required=True)
    location.add_argument("--source", type=Path, help="directory created by stage")
    location.add_argument(
        "--repo-id", help="public Hugging Face model repository, OWNER/NAME"
    )
    restore.add_argument("--revision", help="full Hugging Face commit SHA")
    args = parser.parse_args()
    if args.command == "restore":
        if args.repo_id and (
            not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", args.repo_id)
            or not re.fullmatch(r"[0-9a-f]{40}", args.revision or "")
        ):
            parser.error(
                "--repo-id requires OWNER/NAME and --revision requires a 40-character commit SHA"
            )
        if args.source is not None and args.revision is not None:
            parser.error("--revision is only used with --repo-id")

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        check_checkout(manifest)
        assets = manifest["assets"]
        if args.command == "verify":
            check_records(
                assets, Path(os.getenv("TRAFFICVISION_ASSETS", ROOT)), "local asset"
            )
            if args.with_evidence:
                check_records(manifest["evaluation_evidence"], ROOT, "private evidence")
        elif args.command == "stage":
            stage_assets(assets, args.output)
        else:
            restore_assets(assets, args.source, args.repo_id, args.revision)
    except ImportError:
        parser.exit(1, "Hugging Face restore requires the huggingface_hub package.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"V5 {args.command} complete ({len(assets)} model files).")


if __name__ == "__main__":
    main()
