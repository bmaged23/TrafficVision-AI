"""Prepare the car-crop plate data and fine-tune a YOLO26 plate detector on it.

  python -m training.plate_detection.train_custom prepare --root CROPS [--dry-run] [--train-list N --val-list N]
  python -m training.plate_detection.train_custom train --root CROPS --init yolo26s.pt --name crop-s-coco --out RUNS --epochs 8 ...

CROPS is the output of datasets/preparation/plate_crops.py (images/, labels/, manifest.jsonl).

prepare  filters the negative crops and writes CROPS/data.yaml. Negatives come from vehicles with no labelled plate.
         In sources whose labels are known to be incomplete (UAE, Open Images) a "hard negative" may be a real plate
         that nobody labelled, so those are kept only where our detector's confidence was below --hard-cap (0.3).
         Hard negatives from the fully labelled sources (LPR, UC3M, Europe) are all kept. Hard negatives are capped at
         --hard-frac (15%) of the positive crops in each split.
train    fine-tunes one model and logs every epoch (precision, recall, mAP, minutes, images per second).
"""

import argparse
import json
import os
import random
import time
from collections import Counter

RISKY = ("uae", "open_images")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def prepare(
    root,
    hard_cap=0.3,
    risky=RISKY,
    hard_frac=0.15,
    dry_run=False,
    seed=0,
    train_list=0,
    val_list=0,
):
    rows = [json.loads(line) for line in open(f"{root}/manifest.jsonl")]
    rng = random.Random(seed)
    report, drop = {}, []
    for split in ("train", "val"):
        pos = [r for r in rows if r["split"] == split and r["kind"] == "pos"]
        hard = [r for r in rows if r["split"] == split and r["kind"] == "hard_neg"]
        easy = [r for r in rows if r["split"] == split and r["kind"] == "easy_neg"]
        risky_out = [
            r
            for r in hard
            if r["source"] in risky and r.get("ours_max", 1.0) >= hard_cap
        ]
        gone = {r["id"] for r in risky_out}
        kept = [r for r in hard if r["id"] not in gone]
        cap = int(hard_frac * len(pos))
        over = []
        if len(kept) > cap:
            rng.shuffle(kept)
            over, kept = kept[cap:], kept[:cap]
        drop += risky_out + over
        report[split] = {
            "positive_crops": len(pos),
            "plates": sum(r.get("plates", 1) for r in pos),
            "hard_neg_before": len(hard),
            "hard_neg_dropped_risky_source": len(risky_out),
            "hard_neg_dropped_over_cap": len(over),
            "hard_neg_kept": len(kept),
            "hard_neg_kept_by_source": dict(Counter(r["source"] for r in kept)),
            "easy_neg_kept": len(easy),
            "easy_neg_kept_by_source": dict(Counter(r["source"] for r in easy)),
        }
    if dry_run:
        return report
    for r in drop:
        for p in (
            f"{root}/images/{r['split']}/{r['source']}/{r['id']}.jpg",
            f"{root}/labels/{r['split']}/{r['source']}/{r['id']}.txt",
        ):
            if os.path.exists(p):
                os.remove(p)
    yaml = {"train": "images/train", "val": "images/val"}
    for split, n, key in (("train", train_list, "train"), ("val", val_list, "val")):
        if n:  # smoke test: a small random list of images
            files = sorted(
                os.path.join(dp, f)
                for dp, _, fs in os.walk(f"{root}/images/{split}")
                for f in fs
                if f.endswith(".jpg")
            )
            rng.shuffle(files)
            open(f"{root}/{split}-list.txt", "w").write("\n".join(files[:n]) + "\n")
            yaml[key] = f"{root}/{split}-list.txt"
    open(f"{root}/data.yaml", "w").write(
        f"path: {root}\ntrain: {yaml['train']}\nval: {yaml['val']}\nnames:\n  0: license_plate\n"
    )
    n_img = {
        s: sum(len(fs) for _, _, fs in os.walk(f"{root}/images/{s}"))
        for s in ("train", "val", "test")
    }
    n_lab = {
        s: sum(len(fs) for _, _, fs in os.walk(f"{root}/labels/{s}"))
        for s in ("train", "val", "test")
    }
    report["files"] = {"images": n_img, "labels": n_lab}
    json.dump(report, open(f"{root}/prepare-report.json", "w"), indent=1)
    return report


def train(a):
    from ultralytics import YOLO

    model = YOLO(a.init)
    t0 = time.time()
    state = {"last": t0}

    def on_epoch(trainer):
        now = time.time()
        et = now - state["last"]
        state["last"] = now
        m = getattr(trainer, "metrics", None) or {}
        n = len(getattr(getattr(trainer, "train_loader", None), "dataset", None) or [])

        def g(k):
            return float(m.get(k, float("nan")))

        log(
            f"[{a.name}] EPOCH {trainer.epoch + 1}/{trainer.epochs}  {et / 60:.1f} min ({n / max(et, 1):.0f} train img/s incl. val)  "
            f"P {g('metrics/precision(B)'):.3f}  R {g('metrics/recall(B)'):.3f}  mAP50 {g('metrics/mAP50(B)'):.3f}  mAP50-95 {g('metrics/mAP50-95(B)'):.3f}  "
            f"val box loss {g('val/box_loss'):.3f}  elapsed {(now - t0) / 60:.1f} min"
        )

    model.add_callback("on_fit_epoch_end", on_epoch)
    log(
        f"[{a.name}] START init={a.init} data={a.root}/data.yaml epochs={a.epochs} imgsz={a.imgsz} batch={a.batch} workers={a.workers} device={a.device}"
    )
    model.train(
        data=f"{a.root}/data.yaml",
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        device=a.device,
        project=a.out,
        name=a.name,
        exist_ok=True,
        optimizer="AdamW",
        lr0=a.lr0,
        lrf=0.1,
        warmup_epochs=1,
        close_mosaic=a.close_mosaic,
        patience=a.patience,
        fraction=a.fraction,
        plots=False,
        seed=0,
        amp=True,
        verbose=False,
    )
    best = f"{a.out}/{a.name}/weights/best.pt"
    s = {
        "name": a.name,
        "init": a.init,
        "minutes": round((time.time() - t0) / 60, 1),
        "best": best,
        "best_bytes": os.path.getsize(best) if os.path.exists(best) else None,
    }
    json.dump(s, open(f"{a.out}/{a.name}/summary.json", "w"), indent=1)
    log(f"[{a.name}] DONE {s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--hard-cap", type=float, default=0.3)
    p.add_argument("--hard-frac", type=float, default=0.15)
    p.add_argument("--train-list", type=int, default=0)
    p.add_argument("--val-list", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--root", required=True)
    t.add_argument("--init", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--device", default="0")
    t.add_argument("--lr0", type=float, default=0.001)
    t.add_argument("--close-mosaic", type=int, default=2)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "prepare":
        print(
            json.dumps(
                prepare(
                    a.root,
                    a.hard_cap,
                    hard_frac=a.hard_frac,
                    dry_run=a.dry_run,
                    train_list=a.train_list,
                    val_list=a.val_list,
                ),
                indent=1,
            )
        )
    else:
        train(a)


if __name__ == "__main__":
    main()
