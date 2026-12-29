"""Build car-crop plate data: crop every detected vehicle out of plate dataset images, carry the plate labels into each
crop, and add checked negative crops (vehicles with no plate).

The video pipeline looks for plates inside vehicle crops, so the plate detector should be trained and tested on the same
kind of image. Each vehicle (RF-DETR, bicycles skipped) is cropped with a random 3-12% margin per side. A crop keeps every
plate that is at least 60% inside it; a crop that cuts a plate (1-60% inside) is skipped, and a crop that is almost the
whole image (>= 85% of it) is skipped because the full image is already training data.

Negatives (train and val only) are vehicles with no labelled plate, checked by our plate detector and two second-opinion
detectors trained on other data:
  - any detector >= 0.5 anywhere             -> probably a plate the dataset did not label: dropped
  - a second-opinion detector >= 0.15         -> uncertain: dropped
  - only our detector fires (0.15 to 0.5)     -> hard negative (one of our false alarms): kept
  - nothing >= 0.15                           -> easy negative: kept (only a random share of quiet crops is checked
                                                 by the second opinions; unchecked ones are not used)
Kept negatives are capped per split (default 15% hard and 5% easy, relative to the positives).

  python -m datasets.preparation.plate_crops --dataset combined-plate-v1 --splits test val train \
      --extra plateblur-test IMAGES LABELS --vehicle-model best_vehicle_rfdetr_medium.pth \
      --models models.json --ours ours-yolo26n --second oim-yolo-v9-s-608 morse-v11x --out plate-crops-v1
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np


from evaluation.metrics.plate_detection import (
    load_set,
    load_model,
    gt_pixels,
    SIZES,
    log,
)  # noqa: E402

HARD_MIN, STRONG, SECOND_MIN = 0.15, 0.5, 0.15


class Reservoir:
    def __init__(self, k, rng):
        self.k, self.rng, self.items, self.n = k, rng, [], 0

    def add(self, make):
        self.n += 1
        if len(self.items) < self.k:
            self.items.append(make())
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.items[j] = make()


def tile(img, boxes, size=(220, 160)):
    import cv2

    h, w = img.shape[:2]
    s = min(size[0] / w, size[1] / h)
    im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    for b, color, text in boxes:
        x1, y1, x2, y2 = (int(v * s) for v in b)
        cv2.rectangle(im, (x1, y1), (x2, y2), color, 1)
        if text:
            cv2.putText(
                im,
                text,
                (x1, max(9, y1 - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )
    t = np.full((size[1], size[0], 3), 40, np.uint8)
    t[: im.shape[0], : im.shape[1]] = im
    return t


def grid(tiles, path, title):
    import cv2

    if not tiles:
        return
    tiles = list(tiles)
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 40))
    g = np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)])
    bar = np.full((28, g.shape[1], 3), 20, np.uint8)
    cv2.putText(
        bar,
        title,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(path, np.vstack([bar, g]), [cv2.IMWRITE_JPEG_QUALITY, 88])


class Vehicles:
    def __init__(self, path, conf):
        from rfdetr import RFDETR

        self.m = RFDETR.from_checkpoint(str(path))
        self.conf = conf
        cn = getattr(self.m, "class_names", None)
        self.names = dict(cn) if isinstance(cn, dict) else dict(enumerate(cn))

    def __call__(self, bgr_list):
        from PIL import Image

        pil = [Image.fromarray(im[..., ::-1].copy()) for im in bgr_list]
        try:
            dets = self.m.predict(pil, threshold=self.conf)
            if not isinstance(dets, list) or len(dets) != len(pil):
                raise ValueError("batch output mismatch")
        except Exception:
            dets = [self.m.predict(p, threshold=self.conf) for p in pil]
        out = []
        for d in dets:
            conf = (
                d.confidence.tolist()
                if d.confidence is not None
                else [1.0] * len(d.xyxy)
            )
            out.append(
                [
                    (list(map(float, xy)), str(self.names.get(int(c), c)), float(s))
                    for xy, c, s in zip(d.xyxy.tolist(), d.class_id.tolist(), conf)
                ]
            )
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--dataset",
        required=True,
        help="root with images/<split>/<source> and labels/<split>/<source>",
    )
    ap.add_argument("--splits", nargs="+", default=["test", "val", "train"])
    ap.add_argument(
        "--extra",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "IMAGES", "LABELS"),
        help="more test sets (positives only)",
    )
    ap.add_argument("--vehicle-model", required=True)
    ap.add_argument("--vehicle-conf", type=float, default=0.4)
    ap.add_argument(
        "--models",
        required=True,
        help="model list JSON (score_plate_detectors.py format)",
    )
    ap.add_argument("--ours", required=True)
    ap.add_argument("--second", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=0)
    ap.add_argument("--hard-frac", type=float, default=0.15)
    ap.add_argument("--easy-frac", type=float, default=0.05)
    ap.add_argument("--min-vehicle-width", type=int, default=40)
    ap.add_argument(
        "--whole-frac",
        type=float,
        default=0.85,
        help="skip a crop covering this share of the photo or more (the photo is already "
        "training data); use 1.01 for sources whose full photos are not trained on, so close-ups are kept",
    )
    ap.add_argument(
        "--easy-check-frac",
        type=float,
        default=0.3,
        help="share of quiet negative crops checked by the second opinions",
    )
    ap.add_argument(
        "--test-noplate",
        action="store_true",
        help="for test sets, also save every vehicle without a labelled plate "
        "(unchecked, empty label) as split <name>-noplate, to measure false alarms on cars with no plate",
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="first N images per split (smoke test)"
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import cv2

    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    specs = {s["name"]: s for s in json.load(open(a.models))}
    log("loading vehicle model")
    veh = Vehicles(a.vehicle_model, a.vehicle_conf)
    log("vehicle classes:", veh.names)
    log("loading plate models", a.ours, a.second)
    ours = load_model(specs[a.ours], a.device)
    second = [load_model(specs[n], a.device) for n in a.second]
    os.makedirs(a.out, exist_ok=True)
    stats = Counter()
    manifest = open(f"{a.out}/manifest.jsonl", "w")
    prev = {
        k: Reservoir(n, rng)
        for k, n in (
            ("pos", 36),
            ("hard_neg", 36),
            ("easy_neg", 12),
            ("drop_unlabelled", 24),
            ("drop_uncertain", 12),
        )
    }
    pool = ThreadPoolExecutor(4)
    jobs = [
        (s, f"{a.dataset}/images/{s}", f"{a.dataset}/labels/{s}", s in ("train", "val"))
        for s in a.splits
        if s == "test"
    ]
    jobs += [(n, im, lb, False) for n, im, lb in a.extra]
    jobs += [
        (s, f"{a.dataset}/images/{s}", f"{a.dataset}/labels/{s}", s in ("train", "val"))
        for s in a.splits
        if s != "test"
    ]
    test_names = [j[0] for j in jobs if not j[3]]
    last_test = (
        test_names[-1] if test_names else None
    )  # the scorer waits for TEST_READY before scoring the crops
    t0 = time.time()
    for split, imdir, lbdir, with_neg in jobs:
        items = load_set(imdir, lbdir, split, a.limit)
        log(f"SPLIT {split}: {len(items)} images (negatives: {with_neg})")
        stage = f"{a.out}/_neg/{split}"
        os.makedirs(stage, exist_ok=True)
        negs, pending, n_pos = [], [], 0

        def flush():
            """Decide each pending negative crop. Second opinions run only where they can change the outcome: on every crop
            our detector fires on (0.15 to 0.5), and on a random share of the quiet crops (enough for the small easy quota)."""
            if not pending:
                return
            crops = [c for c, _ in pending]
            po = ours(crops)
            omax = [float(o[:, 4].max()) if len(o) else 0.0 for o in po]
            sbox = [np.zeros((0, 5), np.float32) for _ in crops]
            smax = [0.0] * len(crops)
            selected = [
                k
                for k in range(len(crops))
                if omax[k] < STRONG
                and (omax[k] >= HARD_MIN or rng.random() < a.easy_check_frac)
            ]
            todo = list(selected)
            for m in second:
                if not todo:
                    break
                res = m([crops[k] for k in todo])
                for k, r in zip(todo, res):
                    sbox[k] = np.concatenate([sbox[k], r])
                    smax[k] = max(smax[k], float(r[:, 4].max()) if len(r) else 0.0)
                todo = [
                    k for k in todo if smax[k] < SECOND_MIN
                ]  # already decided otherwise: skip the next model
            checked = set(selected)
            for k, (crop, meta) in enumerate(pending):
                o, sb = po[k], sbox[k]
                meta["ours_max"] = round(omax[k], 3)
                meta["second_max"] = round(smax[k], 3)
                if max(omax[k], smax[k]) >= STRONG:
                    kind = "drop_unlabelled"
                elif smax[k] >= SECOND_MIN:
                    kind = "drop_uncertain"
                elif omax[k] >= HARD_MIN:
                    kind = "hard_neg"
                elif k in checked:
                    kind = "easy_neg"
                else:
                    stats[f"{split}/{meta['source']}/easy_unchecked"] += 1
                    continue
                stats[f"{split}/{meta['source']}/{kind}"] += 1
                prev[kind].add(
                    lambda crop=crop, o=o, sb=sb: tile(
                        crop,
                        [
                            (b[:4], (0, 0, 255), f"{b[4]:.2f}")
                            for b in o
                            if b[4] >= HARD_MIN
                        ]
                        + [
                            (b[:4], (255, 160, 0), f"{b[4]:.2f}")
                            for b in sb
                            if b[4] >= SECOND_MIN
                        ],
                    )
                )
                if kind in ("hard_neg", "easy_neg"):
                    p = f"{stage}/{meta['id']}.jpg"
                    cv2.imwrite(p, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    meta["kind"] = kind
                    negs.append((meta, p))
            pending.clear()

        for s in range(0, len(items), 8):
            chunk = items[s : s + 8]
            imgs = list(pool.map(cv2.imread, [i["path"] for i in chunk]))
            ok = [(it, im) for it, im in zip(chunk, imgs) if im is not None]
            stats[f"{split}/unreadable"] += len(chunk) - len(ok)
            if not ok:
                continue
            vdets = veh([im for _, im in ok])
            for (it, im), vs in zip(ok, vdets):
                H, W = im.shape[:2]
                src = it["source"]
                gts = gt_pixels(it["yolo"], W, H)
                stats[f"{split}/{src}/images"] += 1
                stats[f"{split}/{src}/plates"] += len(gts)
                covered = np.zeros(len(gts), bool)
                vs = [v for v in vs if v[1] != "bicycle"]
                stats[f"{split}/{src}/vehicles"] += len(vs)
                for vi, (vb, vcls, vconf) in enumerate(vs):
                    x1, y1, x2, y2 = vb
                    bw, bh = x2 - x1, y2 - y1
                    if bw < a.min_vehicle_width:
                        stats[f"{split}/{src}/skip_small_vehicle"] += 1
                        continue
                    m = nrng.uniform(0.03, 0.12, 4)
                    cx1, cy1 = max(0, int(x1 - bw * m[0])), max(0, int(y1 - bh * m[1]))
                    cx2, cy2 = min(W, int(x2 + bw * m[2])), min(H, int(y2 + bh * m[3]))
                    if (cx2 - cx1) * (cy2 - cy1) >= a.whole_frac * W * H:
                        stats[f"{split}/{src}/skip_whole_image"] += 1
                        covered |= _inside(gts, (cx1, cy1, cx2, cy2)) >= 0.6
                        continue
                    frac = _inside(gts, (cx1, cy1, cx2, cy2))
                    if ((frac > 0.01) & (frac < 0.6)).any():
                        stats[f"{split}/{src}/skip_cut_plate"] += 1
                        continue
                    keep = frac >= 0.6
                    cid = hashlib.sha1(f"{it['rel']}|{vi}".encode()).hexdigest()[:16]
                    meta = {
                        "id": cid,
                        "split": split,
                        "source": src,
                        "src": it["rel"],
                        "vehicle": [round(v, 1) for v in vb],
                        "vcls": vcls,
                        "vconf": round(vconf, 3),
                        "crop": [cx1, cy1, cx2, cy2],
                    }
                    crop = im[cy1:cy2, cx1:cx2]
                    if keep.any():
                        covered |= keep
                        cw, ch = cx2 - cx1, cy2 - cy1
                        rows = []
                        for g in gts[keep]:
                            gx1, gy1, gx2, gy2 = (
                                max(g[0], cx1) - cx1,
                                max(g[1], cy1) - cy1,
                                min(g[2], cx2) - cx1,
                                min(g[3], cy2) - cy1,
                            )
                            rows.append(
                                f"0 {(gx1 + gx2) / 2 / cw:.6f} {(gy1 + gy2) / 2 / ch:.6f} {(gx2 - gx1) / cw:.6f} {(gy2 - gy1) / ch:.6f}"
                            )
                        d = f"{a.out}/images/{split}/{src}"
                        os.makedirs(d, exist_ok=True)
                        os.makedirs(d.replace("/images/", "/labels/", 1), exist_ok=True)
                        cv2.imwrite(
                            f"{d}/{cid}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95]
                        )
                        open(
                            f"{d.replace('/images/', '/labels/', 1)}/{cid}.txt", "w"
                        ).write("\n".join(rows) + "\n")
                        meta.update(kind="pos", plates=int(keep.sum()))
                        manifest.write(json.dumps(meta) + "\n")
                        n_pos += 1
                        stats[f"{split}/{src}/pos"] += 1
                        stats[f"{split}/{src}/pos_plates"] += int(keep.sum())
                        gk = [
                            (g[0] - cx1, g[1] - cy1, g[2] - cx1, g[3] - cy1)
                            for g in gts[keep]
                        ]
                        prev["pos"].add(
                            lambda c=crop, gk=gk: tile(
                                c, [(b, (0, 220, 0), "") for b in gk]
                            )
                        )
                    elif with_neg and not (frac > 0.01).any():
                        pending.append((crop.copy(), meta))
                        if len(pending) >= 32:
                            flush()
                    elif a.test_noplate and not with_neg and not (frac > 0.01).any():
                        d = f"{a.out}/images/{split}-noplate/{src}"
                        os.makedirs(d, exist_ok=True)
                        os.makedirs(d.replace("/images/", "/labels/", 1), exist_ok=True)
                        cv2.imwrite(
                            f"{d}/{cid}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95]
                        )
                        open(
                            f"{d.replace('/images/', '/labels/', 1)}/{cid}.txt", "w"
                        ).close()
                        meta.update(kind="noplate_test")
                        manifest.write(json.dumps(meta) + "\n")
                        stats[f"{split}/{src}/noplate_test"] += 1
                for name, lo, hi in SIZES:
                    w = gts[:, 2] - gts[:, 0] if len(gts) else np.zeros(0)
                    sel = (w >= lo) & (w < hi)
                    stats[f"{split}/{src}/plates_{name}"] += int(sel.sum())
                    stats[f"{split}/{src}/covered_{name}"] += int((sel & covered).sum())
                stats[f"{split}/{src}/plates_covered"] += int(covered.sum())
            done = s + len(chunk)
            if done % 400 < 8:
                log(
                    f"  {split}: {done}/{len(items)} images, {n_pos} positive crops, {len(negs)} negatives kept so far ({time.time() - t0:.0f}s)"
                )
        flush()
        # cap the negatives and move the chosen ones into the dataset
        for kind, frac_cap in (("hard_neg", a.hard_frac), ("easy_neg", a.easy_frac)):
            pool_k = [x for x in negs if x[0]["kind"] == kind]
            rng.shuffle(pool_k)
            chosen = pool_k[: int(frac_cap * n_pos)]
            stats[f"{split}/{kind}_candidates"] += len(pool_k)
            stats[f"{split}/{kind}_kept"] += len(chosen)
            for meta, p in chosen:
                d = f"{a.out}/images/{split}/{meta['source']}"
                os.makedirs(d, exist_ok=True)
                os.makedirs(d.replace("/images/", "/labels/", 1), exist_ok=True)
                shutil.move(p, f"{d}/{meta['id']}.jpg")
                open(
                    f"{d.replace('/images/', '/labels/', 1)}/{meta['id']}.txt", "w"
                ).close()
                manifest.write(json.dumps(meta) + "\n")
        shutil.rmtree(stage, ignore_errors=True)
        manifest.flush()
        log(
            f"SPLIT {split} done: {n_pos} positive crops, negatives kept: hard {stats[f'{split}/hard_neg_kept']}, easy {stats[f'{split}/easy_neg_kept']} ({time.time() - t0:.0f}s)"
        )
        if split == last_test:
            open(f"{a.out}/TEST_READY", "w").write("test crops written\n")
            log("TEST_READY written")
    shutil.rmtree(f"{a.out}/_neg", ignore_errors=True)
    names = [j[0] for j in jobs]
    open(f"{a.out}/data.yaml", "w").write(
        "path: .\n"
        + "".join(f"{k}: images/{k}\n" for k in ("train", "val", "test") if k in names)
        + "names:\n  0: license_plate\n"
    )
    json.dump(dict(sorted(stats.items())), open(f"{a.out}/stats.json", "w"), indent=1)
    for k, r in prev.items():
        grid(
            r.items,
            f"{a.out}/preview-{k}.jpg",
            {
                "pos": "Positive crops (green = labelled plate)",
                "hard_neg": "Hard negatives kept (red = our detector false alarm)",
                "easy_neg": "Easy negatives kept",
                "drop_unlabelled": "Dropped: probably an unlabelled plate (red = ours, orange = second opinion)",
                "drop_uncertain": "Dropped: a second-opinion detector saw a plate",
            }[k]
            + f" - {r.n} total",
        )
    log("DONE", f"{time.time() - t0:.0f}s")


def _inside(gts, crop):
    """Fraction of each plate's area inside the crop box."""
    if len(gts) == 0:
        return np.zeros(0)
    cx1, cy1, cx2, cy2 = crop
    iw = np.clip(np.minimum(gts[:, 2], cx2) - np.maximum(gts[:, 0], cx1), 0, None)
    ih = np.clip(np.minimum(gts[:, 3], cy2) - np.maximum(gts[:, 1], cy1), 0, None)
    area = np.clip(gts[:, 2] - gts[:, 0], 1e-6, None) * np.clip(
        gts[:, 3] - gts[:, 1], 1e-6, None
    )
    return iw * ih / area


if __name__ == "__main__":
    main()
