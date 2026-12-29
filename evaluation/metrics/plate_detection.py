"""Score licence plate detectors on labelled YOLO-format test sets, with the same matching for every model.

Backends: "ultralytics" (.pt, local or from Hugging Face), "oim" (open-image-models YOLOv9 ONNX plate models) and
"yolov5" (old YOLOv5 weights; needs the yolov5 package, so run those in their own environment).

  python -m evaluation.metrics.plate_detection run --models models.json --set NAME IMAGES_DIR LABELS_DIR [--set ...] --out DIR
  python -m evaluation.metrics.plate_detection report --out DIR

"run" writes DIR/metrics/<model>.json, DIR/preds/<model>__<set>.jsonl.gz and a preview grid per model and set;
"report" merges every metrics file into DIR/results.json and DIR/results.md.
Matching: predictions sorted by confidence, each one matched to the unmatched ground-truth plate with the highest IoU
(at least 0.5); AP is the 101-point interpolated average precision (COCO style), AP50-95 the mean over IoU .50:.05:.95.
"""

import argparse
import glob
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

FLOOR = 0.01  # lowest confidence kept from every model (AP is computed from here up)
THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
SIZES = [
    ("tiny <25px", 0, 25),
    ("small 25-50px", 25, 50),
    ("medium 50-100px", 50, 100),
    ("large >=100px", 100, 1e9),
]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- models
def hf_file(repo, name):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, name)


def plate_classes(names):
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    if len(names) == 1:
        return list(names), names
    hit = [
        i
        for i, n in names.items()
        if any(
            k in str(n).lower()
            for k in ("plate", "licen", "registration", "number", "lp")
        )
    ]
    return (hit or list(names)), names


class UltraModel:
    def __init__(self, path, imgsz=None, device=0):
        from ultralytics import YOLO

        self.m = YOLO(path)
        if self.m.task != "detect":
            raise ValueError(f"not a detection model (task={self.m.task})")
        ck = getattr(self.m, "ckpt", None) or {}
        ta = (ck.get("train_args") or {}) if isinstance(ck, dict) else {}
        self.imgsz = int(
            imgsz or (ta.get("imgsz") if isinstance(ta.get("imgsz"), int) else 0) or 640
        )
        self.keep, self.names = plate_classes(self.m.names)
        self.device = device
        self.info = {
            "imgsz": self.imgsz,
            "classes": {str(k): str(v) for k, v in self.names.items()},
            "plate_classes": self.keep,
        }

    def __call__(self, imgs):
        out = []
        for r in self.m.predict(
            imgs,
            imgsz=self.imgsz,
            conf=FLOOR,
            device=self.device,
            verbose=False,
            max_det=100,
        ):
            b = r.boxes
            if b is None or len(b) == 0:
                out.append(np.zeros((0, 5), np.float32))
                continue
            xy = b.xyxy.cpu().numpy()
            c = b.conf.cpu().numpy()
            k = b.cls.cpu().numpy().astype(int)
            m = np.isin(k, self.keep)
            out.append(np.concatenate([xy[m], c[m, None]], 1).astype(np.float32))
        return out


class OIMModel:
    def __init__(self, name, device=0):
        import onnxruntime as ort
        from open_image_models import create_detector

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as e:
                log("  onnxruntime preload_dlls:", e)
        prov = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        self.m = create_detector(name, conf_thresh=FLOOR, batch_size=1, providers=prov)
        used = self.m.model.get_providers() if hasattr(self.m, "model") else prov
        self.imgsz = int(name.split("-")[3])
        self.info = {"imgsz": self.imgsz, "onnx_providers": used}

    def __call__(self, imgs):
        out = []
        for res in self.m.predict(list(imgs)):
            rows = [[*d.bounding_box.xyxy, d.confidence] for d in res]
            out.append(np.array(rows, np.float32).reshape(-1, 5))
        return out


class V5Model:
    def __init__(self, path, imgsz=640, device=0):
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        import yolov5

        self.m = yolov5.load(path, device="cuda:0" if device != "cpu" else "cpu")
        self.m.conf = FLOOR
        self.m.iou = 0.45
        self.m.max_det = 100
        self.imgsz = imgsz
        self.keep, self.names = plate_classes(self.m.names)
        self.info = {
            "imgsz": imgsz,
            "classes": {str(k): str(v) for k, v in self.names.items()},
            "plate_classes": self.keep,
        }

    def __call__(self, imgs):
        res = self.m(
            [im[..., ::-1] for im in imgs], size=self.imgsz
        )  # yolov5 wants RGB arrays
        out = []
        for p in res.pred:
            p = p.cpu().numpy()
            p = p[np.isin(p[:, 5].astype(int), self.keep)] if len(p) else p
            out.append(p[:, :5].astype(np.float32).reshape(-1, 5))
        return out


def load_model(spec, device=0):
    b = spec["backend"]
    if b == "oim":
        return OIMModel(spec["model"], device)
    path = spec.get("path") or hf_file(spec["hf"], spec["file"])
    if b == "ultralytics":
        return UltraModel(path, spec.get("imgsz"), device)
    if b == "yolov5":
        return V5Model(path, spec.get("imgsz", 640), device)
    raise ValueError("unknown backend " + b)


# ---------------------------------------------------------------- data
def parse_line(line):
    """One YOLO label line -> [cx, cy, w, h]. Box lines have 5 numbers; polygon lines (class x1 y1 x2 y2 ...) become the
    polygon's bounding box; anything else is ignored."""
    v = line.split()
    if len(v) == 5:
        return [float(x) for x in v[1:5]]
    if len(v) >= 7 and len(v) % 2 == 1:
        xs = [min(1.0, max(0.0, float(x))) for x in v[1::2]]
        ys = [min(1.0, max(0.0, float(y))) for y in v[2::2]]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        return (
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            if x2 > x1 and y2 > y1
            else None
        )
    return None


def load_set(images_dir, labels_dir, name, limit=0):
    paths = sorted(
        p
        for p in glob.glob(os.path.join(images_dir, "**", "*"), recursive=True)
        if p.lower().endswith(IMG_EXT)
    )
    if limit:
        paths = paths[:limit]
    items = []
    for p in paths:
        rel = os.path.relpath(p, images_dir)
        lab = os.path.join(labels_dir, os.path.splitext(rel)[0] + ".txt")
        rows = []
        if os.path.exists(lab):
            for line in open(lab).read().splitlines():
                r = parse_line(line)
                if r:
                    rows.append(list(r))
        items.append(
            {
                "path": p,
                "rel": rel,
                "source": rel.split(os.sep)[0] if os.sep in rel else name,
                "yolo": rows,
            }
        )
    return items


def read_images(paths, pool):
    import cv2

    return list(pool.map(cv2.imread, paths))


def gt_pixels(yolo, w, h):
    g = np.array(yolo, np.float32).reshape(-1, 4)
    return np.stack(
        [
            (g[:, 0] - g[:, 2] / 2) * w,
            (g[:, 1] - g[:, 3] / 2) * h,
            (g[:, 0] + g[:, 2] / 2) * w,
            (g[:, 1] + g[:, 3] / 2) * h,
        ],
        1,
    )


# ---------------------------------------------------------------- metrics
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)

    def area(x):
        return np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)

    u = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-9), 0).astype(np.float32)


def match(pred, gt, thr):
    """Greedy matching in confidence order. Returns (tp flag per prediction, matched confidence per ground truth)."""
    order = np.argsort(-pred[:, 4], kind="stable") if len(pred) else np.zeros(0, int)
    pred = pred[order]
    tp = np.zeros(len(pred), bool)
    gconf = np.zeros(len(gt), np.float32)
    used = np.zeros(len(gt), bool)
    if len(pred) and len(gt):
        ious = iou_matrix(pred[:, :4], gt)
        for i in np.where((ious >= thr).any(1))[0]:  # indices ascend = confidence order
            cand = np.where(~used & (ious[i] >= thr))[0]
            if len(cand):
                j = cand[np.argmax(ious[i, cand])]
                used[j] = True
                tp[i] = True
                gconf[j] = pred[i, 4]
    return pred[:, 4], tp, gconf


def average_precision(confs, tps, n_gt):
    if n_gt == 0:
        return float("nan")
    if len(confs) == 0:
        return 0.0
    o = np.argsort(-confs, kind="stable")
    tp = tps[o].astype(np.float64)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]  # precision envelope
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        ap += prec[k] if k < len(prec) else 0.0
    return float(ap / 101)


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


IOUS = [round(float(t), 2) for t in np.arange(0.5, 0.96, 0.05)]


def prepare(pred, gt):
    """Match one image at every IoU threshold once; metrics() then only adds these up."""
    d = {
        "m": {},
        "n_gt": len(gt),
        "gw": (gt[:, 2] - gt[:, 0]) if len(gt) else np.zeros(0, np.float32),
        "fpmax": 0.0,
    }
    for thr in IOUS:
        c, t, gc = match(pred, gt, thr)
        d["m"][thr] = (c, t)
        if thr == 0.5:
            d["gconf"] = gc
            fp = c[~t]
            d["fpmax"] = (
                float(fp.max()) if len(fp) else 0.0
            )  # most confident false box in this image
    return d


def metrics(data):
    """data: prepare() output per image. Returns AP50, AP50-95, P/R at thresholds, best F1, recall by plate width."""
    n_gt = sum(d["n_gt"] for d in data)
    res = {"n_images": len(data), "n_gt": int(n_gt)}

    def cat(xs, dt):
        return np.concatenate(xs) if xs else np.zeros(0, dt)

    aps = []
    for thr in IOUS:
        C = cat([d["m"][thr][0] for d in data], np.float32)
        T = cat([d["m"][thr][1] for d in data], bool)
        aps.append(average_precision(C, T, n_gt))
        if thr == 0.5:
            C50, T50 = C, T
    res["AP50"] = round(aps[0], 4)
    res["AP50_95"] = round(float(np.mean(aps)), 4)
    gconf = cat([d["gconf"] for d in data], np.float32)
    gw = cat([d["gw"] for d in data], np.float32)

    def at(t):
        tp = int(((C50 >= t) & T50).sum())
        fp = int(((C50 >= t) & ~T50).sum())
        fn = int(n_gt - tp)
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / n_gt if n_gt else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        return {
            "P": round(P, 4),
            "R": round(R, 4),
            "F1": round(F, 4),
            "TP": tp,
            "FP": fp,
            "FN": fn,
        }

    res["at"] = {str(t): at(t) for t in THRESHOLDS}
    fpmax = np.array([d["fpmax"] for d in data], np.float32)
    res["images_with_false_box"] = {str(t): int((fpmax >= t).sum()) for t in THRESHOLDS}
    best = max(
        (
            at(t) | {"t": round(float(t), 2)}
            for t in np.round(np.arange(0.05, 0.96, 0.01), 2)
        ),
        key=lambda r: (r["F1"], -r["t"]),
    )
    best["P_ci95"] = wilson(best["TP"], best["TP"] + best["FP"])
    best["R_ci95"] = wilson(best["TP"], n_gt)
    res["best_f1"] = best

    def by_size(t):
        return {
            name: [
                int(((gconf >= t) & (gconf > 0) & (gw >= lo) & (gw < hi)).sum()),
                int(((gw >= lo) & (gw < hi)).sum()),
            ]
            for name, lo, hi in SIZES
        }

    res["recall_by_width@0.2"] = by_size(0.2)
    res["recall_by_width@best"] = by_size(best["t"])
    return res


# ---------------------------------------------------------------- preview
def preview(items, preds, path, n=12, t=0.2):
    import cv2

    tiles = []
    pairs = list(zip(items, preds))
    if not any(
        it["yolo"] for it in items
    ):  # no plates in this set: show the false alarms
        pairs = [x for x in pairs if len(x[1]) and x[1][:, 4].max() >= t] or pairs
    for it, p in pairs[:n]:
        im = cv2.imread(it["path"])
        if im is None:
            continue
        h, w = im.shape[:2]
        for b in gt_pixels(it["yolo"], w, h):
            cv2.rectangle(
                im,
                tuple(map(int, b[:2])),
                tuple(map(int, b[2:])),
                (0, 220, 0),
                max(1, w // 300),
            )
        for b in p[p[:, 4] >= t]:
            cv2.rectangle(
                im,
                tuple(map(int, b[:2])),
                tuple(map(int, b[2:4])),
                (0, 0, 255),
                max(1, w // 300),
            )
            cv2.putText(
                im,
                f"{b[4]:.2f}",
                (int(b[0]), max(12, int(b[1]) - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, w / 1200),
                (0, 0, 255),
                max(1, w // 400),
            )
        s = min(320 / w, 240 / h)
        im = cv2.resize(im, (int(w * s), int(h * s)))
        tile = np.full((240, 320, 3), 40, np.uint8)
        tile[: im.shape[0], : im.shape[1]] = im
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.full((240, 320, 3), 40, np.uint8))
    grid = np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(path, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- run / report
def run(a):
    specs = json.load(open(a.models))
    if a.only:
        specs = [s for s in specs if s["name"] in a.only]
    os.makedirs(f"{a.out}/metrics", exist_ok=True)
    os.makedirs(f"{a.out}/preds", exist_ok=True)
    os.makedirs(f"{a.out}/preview", exist_ok=True)
    sets = {name: load_set(im, lb, name, a.limit) for name, im, lb in a.set}
    for name, items in sets.items():
        log(
            f"set {name}: {len(items)} images, {sum(len(i['yolo']) for i in items)} plates, sources {sorted(set(i['source'] for i in items))}"
        )
    pool = ThreadPoolExecutor(4)
    for spec in specs:
        name = spec["name"]
        t0 = time.time()
        out = {"name": name, "spec": spec, "sets": {}}
        mf = f"{a.out}/metrics/{name}.json"
        if os.path.exists(mf):  # a later run adds its sets to the same file
            old = json.load(open(mf))
            if not old.get("error"):
                out = old
        try:
            model = load_model(spec, a.device)
            out["info"] = model.info
            log(f"MODEL {name} loaded {model.info}")
        except Exception as e:
            out["error"] = f"load failed: {type(e).__name__}: {e}"[:500]
            log(f"MODEL {name} FAILED to load: {out['error']}")
            json.dump(out, open(mf, "w"), indent=1)
            continue
        try:
            if (
                "ms_per_image" not in out
            ):  # speed: batch 1, after warm-up, on the first set
                first = next(iter(sets.values()))
                sample = [
                    im
                    for im in read_images([i["path"] for i in first[:60]], pool)
                    if im is not None
                ]
                for im in sample[:5]:
                    model([im])
                ts = time.perf_counter()
                for im in sample[5:]:
                    model([im])
                out["ms_per_image"] = round(
                    1000 * (time.perf_counter() - ts) / max(1, len(sample) - 5), 1
                )
                out["speed_set"] = next(iter(sets))
            for sname, items in sets.items():
                per, raw = [], []
                for s in range(0, len(items), a.batch):
                    chunk = items[s : s + a.batch]
                    imgs = read_images([i["path"] for i in chunk], pool)
                    ok = [(i, im) for i, im in zip(chunk, imgs) if im is not None]
                    preds = model([im for _, im in ok]) if ok else []
                    for (it, im), p in zip(ok, preds):
                        h, w = im.shape[:2]
                        p[:, [0, 2]] = p[:, [0, 2]].clip(0, w)
                        p[:, [1, 3]] = p[:, [1, 3]].clip(0, h)
                        g = gt_pixels(it["yolo"], w, h)
                        per.append((p, prepare(p, g), it))
                        raw.append(p)
                m = metrics([d for _, d, _ in per])
                srcs = sorted(set(it["source"] for _, _, it in per))
                if len(srcs) > 1:
                    m["by_source"] = {}
                    for src in srcs:
                        ms = metrics([d for _, d, it in per if it["source"] == src])
                        m["by_source"][src] = {
                            k: ms[k] for k in ("n_images", "n_gt", "AP50", "AP50_95")
                        } | {"at0.2": ms["at"]["0.2"]}
                out["sets"][sname] = m
                with gzip.open(f"{a.out}/preds/{name}__{sname}.jsonl.gz", "wt") as fh:
                    for p, _, it in per:
                        fh.write(
                            json.dumps(
                                {
                                    "rel": it["rel"],
                                    "p": [
                                        [round(float(v), 1) for v in r[:4]]
                                        + [round(float(r[4]), 4)]
                                        for r in p
                                    ],
                                }
                            )
                            + "\n"
                        )
                preview(
                    [it for _, _, it in per],
                    [p for p, _, _ in per],
                    f"{a.out}/preview/{name}__{sname}.jpg",
                )
                b = m["best_f1"]
                log(
                    f"  {name} on {sname}: AP50 {m['AP50']:.3f}  AP50-95 {m['AP50_95']:.3f}  P/R@0.2 {m['at']['0.2']['P']:.3f}/{m['at']['0.2']['R']:.3f}  best F1 {b['F1']:.3f} at {b['t']}"
                )
            if not any(len(p) for p in raw):
                out["warning"] = "no detections at all on the last set"
        except Exception as e:
            import traceback

            traceback.print_exc()
            out["error"] = f"scoring failed: {type(e).__name__}: {e}"[:500]
        out["seconds"] = round(time.time() - t0, 1)
        json.dump(out, open(mf, "w"), indent=1)
        del model
        if "torch" in sys.modules:
            try:
                sys.modules["torch"].cuda.empty_cache()
            except Exception:
                pass


def report(a):
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{a.out}/metrics/*.json"))]
    json.dump(rows, open(f"{a.out}/results.json", "w"), indent=1)
    set_names = []
    for r in rows:
        for s in r.get("sets", {}):
            if s not in set_names:
                set_names.append(s)
    L = [
        "# Plate detector comparison",
        "",
        "Same matching for every model: IoU >= 0.5, greedy in confidence order. AP = 101-point interpolated (COCO style).",
        "P/R at 0.2 = precision and recall at confidence 0.2 (our video setting). Best F1 = the confidence with the highest F1.",
        "Width columns = share of ground-truth plates found at confidence 0.2, by plate width in the image.",
        "",
    ]
    for s in set_names:
        if all(r["sets"][s]["n_gt"] == 0 for r in rows if s in r.get("sets", {})):
            L += [
                f"## {s} (vehicles with no labelled plate)",
                "",
                "Share of vehicles where the model draws a plate box, by confidence.",
                "",
                "| Model | vehicles | at 0.2 | at 0.3 | at 0.5 |",
                "|---|---|---|---|---|",
            ]
            ranked = sorted(
                [r for r in rows if s in r.get("sets", {})],
                key=lambda r: r["sets"][s]["images_with_false_box"]["0.2"],
            )
            for r in ranked:
                m = r["sets"][s]
                n = max(1, m["n_images"])
                f = m["images_with_false_box"]
                L.append(
                    f"| {r['name']} | {m['n_images']} | "
                    + " | ".join(
                        f"{f[t] / n:.1%} ({f[t]})" for t in ("0.2", "0.3", "0.5")
                    )
                    + " |"
                )
            L.append("")
            continue
        L += [
            f"## {s}",
            "",
            "| Model | AP50 | AP50-95 | P@0.2 | R@0.2 | Best F1 (conf) | "
            + " | ".join(n for n, _, _ in SIZES)
            + " | ms/img | imgsz |",
            "|---|---|---|---|---|---|" + "---|" * len(SIZES) + "---|---|",
        ]
        ranked = sorted(
            [r for r in rows if s in r.get("sets", {})],
            key=lambda r: -r["sets"][s]["AP50_95"],
        )
        for r in ranked:
            m = r["sets"][s]
            a2 = m["at"]["0.2"]
            b = m["best_f1"]
            w = m["recall_by_width@0.2"]
            wc = " | ".join(
                (f"{w[n][0] / w[n][1]:.0%} ({w[n][1]})" if w[n][1] else "-")
                for n, _, _ in SIZES
            )
            L.append(
                f"| {r['name']} | {m['AP50']:.3f} | {m['AP50_95']:.3f} | {a2['P']:.3f} | {a2['R']:.3f} | {b['F1']:.3f} ({b['t']}) | {wc} | {r.get('ms_per_image', '-')} | {(r.get('info') or {}).get('imgsz', '-')} |"
            )
        srcs = sorted({k for r in ranked for k in r["sets"][s].get("by_source", {})})
        if srcs:
            L += [
                "",
                f"AP50-95 by source ({s}):",
                "",
                "| Model | " + " | ".join(srcs) + " |",
                "|---|" + "---|" * len(srcs),
            ]
            for r in ranked:
                bs = r["sets"][s].get("by_source", {})
                L.append(
                    f"| {r['name']} | "
                    + " | ".join(
                        f"{bs[x]['AP50_95']:.3f}" if x in bs else "-" for x in srcs
                    )
                    + " |"
                )
        L.append("")
    bad = [r for r in rows if r.get("error") or r.get("warning")]
    if bad:
        L += (
            ["## Problems", ""]
            + [f"- {r['name']}: {r.get('error') or r.get('warning')}" for r in bad]
            + [""]
        )
    open(f"{a.out}/results.md", "w").write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", required=True)
    r.add_argument(
        "--set",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "IMAGES", "LABELS"),
    )
    r.add_argument("--out", required=True)
    r.add_argument("--device", default=0)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument(
        "--limit",
        type=int,
        default=0,
        help="only the first N images of each set (smoke test)",
    )
    r.add_argument("--only", nargs="*")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
