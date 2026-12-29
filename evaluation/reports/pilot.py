"""Generate the private V5 pilot report from validated crop manifests."""

from pathlib import Path
import base64
import csv
import hashlib
import json
from collections import Counter
import cv2

ROOT = Path("data/staged/v5")
FLAGS = {
    "97389c100363799623f6199e6d743920d3d60bce7996628a669b829cf2ab5fa9": "Bumper sticker",
    "09d1f353ca77aa526999f4d120991968061eae36002f18393f6628442a46e2a1": "Tailgate advertisement",
    "aac8b7a545df2f5fd13a7dbd8bdab932acd63a73b890735f76bd2e4f8057643b": "Jeep grille",
    "22d5dcf2fd1a8f020aa4e2753f7ca49f5e018fa46216822fc42eac9d9442cbb3": "Door lettering",
}


def load():
    seen = set()
    rows = []
    for f in sorted((ROOT / "crops").glob("*.json")):
        for record in json.loads(f.read_text()):
            path = ROOT / "crops" / record["file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            row = json.loads((ROOT / "decisions" / (path.stem + ".json")).read_text())
            if (
                row["sha256"] != digest
                or row["key"] != f.stem
                or row["file"] != path.name
            ):
                raise ValueError(path)
            rows.append(row)
    if Counter(r["queue"] for r in rows) != json.loads(
        (ROOT / "pilot.json").read_text()
    ):
        raise ValueError("Pilot summary differs from decisions")
    if not FLAGS.keys() <= seen:
        raise ValueError("Reviewed pilot crops missing")
    return rows


def example(r):
    im = cv2.imread(str(ROOT / "crops" / r["file"]))
    scale = 600 / im.shape[1]
    im = cv2.resize(im, (600, round(im.shape[0] * scale)))
    box, score = r["v4"]
    for coords, colour in [(box, (0, 196, 255))] + [
        (b, (245, 220, 35)) for b, _ in r["other"]
    ]:
        x, y, a, b = [round(t * scale) for t in coords]
        cv2.rectangle(im, (x, y), (a, b), colour, 3)
    url = base64.b64encode(cv2.imencode(".jpg", im)[1]).decode()
    source = "Montreal" if r["key"].startswith("montreal-") else "Open Images"
    name = FLAGS[r["sha256"]]
    return f'<article data-score="{score}"><img alt="{name}" src="data:image/jpeg;base64,{url}"><h3>{name} <b>{score:.3f}</b></h3>{source} &middot; <span></span></article>'


def main():
    rows = load()
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    scores = [r["v4"][1] for r in rows if r["v4"]]
    flags = []
    with (out / "V5-candidate-audit.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "source",
                "image_or_second",
                "file",
                "queue",
                "v4_score",
                "left",
                "top",
                "right",
                "bottom",
                "v9_max_anywhere",
                "visual_flag",
                "sha256",
            ]
        )
        for r in rows:
            box, score = r["v4"] or ([""] * 4, "")
            note = FLAGS.get(r["sha256"], "")
            source = "Montreal" if r["key"].startswith("montreal-") else "Open Images"
            writer.writerow(
                [
                    source,
                    r["key"],
                    r["file"],
                    r["queue"],
                    score,
                    *box,
                    max((p[1] for p in r["other"]), default=""),
                    note,
                    r["sha256"],
                ]
            )
            if note:
                flags.append(
                    dict(
                        r,
                        visual_flag=note,
                        scope="V4 box only",
                        approved_for_training=False,
                    )
                )
    (out / "visual-flags.json").write_text(json.dumps(flags, indent=2))
    html = Path(__file__).with_suffix(".html").read_text()
    html = html.replace("@CARDS@", "".join(example(r) for r in flags)).replace(
        "@SCORES@", json.dumps(scores)
    )
    (out / "V5-plate-audit.html").write_text(html)
    print(len(rows), "crops", len(scores), "V4 hits", len(flags), "flagged")
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75]:
        print(t, sum(x >= t for x in scores), sum(x["v4"][1] >= t for x in flags))


if __name__ == "__main__":
    main()
