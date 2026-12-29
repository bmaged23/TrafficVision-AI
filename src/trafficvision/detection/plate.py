"""Select plate proposals in source-resolution vehicle crops."""

import json
import cv2
from trafficvision.detection.selection import select_plate


def plates_on_vehicles(frame, image, cars, plate, a, W, H):
    """Look for one plate inside each vehicle, cropped from the full-resolution frame."""
    crops, meta = [], []
    for v in cars:
        if v["label"] == "bicycle":
            continue
        x1, y1, x2, y2 = v["xy"]
        bw, bh = x2 - x1, y2 - y1
        m = 0.05
        ox, oy, ex, ey = (
            max(0, int(x1 - bw * m)),
            max(0, int(y1 - bh * m)),
            min(W, int(x2 + bw * m)),
            min(H, int(y2 + bh * m)),
        )
        if ex - ox < 8 or ey - oy < 8:
            continue
        crops.append(frame[oy:ey, ox:ex])
        meta.append((v, ox, oy))
    out = []
    if not crops:
        return out
    for r, (v, ox, oy) in zip(
        plate.detector.predict(
            source=crops,
            device=a.device,
            imgsz=a.plate_imgsz,
            conf=a.plate_conf,
            verbose=False,
        ),
        meta,
    ):
        candidates = []
        for b in r.boxes:
            x, y, u, t = b.xyxy[0].tolist()
            candidates.append(([x + ox, y + oy, u + ox, t + oy], float(b.conf[0])))
        best, decisions = select_plate(v["xy"], candidates, a)
        if (
            best
            and getattr(a, "confirmation", None)
            and not a.confirmation.accept(a.frame, v["id"], v["xy"], *best)
        ):
            for decision in decisions:
                if decision["reason"] in ("ocr_eligible", "detection_only"):
                    decision["reason"] = "unconfirmed"
            best = None
        if a.audit:
            a.audit.write(
                json.dumps(
                    dict(
                        frame=a.frame,
                        track=v["id"],
                        vehicle=v["xy"],
                        candidates=decisions,
                    )
                )
                + "\n"
            )
        if best is None:
            continue
        xy, c = best
        reading = (
            plate.read_box(image, xy)
            if image is not None and xy[2] - xy[0] >= a.ocr_min_width
            else None
        )
        text, alt = reading or ("", None)
        quality = 1.0
        if text and a.sharpness_vote:
            left, t, r, b = map(int, xy)
            patch = frame[max(0, t) : b, max(0, left) : r]
            if patch.size:
                sharp = cv2.Laplacian(
                    cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.CV_64F
                ).var()
                quality = 0.5 + sharp / (sharp + 100)
        out.append(
            dict(
                box=xy,
                confidence=c,
                text=text,
                text_alt=alt,
                car=v["id"],
                matched=True,
                quality=quality,
            )
        )
    return out
