"""Select one plate per vehicle independently of recognition."""


def select_plate(vehicle, candidates, a):
    x, y, right, bottom = vehicle
    decisions = []
    best = None
    for box, score in candidates:
        left, t, r, b = box
        w, h = r - left, b - t
        if h <= 0 or not a.plate_min_aspect <= w / h <= a.plate_max_aspect:
            reason = "aspect"
        elif (t + b) / 2 < y + a.plate_min_height_frac * (bottom - y):
            reason = "position"
        elif w < a.plate_min_width:
            reason = "too_small"
        elif w > 0.7 * (right - x):
            reason = "too_wide"
        else:
            reason = "runner_up"
            if best is None or score > candidates[best][1]:
                best = len(decisions)
        decisions.append(dict(box=box, score=score, reason=reason))
    if best is None:
        return None, decisions
    box, score = candidates[best]
    decisions[best]["reason"] = (
        "ocr_eligible" if box[2] - box[0] >= a.ocr_min_width else "detection_only"
    )
    return (box, score), decisions


class PlateConfirmation:
    """Require two strong observations before showing a plate or voting on OCR.

    Coordinates are vehicle-relative. History expires after one second.
    No boxes are generated when a detection is missing.
    """

    def __init__(self, fps, start=0.60, keep=0.30):
        self.window = max(1, round(fps))
        self.start, self.keep = start, keep
        self.history = {}

    def accept(self, frame, track, vehicle, box, score):
        if track < 0 or score < self.keep:
            return False
        x, y, r, b = vehicle
        left, t, u, v = box
        if r <= x or b <= y or u <= left or v <= t:
            return False
        cx, cy = ((left + u) / 2 - x) / (r - x), ((t + v) / 2 - y) / (b - y)
        width = (u - left) / (r - x)
        if not (0 <= cx <= 1 and 0 <= cy <= 1):
            return False
        if len(self.history) > 256:
            self.history = {
                k: h
                for k, h in self.history.items()
                if h and frame - h[-1][0] <= self.window
            }
        hits = [
            h for h in self.history.get(track, []) if 0 < frame - h[0] <= self.window
        ]
        if score >= self.start:
            hits.append((frame, cx, cy, width))
        self.history[track] = hits
        return (
            sum(
                abs(a - cx) <= 0.09 and abs(d - cy) <= 0.10 and 0.55 <= w / width <= 1.8
                for _, a, d, w in hits
            )
            >= 2
        )
