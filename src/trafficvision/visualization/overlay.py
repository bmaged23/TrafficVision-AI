"""Drawing and per-vehicle plate voting shared by the video scripts (OpenCV only, no models)."""

from collections import Counter, defaultdict
import cv2


def box(draw, xy, color, label):
    x1, y1, x2, y2 = map(int, xy)
    cv2.rectangle(draw, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        draw,
        label,
        (max(0, x1), max(17, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_frame(frame, vehicles, plates, total=None):
    """vehicles: dicts with xy, label, num (display number or None) and text; plates: dicts with box.
    The panel (scaled to the frame width) shows the running vehicle count and each vehicle's plate text."""
    h, w = frame.shape[:2]
    shown = []
    for v in vehicles:
        tag = (
            v["label"]
            + (f" #{v['num']}" if v.get("num") else "")
            + (f" {v['text']}" if v.get("text") else "")
        )
        box(frame, v["xy"], (60, 210, 60), tag)
        if v.get("text") and v.get("num"):
            shown.append(f"#{v['num']} {v['text']}")
    for p in plates:
        box(frame, p["box"], (0, 200, 255), "plate")
    lines = (
        ([f"VEHICLES: {total}"] if total is not None else [])
        + ["PLATE OCR"]
        + shown[:6]
    )
    if not shown:
        lines.append("No plate read yet")
    ks = w / 960
    panel_w = min(w, max(int(220 * ks), int(w * 0.31)))
    panel_h = min(h, int((30 + 26 * len(lines)) * ks))
    panel = frame[: panel_h + 1, w - panel_w :]
    if panel.size:
        background = panel.copy()
        background[:] = (20, 20, 20)
        cv2.addWeighted(background, 0.75, panel, 0.25, 0, panel)
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (w - panel_w + int(10 * ks), int((25 + i * 26) * ks)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58 * ks,
            (255, 255, 255),
            max(2, round(2 * ks)),
            cv2.LINE_AA,
        )


class CarPlates:
    """Collect every plate reading of each vehicle and vote on its text.
    A vehicle keeps one plate, so all its readings count; bigger (clearer) plate crops get more weight."""

    def __init__(self, min_reads):
        self.min_reads = min_reads
        self.hist = defaultdict(list)
        self.cache = {}

    def add(self, car, text, width):
        if text:
            self.hist[car].append((text, width))
            self.cache.pop(car, None)

    def text(self, car):
        if car in self.cache:
            return self.cache[car]
        h = self.hist.get(car, [])
        out = ""
        if len(h) >= self.min_reads:
            lw = Counter()
            for t, w in h:
                lw[len(t)] += w
            L = lw.most_common(1)[0][0]
            same = [(t, w) for t, w in h if len(t) == L]
            chars = []
            for i in range(L):
                c = Counter()
                for t, w in same:
                    c[t[i]] += w
                chars.append(c.most_common(1)[0][0])
            out = "".join(chars)
            if not (4 <= len(out) <= 8) or "_" in out:
                out = ""  # not plate-like: show nothing rather than junk
        self.cache[car] = out
        return out


class DisplayNumbers:
    """Number vehicles 1, 2, 3... in order of appearance, once a track has been seen in min_frames frames,
    so short false boxes never use up a number."""

    def __init__(self, min_frames=5):
        self.min_frames = min_frames
        self.seen = Counter()
        self.num = {}

    def update(self, track_ids):
        for t in track_ids:
            self.seen[t] += 1
            if t not in self.num and self.seen[t] >= self.min_frames:
                self.num[t] = len(self.num) + 1

    def get(self, t):
        return self.num.get(t)

    @property
    def total(self):
        return len(self.num)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
