"""Optional offline recovery of weak V4 proposals with nearby plate evidence."""

from collections import Counter, defaultdict
from itertools import islice
from math import dist, hypot
from trafficvision.verification.temporal import _relative_center, apply


def recover(frames, threshold, radius=8):
    """Use only original accepted anchors. Never propagate recovered decisions."""
    if radius < 1:
        raise ValueError("radius must be positive")
    frames = list(frames)
    original = apply(frames, threshold=threshold)
    return _recover_window(frames, original, threshold, radius)


def _recover_window(frames, original, threshold, radius):
    result = original.copy()
    groups = defaultdict(list)
    epoch = Counter()
    idx = 0
    for frame, vehicles, boxes in frames:
        vehicles = dict(vehicles)
        counts = Counter(p["car"] for p in boxes)
        for p in boxes:
            t = p["car"]
            c = _relative_center(p["box"], vehicles.get(t))
            w = p["box"][2] - p["box"][0]
            if c is None or counts[t] != 1 or w <= 0:
                epoch[t] += 1
            else:
                groups[t, epoch[t]].append((idx, frame, c, w, p["score"]))
            idx += 1
    for rows in groups.values():
        for j, (index, f, center, width, score) in enumerate(rows):
            if original[index]:
                continue
            anchors = []
            for step in (-1, 1):
                prev = f
                k = j + step
                while 0 <= k < len(rows):
                    i, g, xy, w, s = rows[k]
                    if (
                        abs(g - f) > radius
                        or abs(g - prev) > 2
                        or dist(center, xy) > 0.065
                        or not 0.6 <= w / width <= 1.65
                    ):
                        break
                    if original[i] and s >= threshold:
                        anchors.append((g - f, s))
                    prev = g
                    k += step
            before = any(delta < 0 for delta, _ in anchors)
            after = any(delta > 0 for delta, _ in anchors)
            if before and after and len(anchors) >= 3:
                result[index] = True
            elif (
                width <= 60
                and score >= threshold * 0.35
                and len(anchors) >= 4
                and max(s for _, s in anchors) >= threshold * 2
            ):
                result[index] = True
    return result


def _causal_decisions(frames, threshold):
    """Carry the frozen temporal filter's scores across recovery windows."""
    history = {}
    last_frame = None
    for frame, vehicles, proposals in frames:
        if last_frame is not None and frame <= last_frame:
            raise ValueError("frames must be in strictly increasing order")
        last_frame = frame
        vehicles = dict(vehicles)
        counts = Counter(proposal["car"] for proposal in proposals)
        history = {
            track: state for track, state in history.items() if frame - state[0] <= 2
        }
        decisions = []
        for proposal in proposals:
            track = proposal["car"]
            score = proposal["score"]
            center = _relative_center(proposal["box"], vehicles.get(track))
            if center is None or counts[track] > 1:
                history.pop(track, None)
            else:
                previous = history.get(track)
                if previous is not None:
                    _, (prev_x, prev_y), prev_score = previous
                    if hypot(center[0] - prev_x, center[1] - prev_y) <= 0.15:
                        score = 0.55 * prev_score + (1 - 0.55) * score
                history[track] = (frame, center, score)
            decisions.append(score >= threshold)
        yield (frame, vehicles, proposals), decisions


def recover_batches(frames, threshold, batch_size=16, radius=8):
    """Yield batches of (frame index, keep decisions), using bounded lookahead.

    Keep causal scores across batches. The recovery pass only needs radius
    frames of metadata on each side because its anchor checks are local.
    """
    if batch_size < 1 or radius < 1:
        raise ValueError("batch_size and radius must be positive")
    scored = _causal_decisions(frames, threshold)
    history = []
    pending = list(islice(scored, batch_size + radius))
    while pending:
        window = history + pending
        original = [decision for _, decisions in window for decision in decisions]
        decisions = iter(
            _recover_window([frame for frame, _ in window], original, threshold, radius)
        )
        for _, past in history:
            for _ in past:
                next(decisions)
        batch = pending[:batch_size]
        yield [
            (frame, list(islice(decisions, len(bits)))) for (frame, _, _), bits in batch
        ]
        history = (history + batch)[-radius:]
        pending = pending[batch_size:] + list(islice(scored, batch_size))
