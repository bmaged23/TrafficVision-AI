"""Opt-in temporal smoothing for scored V5 plate proposals."""

from collections import Counter
from math import hypot


def apply(frames, *, threshold=0.5, history_weight=0.55, max_gap=2, max_jump=0.15):
    """Return one keep decision per proposal in chronological frame order.

    Each frame supplies its index, tracked vehicle boxes, and scored proposals.
    History expires after max_gap frames or when plate centers move more than
    max_jump in vehicle-relative coordinates. Missing vehicle geometry and
    multiple proposals for one vehicle in a frame fall back to the raw score.
    """
    if not 0 <= history_weight < 1:
        raise ValueError("history_weight must be in [0, 1)")
    if max_gap < 1 or max_jump < 0:
        raise ValueError("max_gap must be positive and max_jump nonnegative")

    kept = []
    history = {}
    last_frame = None
    for frame, vehicles, proposals in frames:
        if last_frame is not None and frame <= last_frame:
            raise ValueError("frames must be in strictly increasing order")
        last_frame = frame
        vehicles = dict(vehicles)
        counts = Counter(proposal["car"] for proposal in proposals)
        history = {
            track: state
            for track, state in history.items()
            if frame - state[0] <= max_gap
        }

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
                    if hypot(center[0] - prev_x, center[1] - prev_y) <= max_jump:
                        score = (
                            history_weight * prev_score + (1 - history_weight) * score
                        )
                history[track] = (frame, center, score)
            kept.append(score >= threshold)

    return kept


def _relative_center(plate, vehicle):
    if vehicle is None:
        return None
    left, top, right, bottom = vehicle
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = plate
    return ((x1 + x2) / 2 - left) / width, ((y1 + y2) / 2 - top) / height
