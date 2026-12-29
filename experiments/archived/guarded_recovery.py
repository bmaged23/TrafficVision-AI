"""Offline small-box second opinion. V5 decisions are never removed."""

from collections import defaultdict
from math import dist
from trafficvision.verification.temporal import _relative_center


def rescue(frames, baseline, thresholds, radius=4):
    if len(thresholds) != 2 or not all(0 <= v <= 1 for v in thresholds):
        raise ValueError("two probability thresholds required")
    result = list(baseline)
    tracks = defaultdict(list)
    index = 0
    for frame, vehicles, boxes in frames:
        vehicles = dict(vehicles)
        for p in boxes:
            t = p["car"]
            width = p["box"][2] - p["box"][0]
            center = _relative_center(p["box"], vehicles.get(t))
            if center is not None and 8 <= width <= 25 and "small" in p:
                cutoff = thresholds[int(width >= 16)]
                tracks[t].append(
                    (frame, index, center, width, p["small"] >= cutoff, p["confidence"])
                )
            index += 1
    if index != len(result):
        raise ValueError("proposal count mismatch")
    for entries in tracks.values():
        for j, (f, i, c, w, hit, conf) in enumerate(entries):
            if result[i]:
                continue
            local = []
            for g, _, xy, size, strong, v4 in entries[
                max(0, j - radius) : j + radius + 1
            ]:
                if (
                    abs(g - f) <= radius
                    and dist(c, xy) <= 0.06
                    and 0.65 <= size / w <= 1.55
                ):
                    local.append((g, strong, v4))
            votes = {g for g, strong, _ in local if strong}
            # Require repeated independent frames and a credible V4 proposal.
            if (
                len(votes) >= 3
                and len(votes) * 2 >= len(local)
                and max(v for _, s, v in local if s) >= 0.4
            ):
                if hit or min(votes) < f < max(votes):
                    result[i] = True
    return result
