"""Tests for causal smoothing and proposal alignment."""

import unittest

from trafficvision.verification.temporal import apply


def proposal(track, score, box=(45, 70, 55, 80)):
    return {"car": track, "score": score, "box": box}


class TemporalTests(unittest.TestCase):
    def test_is_causal_and_uses_independent_track_history(self):
        vehicles = [(1, (0, 0, 100, 100)), (2, (0, 0, 100, 100))]
        frames = [
            (0, vehicles, [proposal(1, 0.9), proposal(2, 0.1)]),
            (1, vehicles, [proposal(2, 0.6), proposal(1, 0.4)]),
            (2, vehicles, [proposal(1, 0.0), proposal(2, 1.0)]),
        ]
        self.assertEqual(apply(frames), [True, False, False, True, False, True])
        self.assertEqual(apply(iter(frames[:2])), apply(frames)[:4])

    def test_normalizes_translation_and_scale_but_resets_for_jumps(self):
        frames = [
            (0, [(1, (0, 0, 100, 100))], [proposal(1, 0.9)]),
            (
                1,
                [(1, (100, 100, 300, 300))],
                [
                    proposal(1, 0.4, (190, 240, 210, 260)),
                ],
            ),
            (
                2,
                [(1, (100, 100, 300, 300))],
                [
                    proposal(1, 0.4, (120, 240, 140, 260)),
                ],
            ),
        ]
        self.assertEqual(apply(frames), [True, True, False])

    def test_resets_after_gap_and_on_ambiguous_proposals(self):
        vehicles = [(1, (0, 0, 100, 100))]
        frames = [
            (0, vehicles, [proposal(1, 0.9)]),
            (1, vehicles, []),
            (2, vehicles, [proposal(1, 0.4)]),
            (5, vehicles, [proposal(1, 0.4)]),
            (6, vehicles, [proposal(1, 0.9), proposal(1, 0.4)]),
            (7, vehicles, [proposal(1, 0.4)]),
        ]
        self.assertEqual(apply(frames), [True, True, False, True, False, False])

    def test_missing_vehicle_geometry_resets_history(self):
        vehicles = [(1, (0, 0, 100, 100))]
        frames = [
            (0, vehicles, [proposal(1, 0.9)]),
            (1, [], [proposal(1, 0.4)]),
            (2, vehicles, [proposal(1, 0.4)]),
        ]
        self.assertEqual(apply(frames), [True, False, False])
