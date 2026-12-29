import random
import unittest
from trafficvision.verification.recovery import recover, recover_batches


def sample(scores):
    return [
        [i, [[1, [0, 0, 100, 100]]], [dict(car=1, score=s, box=[40, 70, 60, 80])]]
        for i, s in enumerate(scores)
    ]


class RecoveryTests(unittest.TestCase):
    def test_bridged_dip(self):
        self.assertTrue(all(recover(sample([0.6, 0.6, 0.6, 0.01, 0.6, 0.6]), 0.5)))

    def test_weak_track_stays_out(self):
        self.assertFalse(any(recover(sample([0.1] * 18), 0.5)))

    def test_no_cross_track_or_spatial_transfer(self):
        frames = sample([0.6, 0.6, 0.6, 0.01, 0.6, 0.6])
        frames[3][2][0]["box"] = [0, 5, 20, 15]
        self.assertFalse(recover(frames, 0.5)[3])
        frames[3][2][0]["car"] = 2
        self.assertFalse(recover(frames, 0.5)[3])

    def test_no_long_gap(self):
        frames = sample([0.6, 0.6, 0.6, 0.01, 0.6, 0.6])
        for frame in frames[4:]:
            frame[0] += 5
        self.assertFalse(recover(frames, 0.5)[3])

    def test_no_recursive_support(self):
        result = recover(sample([0.6] * 4 + [0.01] * 21 + [0.6] * 4), 0.5)
        self.assertFalse(result[14])

    def test_batch_boundaries_preserve_lookahead_and_causal_history(self):
        frames = sample([0.6] * 15 + [0.01, 0.01] + [0.6] * 19)
        recovered = recover(frames, 0.5)
        self.assertTrue(recovered[15])
        self.assertTrue(recovered[16])
        for batch_size in (1, 3, 8, 16, 50):
            with self.subTest(batch_size=batch_size):
                batches = list(recover_batches(frames, 0.5, batch_size=batch_size))
                per_frame = [row for batch in batches for row in batch]
                self.assertEqual(
                    per_frame, [(i, [keep]) for i, keep in enumerate(recovered)]
                )

    def test_batches_match_offline_with_gaps_duplicates_and_invalid_geometry(self):
        randomizer = random.Random(261)
        frames = []
        for i in range(260):
            if randomizer.random() < 0.08:
                continue
            vehicles = [
                (track, [0, 0, 100, 100])
                for track in range(4)
                if randomizer.random() > 0.1
            ]
            plates = []
            for track in range(4):
                for _ in range(randomizer.choice([0, 1, 1, 1, 2])):
                    x = randomizer.choice([40, 42, 44, 80])
                    plates.append(
                        dict(
                            car=track,
                            score=randomizer.random(),
                            box=[x, 70, x + randomizer.choice([0, 20, 30]), 80],
                        )
                    )
            frames.append((i, vehicles, plates))
        for radius in (1, 4, 8):
            with self.subTest(radius=radius):
                batches = list(recover_batches(frames, 0.3, radius=radius))
                per_frame = [row for batch in batches for row in batch]
                self.assertEqual([i for i, _ in per_frame], [i for i, _, _ in frames])
                self.assertEqual(
                    [keep for _, keeps in per_frame for keep in keeps],
                    recover(frames, 0.3, radius=radius),
                )
