import unittest
from datasets.hard_negative_mining.open_images import audit, PLATE
from datasets.hard_negative_mining.candidates import route


class TestMining(unittest.TestCase):
    def test_explicit_absence(self):
        rows = [(k, "verification", "/m/0k4j", "1") for k in "abcde"]
        rows.extend(
            [
                ("a", "verification", PLATE, "0"),
                ("a", "verification", PLATE, "0"),
                ("b", "machine", PLATE, "0"),
                ("c", "verification", PLATE, "0"),
                ("c", "verification", PLATE, "1"),
                ("d", "verification", "/m/050gv4", "0"),
                ("z", "verification", PLATE, "0"),
            ]
        )
        ids, stats = audit(rows)
        self.assertEqual(ids, ["a"])
        self.assertEqual(stats["conflicts"], 1)

    def test_disagreement_is_not_ground_truth(self):
        hit = ([0, 0, 9, 3], 0.8)
        self.assertEqual(route("abc", hit, []), "hard_review")
        self.assertEqual(route("abc", hit, [hit]), "conflict")
        self.assertEqual(route("abc", None, [hit]), "conflict")
        self.assertEqual(route("abc", None, []), "quiet_candidate")

    def test_montreal_is_unlabelled(self):
        for other in ([], [1]):
            self.assertEqual(route("montreal-90", None, other), "unlabelled")
            self.assertEqual(route("montreal-90", True, other), "video_review")
