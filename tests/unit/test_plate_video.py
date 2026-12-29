import unittest
from types import SimpleNamespace
from trafficvision.detection.selection import select_plate
from evaluation.benchmarks.video import evaluate


class PlateTest(unittest.TestCase):
    def test_select(self):
        a = SimpleNamespace(
            plate_min_aspect=1,
            plate_max_aspect=6,
            plate_min_height_frac=0.35,
            plate_min_width=8,
            ocr_min_width=25,
        )
        boxes = [[5, 5, 30, 15], [10, 55, 17, 58], [20, 60, 35, 65], [20, 60, 45, 70]]
        best, rows = select_plate(
            [0, 0, 100, 100], list(zip(boxes, [0.99, 0.98, 0.85, 0.7])), a
        )
        self.assertEqual(best[0], boxes[2])
        self.assertEqual(
            [r["reason"] for r in rows],
            ["position", "too_small", "detection_only", "runner_up"],
        )
        self.assertEqual(
            select_plate([0, 0, 100, 100], [(boxes[-1], 0.5)], a)[1][0]["reason"],
            "ocr_eligible",
        )

    def test_score(self):
        box = [1, 10, 20, 16]
        rows = [
            dict(
                frame=0,
                vehicle=[0, 0, 40, 40],
                track=i,
                candidates=[dict(box=box, score=0.8, reason="detection_only")],
            )
            for i in [1, 2]
        ]
        labels = [dict(frame=i, plates=[dict(id="A", box=box)]) for i in [0, 1]]
        m = evaluate(rows, labels)["reviewed"]
        self.assertEqual(
            (m["precision"], m["recall"], m["track_recall"]), (0.5, 0.5, 1)
        )
        self.assertEqual(evaluate(rows, labels, 25)["reviewed"]["fn"], 2)

    def test_bridge(self):
        from evaluation.reports.tracks import bridge_boxes

        frames = {
            i: dict(
                v=[[7, 0, 0, 100, 100]],
                p=[] if i == 1 else [[7, 10 + i, 20, 40 + i, 30, 0.9, ""]],
            )
            for i in range(3)
        }
        self.assertEqual(bridge_boxes(frames)[1][0]["box"], [11, 20, 41, 30])
        self.assertFalse(frames[1]["p"])
        frames[1]["v"] = []
        self.assertFalse(bridge_boxes(frames))

    def test_confirmation(self):
        from trafficvision.detection.selection import PlateConfirmation

        gate = PlateConfirmation(30)

        def accept(frame, score, track=1, box=(40, 65, 60, 74)):
            return gate.accept(frame, track, (0, 0, 100, 100), box, score)

        self.assertFalse(accept(0, 0.8))
        self.assertFalse(accept(1, 0.57))
        self.assertTrue(accept(2, 0.8))
        self.assertTrue(accept(3, 0.45))
        self.assertFalse(accept(4, 0.45, 2))
        self.assertFalse(accept(5, 0.9, box=(5, 65, 25, 74)))
        self.assertFalse(accept(40, 0.8))
