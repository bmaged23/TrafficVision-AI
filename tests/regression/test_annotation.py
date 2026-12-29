"""Regression tests for ordered V5 OCR, frame prefetch and rendering."""

import io
from contextlib import closing
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from trafficvision.pipeline import video as annotation
from trafficvision.recognition.ocr import PlateOCR


class BatchTests(unittest.TestCase):
    def test_batch_uses_same_padded_input_and_preserves_invalid_positions(self):
        reader = PlateOCR.__new__(PlateOCR)
        reader.padding = 0.05
        reader.ocr = object()
        reader.full = object()
        reader.alt = object()
        reader.cfg = SimpleNamespace(
            img_height=8,
            img_width=16,
            image_color_mode="rgb",
            keep_aspect_ratio=True,
            interpolation="linear",
            padding_color=114,
        )
        seen = []

        def fake_read(model, batch):
            seen.append((model, batch.copy()))
            return [str(int(crop.sum())) for crop in batch]

        reader._read_batch = fake_read
        a = Image.fromarray(np.arange(1950, dtype=np.uint8).reshape(25, 26, 3))
        b = a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        valid = [(a, [0.1, 2.25, 9.2, 13.6]), (b, [16.0, 18.1, 25.9, 24.7])]
        singles = [reader.read_box(*pair) for pair in valid]
        expected_primary = np.concatenate((seen[0][1], seen[2][1]))
        self.assertEqual(seen[0][1].shape, (1, 8, 16, 3))
        seen.clear()
        actual = reader.read_boxes([valid[0], (a, [3, 2, 3, 2]), valid[1]])

        self.assertEqual(actual, [singles[0], None, singles[1]])
        self.assertEqual([model for model, _ in seen], [reader.full, reader.alt])
        for _, batch in seen:
            np.testing.assert_array_equal(batch, expected_primary)

    def test_ocr_only_reads_accepted_wide_boxes_in_frame_order(self):
        images = [np.full((12, 40, 3), [5, 6, color], np.uint8) for color in (7, 9)]
        configurations = [
            ([32, 30, 20], [True, False, True]),
            ([33], [True]),
        ]
        pending, decisions, requests = {}, [], []
        for index, (widths, keep) in enumerate(configurations):
            plates = [{"box": [0, 0, width, 8], "text": ""} for width in widths]
            pending[index] = (images[index], [], plates)
            decisions.append((index, keep))

        def read_boxes(crops):
            requests.extend((image.getpixel((0, 0)), box[2]) for image, box in crops)
            return [("CARONE", None), ("CARTWO", None)]

        frames = annotation.read_accepted(
            decisions,
            pending,
            SimpleNamespace(read_boxes=read_boxes),
            min_width=25,
        )
        self.assertEqual(requests, [((7, 6, 5), 32), ((9, 6, 5), 33)])
        self.assertEqual(
            [[p["text"] for p in f[3]] for f in frames], [["CARONE", ""], ["CARTWO"]]
        )
        self.assertFalse(pending)

    def test_prefetch_preserves_order_and_handles_early_close(self):
        stream = iter(range(8))
        cap = SimpleNamespace(read=lambda: (True, next(stream)))
        with closing(annotation.prefetch_frames(cap, 8, depth=2)) as frames:
            self.assertEqual(list(frames), list(enumerate(range(8))))
        cap = SimpleNamespace(read=lambda: (True, "frame"))
        with closing(annotation.prefetch_frames(cap, 100, depth=1)) as frames:
            self.assertEqual(next(frames), (0, "frame"))

    def test_background_rendering_does_not_use_future_ocr_votes(self):
        batches = []
        seen = []
        for i in range(3):
            cars = [{"id": 5, "xy": [1, 2, 3, 4], "label": "car"}]
            plates = [{"box": [1, 2, 30, 4], "car": 5, "text": "ABC9"}]
            batches.append([(i, np.full((2, 2), i, np.uint8), cars, plates)])
        video = io.BytesIO()
        with patch.object(
            annotation,
            "draw_frame",
            side_effect=lambda f, cars, *_: seen.append(
                (int(f[0, 0]), cars[0]["text"]),
            ),
        ):
            annotation.render_frames(batches, video, None, min_reads=3, limit=3)
        self.assertEqual(seen, [(0, ""), (1, ""), (2, "ABC9")])
        self.assertEqual(video.getvalue(), bytes([0] * 4 + [1] * 4 + [2] * 4))
