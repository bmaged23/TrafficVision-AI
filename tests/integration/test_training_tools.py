"""Small offline checks for the research entry points."""

import subprocess
import sys
import unittest


import numpy as np

from training.plate_recognition.workflow import blend


class TrainingTests(unittest.TestCase):
    def test_blend(self):
        base = np.array([1.0], dtype=np.float32)
        result = blend([base], [np.zeros_like(base)])
        np.testing.assert_allclose(result[0], [0.3])
        self.assertEqual(result[0].dtype, base.dtype)

    def test_no_broadcasting(self):
        with self.assertRaises(ValueError):
            blend([np.ones(1)], [np.ones(2)])

    def test_help(self):
        for module in (
            "vehicle_detection.workflow",
            "plate_recognition.workflow",
            "plate_detection.train",
            "plate_verification.train",
        ):
            subprocess.run(
                [sys.executable, "-m", f"training.{module}", "--help"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
