"""Small offline checks for the research entry points."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from training.ocr import blend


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
        for name in ("vehicles", "ocr", "plate_detector"):
            subprocess.run(
                [
                    sys.executable,
                    str(
                        Path(__file__).resolve().parents[1]
                        / "training"
                        / (name + ".py")
                    ),
                    "--help",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
