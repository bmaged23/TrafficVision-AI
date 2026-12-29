from pathlib import Path
import tempfile
import unittest

import torch
from PIL import Image

from training.plate_verification.train import read_manifest
from trafficvision.verification.model import Crops, IMAGE_SIZE, build_model


class VerifierTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "reviewed.csv"
        self.rows = [
            "0.png,plate,train-source,train",
            "1.png,nonplate,train-source,train",
            "2.png,plate,val-source,val",
            "3.png,nonplate,val-source,val",
        ]
        for index in range(len(self.rows)):
            Image.new("RGB", (16, 8), (index * 50, 0, 0)).save(
                self.root / f"{index}.png"
            )

    def read_rows(self):
        self.manifest.write_text("file,label,group,split\n" + "\n".join(self.rows))
        return read_manifest(self.manifest)

    def test_synthetic_forward(self):
        samples = self.read_rows()
        crop, label = Crops(samples["train"])[0]
        self.assertEqual(crop.shape, (3, *IMAGE_SIZE))
        self.assertEqual(label, 1)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.inference_mode():
            logits = build_model().eval()(crop.unsqueeze(0))
        self.assertEqual(logits.shape, (1, 2))
        self.assertTrue(torch.isfinite(logits).all())

    def test_group_leakage(self):
        self.rows[2] = "2.png,plate,train-source,val"
        with self.assertRaisesRegex(ValueError, "group leakage"):
            self.read_rows()

    def test_hash_leakage(self):
        (self.root / "2.png").write_bytes((self.root / "0.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "hash leakage"):
            self.read_rows()

    def test_missing_class(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "val must contain both"):
            self.read_rows()


if __name__ == "__main__":
    unittest.main()
