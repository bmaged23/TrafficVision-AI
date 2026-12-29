"""Regression checks for the frozen manifests and pinned dataset stager."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from datasets.preparation import (
    bdd as prepare_bdd_validation,
    validate as validate_detector_manifests,
)


class DetectorDataTests(unittest.TestCase):
    def test_committed_manifests(self):
        validate_detector_manifests.main()

    def test_stages_matching_image_and_coco_box(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            image = BytesIO()
            Image.new("RGB", (100, 50)).save(image, "JPEG")
            jpeg = image.getvalue()
            path = "data/00000000-00000000.jpg"
            sample = {
                "filepath": path,
                "metadata": {"width": 100, "height": 50, "size_bytes": len(jpeg)},
                "detections": {
                    "detections": [
                        {"label": "car", "bounding_box": [0.25, 0.25, 0.5, 0.5]},
                        {"label": "pedestrian", "bounding_box": [0.25, 0.25, 0.5, 0.5]},
                    ]
                },
            }
            index = json.dumps({"samples": [sample]}).encode()
            manifest = {
                "source_index_sha256": hashlib.sha256(index).hexdigest(),
                "revision": "fixture",
            }
            inputs = (
                {"coco_model_class_ids": {"car": 2}},
                manifest,
                [path],
                "https://example.test",
            )
            payloads = [index, jpeg]
            with patch.object(
                prepare_bdd_validation, "read_inputs", return_value=inputs
            ):
                with patch.object(
                    prepare_bdd_validation, "download", side_effect=payloads
                ):
                    prepare_bdd_validation.prepare(output, output, None, 1)
            labels = json.loads((output / "annotations.json").read_text())
            self.assertEqual(len(labels["images"]), 1)
            self.assertEqual(labels["annotations"][0]["bbox"], [25, 12.5, 50, 25])
            self.assertEqual(labels["annotations"][0]["category_id"], 2)
            self.assertEqual(len(labels["annotations"]), 1)
            self.assertEqual((output / "images" / Path(path).name).read_bytes(), jpeg)


if __name__ == "__main__":
    unittest.main()
