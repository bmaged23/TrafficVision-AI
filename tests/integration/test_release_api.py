from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from trafficvision.api import annotate_video


class VideoAPITest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "video in.mp4"
        self.source.write_bytes(b"input")
        self.output = self.root / "output.mp4"

    @patch("trafficvision.api.subprocess.run")
    def test_isolated_job(self, run):
        def fake(args, **kw):
            self.assertTrue(kw["check"])
            self.assertEqual(args[3], str(self.source))
            Path(args[4]).write_bytes(b"render")
            Path(args[-1]).write_text("frame,track")

        run.side_effect = fake
        result = annotate_video(
            self.source,
            self.output,
            seconds=3,
            device="cpu",
            log_csv=self.root / "log.csv",
        )
        self.assertEqual(result.read_bytes(), b"render")
        self.assertEqual((self.root / "log.csv").read_text(), "frame,track")

    def test_rejects_bad_requests(self):
        with self.assertRaises(FileExistsError):
            annotate_video(self.source, self.source)
        with self.assertRaises(ValueError):
            annotate_video(self.source, self.output, seconds=float("nan"))

    @patch("trafficvision.api.subprocess.run", side_effect=RuntimeError)
    def test_failure_leaves_no_video(self, run):
        with self.assertRaises(RuntimeError):
            annotate_video(self.source, self.output)
        self.assertFalse(self.output.exists())
