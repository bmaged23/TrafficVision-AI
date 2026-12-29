"""Python interface for isolated V5 video jobs."""

import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from trafficvision.paths import ROOT


def annotate_video(
    source: str | Path,
    destination: str | Path,
    *,
    device: str | None = None,
    seconds: float | None = None,
    log_csv: str | Path | None = None,
) -> Path:
    """Run one video in its own process. Return the completed MP4 path."""
    source = Path(source).resolve(strict=True)
    video = Path(destination).resolve()
    log = Path(log_csv).resolve() if log_csv is not None else None
    if not source.is_file() or video.suffix.lower() != ".mp4":
        raise ValueError("Expected an input file and MP4 destination")
    if log is not None and log.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV log destination")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be finite and positive")
    for path in [video] if log is None else [video, log]:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=video.parent) as tmp:
        result = Path(tmp) / "render.mp4"
        cmd = [
            sys.executable,
            "-m",
            "trafficvision.cli.annotate",
            str(source),
            str(result),
        ]
        if device is not None:
            cmd.extend(["--device", device])
        if seconds is not None:
            cmd.extend(["--seconds", str(seconds)])
        if log is not None:
            cmd.extend(["--log-csv", str(log)])
        subprocess.run(cmd, check=True, cwd=ROOT)
        if not result.stat().st_size:
            raise RuntimeError("Empty video output")
        video.hardlink_to(result)
    return video
