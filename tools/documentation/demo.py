"""Reproduce the official V1 showcase from the annotated V5 master."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

# Seconds in the 4K master, in the original V1 playback order.
STARTS = (307, 480, 5, 149, 95, 383, 458, 244, 187)


def render(video: Path, output: Path):
    def run(*args):
        subprocess.run(
            ["ffmpeg", "-nostdin", "-n", "-loglevel", "error", *args], check=True
        )

    with TemporaryDirectory() as work:
        parts = []
        for i, start in enumerate(STARTS):
            minute, offset = divmod(start, 60)
            frame = round(minute * 3596.4) + round(offset * 60000 / 1001)
            part = Path(work) / f"part{i}.mp4"
            run(
                "-threads",
                "4",
                "-ss",
                str(frame * 1001 / 60000),
                "-i",
                video,
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                "scale=1920:1080:flags=lanczos,fps=60,setsar=1",
                "-frames:v",
                "1200",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "4",
                part,
            )
            parts.append(f"file {part.name}")
        listing = Path(work) / "parts.txt"
        listing.write_text("\n".join(parts) + "\n")
        run(
            "-f",
            "concat",
            "-i",
            listing,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            output,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.video, args.output)
