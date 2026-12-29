# Video inference API

Call from the repository root using the [inference environment](../docker/README.md). Each call launches a fresh process. Tracker IDs and OCR votes stay local to one input and each call pays the model startup cost.

```python
from trafficvision.api import annotate_video

path = annotate_video(
    "traffic.mp4",
    "out/annotated.mp4",
    device="cuda:0",
    seconds=30,
    log_csv="out/plates.csv",
)
print(path)
```

Omit `seconds` for the whole clip. Omit `log_csv` to avoid writing plate text separately. Use fresh destinations on a filesystem that supports hard links. The wrapper rejects existing files and propagates worker errors as `subprocess.CalledProcessError`. A failed job may leave a partial CSV. It returns an absolute MP4 path. There is no network listener.

## Command line

```bash
python -m trafficvision.cli.annotate traffic.mp4 out/annotated.mp4 --device cuda:0 --log-csv out/plates.csv
```

The underlying CLI can overwrite outputs. Use trusted video inputs with even dimensions and a constant frame rate. The encoder writes silent H.264. Process independent shots separately to reset tracking at cuts.

## CSV contract

| Fields | Meaning |
| --- | --- |
| frame, track | Zero-based frame index and tracker ID scoped to the job |
| x1, y1, x2, y2 | Plate corners in source pixels |
| detector, verifier | Proposal and verification scores |
| text, voted | Crop reading and accumulated track reading, possibly empty |

A vehicle without an accepted plate has no row for that frame. Restrict access to videos and logs, and treat strings as untrusted text when importing into a spreadsheet.

## Run Python inside the image

The image contains the Python wrapper, worker, dependencies and model files. Override the normal CLI entry point to run a Python program. The example uses Linux or WSL with `input/clip.mp4` and a writable `output` directory.

```bash
mkdir -p output
docker run --rm -i --gpus all --network none \
  --user "$(id -u):$(id -g)" --entrypoint python \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  bmaged23/trafficvision:v5 - <<'PY'
from trafficvision.api import annotate_video

result = annotate_video("/input/clip.mp4", "/output/example.mp4",
                        seconds=10, device="cuda:0", log_csv="/output/example.csv")
print(result)
PY
```

The printed path is inside the container. On the host the same file is `output/example.mp4`.

## Function contract

```text
annotate_video(source, destination, *, device=None, seconds=None, log_csv=None)
```

| Argument | Accepted value | Behavior |
| --- | --- | --- |
| `source` | String or Path | Existing local file, resolved before the worker starts |
| `destination` | String or Path ending in `.mp4` | Must be new. Parent directories are created automatically. |
| `device` | String or None | Passed through to the worker. Use `cuda:0` for the packaged GPU setup. |
| `seconds` | Positive finite number or None | Process a prefix, or all available frames if omitted |
| `log_csv` | String or Path ending in `.csv`, or None | Optional new file. Identifiers and recognized text may be sensitive. |

The keyword-only options are deliberately small. Use the [CLI model flags](../configuration/README.md#command-options) to compare checkpoints. The wrapper blocks until the worker exits. A successful call returns a `pathlib.Path`. There is no HTTP server to start.

## Reading the CSV

An illustrative observation from a synthetic track looks like this.

```csv
frame,track,x1,y1,x2,y2,detector,verifier,text,voted
12,7,320,214,348,226,0.82,0.94,ABC123,
13,7,321,214,350,226,0.81,0.93,ABC123,
14,7,322,214,352,226,0.85,0.96,ABC128,ABC123
```

The first two reads have no vote yet. At frame 14, the widths supporting the last character `3` sum to 57 px versus 30 px for `8`. The vote can change later. Count unique track IDs within a single clip for tracks with accepted plates. Counting rows measures observations, which can include hundreds of repeats.

## Multiple clips and errors

```python
from pathlib import Path
from subprocess import CalledProcessError
from trafficvision.api import annotate_video

for clip in sorted(Path("input").glob("*.mp4")):
    try:
        result = annotate_video(
            clip,
            Path("output") / clip.name,
            device="cuda:0",
            log_csv=Path("output") / f"{clip.stem}.csv",
        )
    except (OSError, ValueError, CalledProcessError, RuntimeError) as error:
        print(clip.name, "failed", error)
    else:
        print("Saved", result)
```

| Error | Next check |
| --- | --- |
| `FileNotFoundError` | Verify the input path in the current environment, especially container mounts. |
| `ValueError` | Check file types, extensions and duration. |
| `FileExistsError` | Choose new output paths. A previous run may have left a partial CSV. |
| `CalledProcessError` | Inspect worker stderr for missing assets, decode failures, CUDA errors or FFmpeg errors. |
| `RuntimeError` or filesystem error | Verify nonempty encoder output, free space and hard-link support on the destination volume. |

[Implementation](../../src/trafficvision/api.py) · [Container setup](../docker/README.md) · [Configuration](../configuration/README.md)
