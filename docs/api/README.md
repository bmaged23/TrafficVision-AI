# Video inference API

Call from the repository root using the [inference environment](../docker/README.md). Each call launches a fresh process. Tracker IDs and OCR votes stay local to one input and each call pays the model startup cost.

```python
from trafficvision.api import annotate_video

path = annotate_video(
    "traffic.mp4", "out/annotated.mp4",
    device="cuda:0", seconds=30, log_csv="out/plates.csv",
)
print(path)
```

Omit `seconds` for the whole clip. Omit `log_csv` to avoid writing plate text separately. Use fresh destinations on a filesystem that supports hard links. The wrapper rejects existing files and propagates worker errors as `subprocess.CalledProcessError`. A failed job may leave a partial CSV. It returns an absolute MP4 path. There is no network listener.

## Command line

```bash
python scripts/annotate_traffic_v5.py traffic.mp4 out/annotated.mp4 --device cuda:0 --log-csv out/plates.csv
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
