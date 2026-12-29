# Plate detection V4

Vehicle mode keeps boxes from 8 pixels wide. OCR still starts at 25. Set both
thresholds to 25 for the old cutoff. The demo config retains the original
checkpoint. Use --sharpness-vote to weight OCR by focus and width. In
render_tracks.py, --bridge-frames 2 fills brief stable gaps for display only.
Neither experimental option is enabled by default.

## Development audit

Run from the project root with the local GPU environment activated.
Use a fresh output prefix for each run. Logs with OCR text stay in data/staged.

```bash
d=data/staged/v4/repeat
python scripts/annotate_traffic_video.py data/staged/video-demo/traffic-full.mp4 "$d.mp4" --config configs/video-demo.json --plate-model data/staged/plate-compare/run3-train/models/crop-n-from-ours.pt --seconds 60 --stride 6 --device 0 --no-video --tracks-out "$d.tracks" --plate-audit "$d.jsonl"
python scripts/plate_video_benchmark.py "$d.jsonl"
python scripts/plate_video_benchmark.py "$d.jsonl" --min-width 25
```

The two 300-frame samples used the round-one crop model at 0.2.
Each row compares accepted detections on the same recorded candidates.

| Clip | Width >=25 boxes / tracks | Width >=8 boxes / tracks |
|---|---|---|
| traffic-full.mp4 | 509 / 13 | 753 / 14 |
| video-test/clip-60s.webm | 113 / 4 | 148 / 5 |

Replaying a 25 px cutoff after selection can differ from filtering before
selection when candidates compete. Stride changes tracker behavior. Counts
include repeated observations and possible false positives.

## Independent review

Review the original frames 0, 6, ..., 1794 of each clip without model overlays.
Use a separate JSONL file per clip with zero-based frame numbers, anonymous
vehicle IDs stable across frames and full-resolution xyxy plate boxes. Include
reviewed empty frames. See scripts/plate_video_benchmark.py for the schema.
Pass --labels FILE for one-to-one IoU 0.5 scoring and visible-track recall.
Never use predicted boxes as reference labels. Keep both clips out of training.

## Training

experiments/m2/plate-v4 contains the private job. It needs the combined-v3
archive and round-one crop weights. It adds 5345 degraded training views to
26725 originals. It compares test AP after validation-based checkpoint selection.
No target-video labels are included. Require independent video review before
promoting a checkpoint. The first submission lacked access to its inputs and
produced no weights.

## Optional false positive suppression

Use --confirm-plates in vehicle mode. Two boxes scoring at least 0.60
in the last second must agree on position and width relative to the same
vehicle. A confirmed detection still needs a current score of 0.30.
The gate runs before OCR. Existing OCR votes can persist on a track.

Tuned on a 300-frame replay of the original demo. Accepted 682 of 856
V4 boxes across 6 of 19 tracks. This is a conservative development setting.
It can miss fleeting plates and still accept persistent false alarms.
Evaluate on independent labeled footage before enabling by default.
