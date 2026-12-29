# Official showcase · V1

[Watch the original V1 edit on Kaggle](https://www.kaggle.com/code/bolamaged/trafficvision-v5-three-minute-highlights/output?scriptVersionId=389968891) with project access.

V1 is the edit of the V5 inference run. Nine continuous 20-second excerpts play in highlight order. The original overlays are preserved. The silent H.264 video runs for 180 seconds at 1920 × 1080 and 60 fps. This curated selection is not an accuracy benchmark.

| Demo start | Source interval |
| --- | --- |
| 00:00 | 05:07–05:27 |
| 00:20 | 08:00–08:20 |
| 00:40 | 00:05–00:25 |
| 01:00 | 02:29–02:49 |
| 01:20 | 01:35–01:55 |
| 01:40 | 06:23–06:43 |
| 02:00 | 07:38–07:58 |
| 02:20 | 04:04–04:24 |
| 02:40 | 03:07–03:27 |

## Source footage

[Ten-minute 4K run](https://www.kaggle.com/code/bolamaged/trafficvision-v5-4k-ten-minutes-dual-t4/output?scriptVersionId=389659160) · [600-frame review](https://www.kaggle.com/code/bolamaged/trafficvision-v5-600-second-review/output) · [Full HD loop](https://www.kaggle.com/code/bolamaged/trafficvision-v1-full-hd-loop/output)

The README uses an animated AVIF at 1920 × 1080 and 30 fps. It follows the original cut order and plays at normal speed. Open the MP4 for 60 fps, seeking and playback controls. The public demo is included in this repository. The source footage stays on Kaggle.

## Recreate the edit

Run with FFmpeg and the authorized annotated 4K master.

```bash
python tools/documentation/demo.py TrafficVision-V5-4K-10min.mp4 TrafficVision-V5-Highlights-3min.mp4
```

The master contains visible plates and OCR readings. Keep the master private and review footage rights before redistributing any excerpt.
