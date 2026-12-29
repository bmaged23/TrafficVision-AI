# Entry points

| Purpose | Command or source |
| --- | --- |
| V5 inference | [annotate_traffic_v5.py](annotate_traffic_v5.py) |
| Vehicle detection and tracking shared with the beta pipeline | [annotate_traffic_video.py](annotate_traffic_video.py) |
| Asset verification, staging and restoration | [release/v5_artifacts.py](release/v5_artifacts.py) |
| Showcase cut | [release/demo.py](release/demo.py) |
| Regenerate the animated SVG cards | [release/figures.py](release/figures.py) |
| Train and calibrate | [Training guide](../docs/fine-tuning/README.md) |
| Score experiments | [Evaluation guide](../docs/evaluation/README.md) |

Keep the original research filenames for reproducible imports and notebook references. The `v6_*` experiments are outside the frozen path. Dataset preparation, mining, audits and ablations are development tools. They are excluded from the runtime image. Avoid running discovery scripts as a batch because several create or update local datasets.
