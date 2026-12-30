# Evaluation and model selection

**[Read the model comparisons and selection decisions](../docs/evaluation/README.md#model-selection)** · [Training recipes](../docs/fine-tuning/README.md)

Start with the [recorded results and protocols](../docs/evaluation/README.md). Run modules from the repository root in the [development environment](../README.md#develop-and-reproduce).

| Question | Code |
| --- | --- |
| Which vehicles were missed? | [COCO scoring](../training/vehicle_detection/workflow.py) |
| How well are plate boxes localized? | [Detection metrics](metrics/plate_detection.py) and [video benchmark](benchmarks/video.py) |
| What did the verifier reject? | [Calibration](benchmarks/calibrate.py) and [fixed proposal replay](comparisons/ablation.py) |
| Does recovery reduce flicker? | [Window benchmark](benchmarks/windows.py) and [recovery scoring](benchmarks/recovery.py) |
| Was the whole plate read correctly? | [Exact OCR](../training/plate_recognition/workflow.py) and [pilot metrics](metrics/ocr.py) |

Use `python -m evaluation.benchmarks.video --help` for the standalone video scorer. The historical comparison and [report generators](reports/) require the original local crops, saved scores and split manifests. Keep those files outside version control.
