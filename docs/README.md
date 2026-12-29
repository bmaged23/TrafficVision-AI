# TrafficVision documentation

| Goal | Start here |
| --- | --- |
| Run a local file or integrate Python | [API](api/README.md) |
| Package the model runtime | [Docker](docker/README.md) |
| Choose thresholds, model paths and video settings | [Configuration reference](configuration/README.md) |
| Understand V5 | [Pipeline](pipeline/README.md) |
| Interpret the results | [Evaluation](evaluation/README.md) |
| Reproduce training | [Fine-tuning](fine-tuning/README.md) |
| Create a demo | [Edit plan](demo/README.md) |
| Prepare a release | [Checklist](../release/README.md) |

## Repository map

| Directory | Contents |
| --- | --- |
| `trafficvision/` | Python API, rendering, plate selection, recognition and temporal checks |
| [scripts](../scripts/README.md) | Video entry points, crop preparation, training, calibration and release tooling |
| `configs/` and `data/manifests/` | Reproducible configuration and validation lists |
| [release](../release/README.md) | Frozen model hashes, source verification and model cards |
| [docker](../docker/README.md) | Runtime image overview, dependency pins and CI build |
| `tests/` | Inference, training data and API regression tests |

## Research archive

[Initial decisions](M0-DECISIONS.md), [baseline readiness](M2-BASELINE-READINESS.md), [plate data](PLATE-DATASET-RESEARCH.md), [OCR data](OCR-DATASET-RESEARCH.md), [V4 development](PLATE-V4.md) and [historical status](STATUS.md) describe earlier experiments. Their paths and numbers apply to the runs they document. Use the V5 manifest for inference.
