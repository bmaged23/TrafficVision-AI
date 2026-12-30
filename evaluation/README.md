# Evaluation and model selection

[Vehicle detection](#vehicle-detection) · [Plate detection](#plate-detection) · [Plate verification](#plate-verification) · [OCR](#ocr) · [Run the scorers](#run-the-scorers)

The [training history](../training/README.md#training-history) lists the candidates, data and settings. This page compares recorded results. The [protocol guide](../docs/evaluation/README.md) has the final test tables, threshold sweeps, temporal replay and metric definitions.

## Vehicle detection

**RF-DETR Medium won the matched fine-tuning comparison.** Both candidates trained on the same 12,000 examples per epoch at 960 px for eight epochs. We selected on validation mAP50–95 with cars, buses and trucks merged, since any of the three should trigger a plate search.

| Fine-tuned candidate | Merged vehicle mAP50–95 | Five-class mAP50–95 |
| --- | ---: | ---: |
| YOLO26m | 47.8% | 38.4% |
| **RF-DETR Medium** | **59.0%** | **62.5%** |

The 11.2 percentage point lead justified the larger RF-DETR training run. On the [separate 7,114-image test](../docs/evaluation/README.md#model-selection), the final RF-DETR scored 62.7% five-class mAP and 85.0% vehicle recall. The YOLO26m in that test table used COCO weights. The fine-tuned YOLO26m above was a different checkpoint.

### Earlier BDD100K pilot

| Fine-tuned model | mAP50–95 | mAP50 | mAP75 |
| --- | ---: | ---: | ---: |
| YOLO11n | 19.88% | 32.10% | 20.23% |
| **YOLO26n** | **24.43%** | **39.12%** | **24.56%** |

YOLO26n won the 2,000-image pilot. On 200 of those images the median decode-and-predict time was 18.42 ms for YOLO26n and 18.81 ms for YOLO11n on a GTX 1660 Ti. YOLO11n had the lower 95th-percentile latency, 37.61 vs 40.91 ms. Small, distant cars remained difficult. The later six-source experiment changed the data, resolution and scoring protocol, so subtracting these scores from the RF-DETR results would be misleading.

## Plate detection

### Pretrained development baselines

Two early YOLO11n plate-detector runs used 1,579 screened UC3M images. Input preparation and runtime differed. Treat these as individual development baselines.

| Run | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| E02 · ONNX | 89.56% | 83.08% | 84.99% | 28.62% |
| E05 · prepared images | 91.62% | 84.60% | 87.77% | 33.14% |

The early end-to-end pilot combined a pretrained YOLO11n with the fine-tuned CCT-XS on 100 images. It matched 85 of 130 reference plates from 101 predictions. That gives 84.16% detection precision and 65.38% detection recall. Recognition scores on matched crops alone exclude the 45 missed plates.

### Round one on vehicle crops

The same scorer matched boxes at IoU 0.50 in descending confidence order. Precision, recall and tiny-plate recall use confidence 0.20. The tiny bin contains 263 plates under 25 px wide. The last column counts vehicles with a proposal among 1,127 vehicles without a labeled plate. Missing labels can inflate this count.

| Checkpoint | AP50–95 | Precision | Recall | Tiny recall | Proposals on unlabeled vehicles | ms/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Still-image YOLO26n | 68.4% | 91.7% | 94.8% | 69% | 213 | 11.1 |
| YOLO26n from COCO | 72.2% | 91.9% | 96.1% | 72% | 205 | 12.9 |
| YOLO26s from COCO | **73.1%** | **92.1%** | **96.2%** | 70% | 196 | 14.9 |
| **YOLO26n from plate weights** | 73.0% | 91.9% | 96.1% | **73%** | **194** | 12.6 |

The small model led overall AP by 0.1 point. The plate-initialized nano model caught more tiny plates and ran 2.3 ms faster per image. That tradeoff favored the nano checkpoint as the starting point for V4. The [complete historical scorecard](plate-benchmarks.md) includes external checkpoints, still images and the blur set.

### V4 and the follow-up candidate

On the separate 3,573-image crop test, **V4** improved AP50–95 from 74.26% to 76.81% and recall from 95.29% to 97.17% against its round-one starting checkpoint. The round-one score differs from the earlier table because the evaluation changed. The later hard-negative detector job has a training script and a holdout protocol, but no verified paired score in the retained reports. V4 remains the detector in V5. We cannot quantify a win over that later candidate.

## Plate verification

All five MobileNetV3-Small checkpoints used the same 70 development positives for calibration and 152 separate positive test crops. Each row uses its own calibrated cutoff. Accepted proposals are repeated observations from the same video replay.

| Head | Cutoff | Positive crops retained | Accepted proposals |
| --- | ---: | ---: | ---: |
| Pilot | 0.3904 | **147/152** | 5,151 |
| Expanded | 0.5238 | 126/152 | 2,997 |
| Scale | 0.2796 | 136/152 | 3,236 |
| Hard negatives | 0.3070 | 141/152 | 3,034 |
| **Vertical negatives** | 0.1380 | 142/152 | 3,310 |

The pilot kept the most positives. To choose a verifier we also needed examples known to be negative. The targeted checks below count incorrect acceptances. Lower is better.

| Checkpoint | Grilles / 25 | Blurred grilles / 25 | Other negatives / 9 | Jeep frames / 11 | BMW frames / 44 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hard negatives | 15 | 8 | 1 | 9 | 0 |
| **Vertical negatives** | **2** | **0** | 1 | **0** | 0 |

The vertical checkpoint rejected 13 more grille examples, eliminated the nine Jeep-frame errors and retained one more positive than the hard-negative checkpoint. Those small, targeted sets explain the choice. They cannot estimate a fleet-wide false-positive rate.

### V5 versus the V6 small-box verifier

These are paired synthetic degradations of the same 152 plate crops and 34 negative regions. Each cell reports accepted positives and incorrectly accepted negatives. The two heads were scored independently, before temporal recovery or duplicate suppression.

| Width | Condition | V5 positives / 152 | V6 positives / 152 | V5 errors / 34 | V6 errors / 34 |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 px | resized | 2 | 21 | 2 | 0 |
| 12 px | motion | 0 | 33 | 0 | 3 |
| 12 px | night | 0 | 34 | 0 | 3 |
| 12 px | night + motion | 0 | 61 | 0 | 3 |
| 21 px | resized | 39 | 57 | 1 | 0 |
| 21 px | motion | 0 | 31 | 0 | 5 |
| 21 px | night | 2 | 50 | 0 | 1 |
| 21 px | night + motion | 0 | 57 | 0 | 3 |

V6 recovered more tiny positives in every condition. At 21 px with motion blur it also accepted five negatives that V5 rejected. In the one-minute replay, V5 accepted 3,393 proposals, V6 accepted 4,436 and the guarded variant accepted 4,197. These totals cannot tell how many additional tracks were correct. We kept **V5** as the default pending an independently labeled improvement at pipeline level.

## OCR

### Early recognition experiments

On 263 UC3M crops with partially masked references, the optimistic edit-error lower bound was 3.50% for CCT-XS v2, 5.09% for CCT-S v2 and 7.29% for PaddleOCR Latin v5 mobile. XS led this preliminary screen. Masked references cannot establish full-string accuracy.

| Source-grouped OCR pilot | Exact match | Character error rate |
| --- | ---: | ---: |
| Original CCT-XS | 552/841 (65.64%) | 11.84% |
| **Fine-tuned CCT-XS** | **653/841 (77.65%)** | **5.11%** |

The local fine-tune recovered 101 additional complete strings. This earlier experiment reconstructed text from character boxes and excluded 366 of 1,207 images. Its baseline differs from the later CCT-S evaluation despite the matching eligible count.

### Production reader

| Exact-match set | Original CCT-S | CCT-S 70/30 blend |
| --- | ---: | ---: |
| Local test, 841 crops | 76.1% | **80.1%** |
| Turkish, 249 | **86.7%** | 84.3% |
| OpenALPR EU, 108 | 93.5% | 93.5% |
| OpenALPR BR, 114 | **98.2%** | 97.4% |
| OpenALPR US, 222 | **89.2%** | 86.9% |

We selected the **70/30 blend** for local traffic. The original CCT-S remained stronger on three external sets. The unblended epoch-three checkpoint lacks a verified matched score, so the results do not isolate the effect of blending.

## Run the scorers

Start with the [recorded results and protocols](../docs/evaluation/README.md). Run modules from the repository root in the [development environment](../README.md#develop-and-reproduce).

| Question | Code |
| --- | --- |
| Which vehicles were missed? | [COCO scoring](../training/vehicle_detection/workflow.py) |
| How well are plate boxes localized? | [Detection metrics](metrics/plate_detection.py) and [video benchmark](benchmarks/video.py) |
| What did the verifier reject? | [Calibration](benchmarks/calibrate.py) and [fixed proposal replay](comparisons/ablation.py) |
| Does recovery reduce flicker? | [Window benchmark](benchmarks/windows.py) and [recovery scoring](benchmarks/recovery.py) |
| Was the whole plate read correctly? | [Exact OCR](../training/plate_recognition/workflow.py) and [pilot metrics](metrics/ocr.py) |

Use `python -m evaluation.benchmarks.video --help` for the standalone video scorer. The historical comparison and [report generators](reports/) require the original local crops, saved scores and split manifests. Keep those files outside version control.

Set `BEST` to the full RF-DETR checkpoint and `EPOCH3` to a compatible third-epoch OCR checkpoint. Use the same labels for every model in a comparison. The `yolo` option loads off-the-shelf YOLO26m. Replaying the historical fine-tuned selection requires the original training checkpoints.

```bash
python -m training.vehicle_detection.workflow evaluate data/vehicles/test --model yolo
python -m training.vehicle_detection.workflow evaluate data/vehicles/test --model base
python -m training.vehicle_detection.workflow evaluate data/vehicles/test --model adapted --weights "$BEST"
python -m evaluation.benchmarks.calibrate --vertical
for model in data/ocr/models/pretrained.keras "$EPOCH3" runs/blend.keras; do
  python -m training.plate_recognition.workflow evaluate "$model" data/ocr/models/plate.yaml data/ocr/test.csv
done
```

The scorer reports five-class COCO AP, then collapses cars, buses and trucks into one category and counts matches at IoU 0.50 and confidence 0.25. It uses each RF-DETR checkpoint's configured inference resolution. Hardware, batching, preprocessing and library defaults may differ from the original two-T4 job.

The OCR scorer compares full strings per crop. Repeat separately on each region. The [V4 training job](../training/plate_detection/train.py) automatically scores the starting and validation-selected weights after training. The verifier calibration command requires the historical staged crops and replay caches.

## Evidence

These tables transcribe aggregate results from the [vehicle selection record](../docs/STATUS.md), E01 paired pilot, plate crop training comparison, V4 matched test, verifier calibration and grille reports, V6 paired holdout and guarded replay, E03 OCR reports and [CCT-S card](../docs/model-cards/plate-ocr-cct-s.md). Private crops, per-vehicle readings and intermediate weights are excluded.
