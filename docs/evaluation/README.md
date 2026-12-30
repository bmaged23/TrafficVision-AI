# Evaluation

[Training guide](../fine-tuning/README.md) · [Evaluation code](../../evaluation/README.md) · [Verifier calibration](#frozen-v5-verifier-calibration) · [Temporal recovery](#temporal-recovery-replay)

## Model selection

**[Compare all recorded candidates](../../evaluation/README.md)** · [Vehicle pilots](../../evaluation/README.md#vehicle-detection) · [Crop models](../../evaluation/README.md#plate-detection) · [Verifier and V6](../../evaluation/README.md#plate-verification) · [OCR experiments](../../evaluation/README.md#ocr)

The fine-tuned RF-DETR Medium beat fine-tuned YOLO26m on merged validation mAP50–95, 59.0% to 47.8%. The following test compares the final full-data model with **pretrained** baselines.

The following tables summarize recorded runs. The [training guide](../../training/README.md) distinguishes recovered jobs from reconstructed launchers. Compare rows within a test set. AP averages precision over recall across IoU thresholds 0.50 through 0.95. A fixed operating point answers a different question about misses and false alarms.

### Vehicle detector · 7,114 test images

| Model | Five-class mAP50–95 | Merged vehicle recall | False alarms | T4 ms/image |
| --- | ---: | ---: | ---: | ---: |
| YOLO26m COCO | 36.0% | 61.6% | 6,390 | 19.6 |
| RF-DETR Medium COCO | 55.3% | 72.0% | 15,552 | 52.7 |
| **RF-DETR Medium adapted** | **62.7%** | **85.0%** | 18,197 | 118.4 |

Cars, buses and trucks were merged for recall and false alarms at confidence 0.25 and IoU 0.50. Latency is batch one. We prioritized coverage because a missed vehicle gets no plate search. Adaptation gained 13 recall points over base RF-DETR while adding 2,645 false alarms. YOLO26m was faster. See [class results and threshold sensitivity](../model-cards/vehicle-rfdetr-medium.md).

### Plate detector · 3,573 crops

| YOLO26n | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Round-one plate checkpoint | 97.66% | 95.29% | 97.87% | 74.26% |
| **V4** | **98.10%** | **97.17%** | **98.63%** | **76.81%** |

V4 improved recall and localization together. The starting weights already recognized plates. No vanilla COCO plate score was recorded. These detector summaries do not measure V5 after verification.

### Verification · shared proposals

See the [verifier operating points](../../release/huggingface/cards/mobilenetv3-small-plate-verification.md). ImageNet MobileNetV3 has no plate accept/reject head, so the first trained pilot supplies the task baseline. Vertical negatives reduced accepted replay observations from 5,151 to 3,310 while retaining 142 rather than 147 of 152 positive crops. We accepted this tradeoff to reduce repeated proposals. The difference of 1,841 observations cannot be counted as confirmed false positives.

### OCR · exact full-string matches

| Split | Original CCT-S | Deployed 70/30 blend |
| --- | ---: | ---: |
| Real validation · 680 | 64.9% | 81.8% |
| Test · 841 crops from 270 identities | 76.1% | 80.1% |
| Turkish · 249 | 86.7% | 84.3% |
| OpenALPR EU · 108 | 93.5% | 93.5% |
| OpenALPR BR · 114 | 98.2% | 97.4% |
| OpenALPR US · 222 | 89.2% | 86.9% |

The blend gained four points on the local crop test. It lost accuracy on three external sets. Keep the original as a comparison for new regions. A matched score for the unblended epoch-three model is unavailable here, so these rows establish the difference from the original only.

![Evaluation protocol](../assets/protocol.svg)

## Frozen V5 verifier calibration

The calibration script splits 222 annotated US plate crops by normalized plate identity. It assigns 70 crops to development and 152 to test. For each model it uses the score at the fifth-percentile index of the sorted development scores as its calibrated cutoff. Test retention counts annotated positive crops scoring at or above the cutoff. The video column counts accepted proposals after the temporal filter on the same recorded V4 proposals.

| Verifier | Cutoff | Test positives retained | Video proposals accepted |
| --- | ---: | ---: | ---: |
| Pilot | 0.5000 | 96/152 | 4,920 |
| Pilot | 0.3904 | 147/152 | 5,151 |
| Expanded | 0.5000 | 128/152 | 3,025 |
| Expanded | 0.5238 | 126/152 | 2,997 |
| Vertical checkpoint | 0.5000 | 125/152 | 2,948 |
| Vertical checkpoint | 0.1380 | 142/152 (93.4%) | 3,310 |

The exact selected cutoff is 0.13802316784858704. This test measures retention of supplied plate crops. The positive-only set cannot estimate false acceptance, and the video count includes repeat observations of the same vehicle. The separate 14-crop pilot validation accepted all seven plates and rejected five of seven nonplates at the 0.5 cutoff. See the [frozen baseline manifest](../v5-baseline.json) and [calibration procedure](../../evaluation/benchmarks/calibrate.py).


![Positive crop retention](../assets/model_comparison.svg)

## Temporal recovery replay

The development clip uses the frozen temporal decisions as the baseline. The street and highway replays each cover 120 frames. The recovery pass uses the same V4 proposals and verifier scores, so any change comes from the recovery rules. A decision change counts a keep/reject flip for a track across consecutive proposal-bearing frames with adjacent frame indices.

| Clip | Frames | V4 proposals | Temporal accepts | Recovery accepts | Decision changes, temporal to recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-minute development clip | 1,799 | 5,178 | 3,310 | 3,393 | 54 to 44 |
| Street | 120 | 126 | 126 | 126 | 0 to 0 |
| Highway | 120 | 1,285 | 166 | 209 | 48 to 36 |

These are operational counts from the proposal replay. Judging whether recovered boxes are true plates requires independent labels. The frozen results above come from `data/staged/v5/vertical/V5-calibration.csv` and `data/staged/v5/check/V5-recovery.csv`.

With the original artifacts staged, run from the repository root. Calibration rewrites the staged vertical CSVs. Preserve the frozen copies before rerunning it.

```bash
.venv-local-gpu/bin/python -m evaluation.benchmarks.calibrate --vertical
.venv-local-gpu/bin/python -m evaluation.benchmarks.recovery
```

Calibration expects `data/staged/v5/us/`, `minute.jsonl`, the pilot, expanded and vertical checkpoints, and expanded and vertical `V5-replay.csv` files. Recovery expects the frozen `baseline-vertical/` manifest and scaled decisions, the same minute proposals, and `check/street.jsonl` and `check/highway.jsonl` under `data/staged/v5/`.

## Labeled evaluation

Keep clips, related sequences and identities together when splitting data. Freeze the checkpoint and thresholds before evaluating a new camera or clip. Review original frames independently and record empty reviewed frames. Record full-resolution plate boxes and stable anonymous vehicle IDs. The [plate video benchmark](../../evaluation/benchmarks/video.py) documents the labeled JSONL schema and reports one-to-one matching at IoU 0.5 and visible-track recall when given compatible candidate JSONL and `--labels`. The V5 annotator CSV holds accepted boxes only and uses a different schema.

Report box precision and recall with raw TP, FP and FN counts. For OCR, distinguish exact match on reference crops from exact match on matched pipeline detections, and count detector misses when reporting end-to-end plate reading. Report the oriented subset, readability criteria and denominators alongside any metric. Earlier experiments and dataset audits are indexed in [project status](../STATUS.md).

## Field observations

The visual review sampled 600 thumbnails at one-second intervals and inspected 15 cases more closely. It was a qualitative audit of the ten-minute run.

- **Text on vehicles can look like a plate.** At 09:59 the rear of a truck shows the company name as its voted plate. The last minute contained 1,246 raw readings of that word on one track. Voting can reinforce a persistent mistake.
- A plate may disappear under glare or occlusion. Boxes below 25 pixels wide are excluded from OCR. The verifier cannot recover a plate the detector never proposed.
- IDs are local to each clip. Crowded scenes can cause overlapping labels or track changes. The model cannot establish vehicle ownership or identity.
- The 4K run was offline. The measured throughput falls below the 59.94 fps source rate.

Use footage you have permission to process. Keep raw plate logs private and verify readings before using them to make decisions.

## Reproduce the scoring logic

Each comparison below changes one stage at a time. The small example exercises the scorer with invented coordinates. Real evaluation requires independently reviewed frames, including empty scenes.

### Run a two-frame example

From the repository root, create a temporary directory. The audit format uses source-frame pixel coordinates. The vehicle rectangle belongs to the tracked vehicle. The plate rectangle and score belong to a candidate inside that vehicle.

```bash
work=$(mktemp -d)
cat > "$work/audit.jsonl" <<'JSON'
{"frame":0,"track":7,"vehicle":[0,0,200,120],"candidates":[{"box":[60,70,120,90],"score":0.86,"reason":"ocr_eligible"}]}
{"frame":1,"track":8,"vehicle":[0,0,200,120],"candidates":[{"box":[60,70,120,90],"score":0.65,"reason":"ocr_eligible"}]}
JSON
cat > "$work/labels.jsonl" <<'JSON'
{"frame":0,"plates":[{"id":"a","box":[60,70,120,90]}]}
{"frame":1,"plates":[]}
JSON
python3 evaluation/benchmarks/video.py "$work/audit.jsonl" --labels "$work/labels.jsonl" --min-width 8
```

Expected result: one true positive, one false positive, zero misses, 50% precision, 100% box recall and 100% visible-track recall. The second frame is essential. Leaving empty frames out of the labels hides false positives.

The [scorer](../../evaluation/benchmarks/video.py) accepts candidates marked `ocr_eligible` or `detection_only`. It filters by width, processes predictions in descending score order and assigns each to the remaining ground-truth plate with greatest IoU when IoU ≥ 0.50. A second detection of a matched plate counts as a false positive unless it matches another reference. The scorer expects candidate JSONL. The packaged V5 CSV is an observation log and does not contain rejected proposals or every vehicle box.

### Design a held-out comparison

1. **Freeze the sample.** Identify clips by camera and time interval, record frame rate and choose a size policy before looking at predictions. Keep related sequences together. Include glare, occlusion, empty mounts and traffic without visible plates.
2. **Label independently.** Use one reference record per reviewed frame. Preserve the same anonymous ID for a vehicle within the clip. Review empty frames explicitly. The scorer rejects duplicate reference frames. Score each clip separately to avoid ID collisions.
3. **Fix the runtime.** Record the model hashes, thresholds, input dimensions, device, model initialization time and encoder. For detector changes keep the vehicle tracks fixed. For verifier changes reuse detector proposals. For temporal changes reuse both proposals and scores.
4. **Report denominators.** Publish raw TP, FP and FN counts. Count a reference track as found if any of its visible plates matches. Break errors down by source width, for example below 8 px, 8–24 px and at least 25 px. Keep reference eligibility consistent across runs.
5. **Score text separately.** Define the allowed normalization before comparison. Report strict full-string matches on readable reference crops, then on matched detections. Include missed detections as failures when measuring end-to-end reading.
6. **Compare resource use.** Time equivalent jobs from startup through encoding. Report processed frames divided by elapsed seconds and isolate warm-model latency if measured. Keep the 30 fps README playback rate separate from inference throughput.

| Measurement | Definition | What can go wrong |
| --- | --- | --- |
| Precision | TP / (TP + FP) | A high value can coexist with many missed plates. |
| Box recall | TP / (TP + FN) | One long track contributes many boxes. |
| Visible-track recall | Distinct matched reference IDs / visible reference IDs | A single lucky match can count a whole track. |
| Positive retention | Accepted supplied positives / all supplied positives | No negative examples means no false-positive estimate. |
| Exact OCR match | Correct full strings / eligible references | Removing detector misses changes the denominator. |
| Decision flips | Keep/reject changes on adjacent proposal-bearing frames | A stable error also has few flips. |

Zero denominators are undefined. Aggregate counts before computing overall precision and recall. Retain per-camera results so busy clips cannot hide a failure on one camera.

## Historical detector benchmark

The retired YOLO26n checkpoint was trained on about 20,900 images from LPR, UC3M-LP, UAE, European and Open Images sources. Its still-image test used 2,597 images at 640 px and IoU 0.50. The weights are private.

![Precision and recall at two detector thresholds](historical-thresholds.svg)

| Confidence | Precision | Recall | False plates | Missed |
|---|---|---|---|---|
| 0.15 | 87.2% | 95.5% | 466 | 150 |
| **0.20 (example cutoff)** | 89.1% | 95.0% | 383 | 166 |
| 0.25 | 90.6% | 94.6% | 325 | 179 |
| 0.40 | 93.9% | 93.0% | 201 | 232 |

At 640 px, validation mAP50 was 96.1% and mAP50–95 was 72.3%. At 960 px, mAP50–95 fell to 70.2%. Raising confidence from 0.20 to 0.40 removed 182 false detections but missed 66 additional plates.

V5 uses the [V4 vehicle-crop detector](../../release/huggingface/cards/yolo26n-plate-detection.md). It was evaluated on vehicle crops like those used at inference. The historical still-image scores and V4 crop scores come from different test sets, so their difference cannot measure improvement. See the [matched V4 comparison](#model-selection).

## Component evidence

| Component | Fixed comparison | Evidence |
| --- | --- | --- |
| Vehicle detection | Same scorer on 7,114 images. Recall at confidence 0.25, IoU 0.50 rose from 72% to 85%. False alarms increased from 15,552 to 18,197. | [RF-DETR test and threshold tables](../model-cards/vehicle-rfdetr-medium.md) |
| Crop detector | Round-one checkpoint versus V4 on 3,573 images with 3,243 plates. The validation summary is separate from the 0.20 production proposal floor. | [YOLO26n V4 test table](../../release/huggingface/cards/yolo26n-plate-detection.md) |
| Verification | Calibration uses 70 development crops grouped by plate identity and testing uses 152 positive crops. | [Verifier operating points](../../release/huggingface/cards/mobilenetv3-small-plate-verification.md) |
| OCR | 841 crops from 270 distinct plates. Strict per-crop accuracy improved on this set and fell on several external collections. | [CCT-S test and external-set results](../model-cards/plate-ocr-cct-s.md) |

[Training recipes](../fine-tuning/README.md) · [Runtime defaults](../configuration/README.md) · [Return to project](../../README.md)
