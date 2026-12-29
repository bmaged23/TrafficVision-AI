# Evaluation


![Evaluation protocol](../assets/protocol.svg)

## Frozen V5 verifier calibration

The calibration script splits 222 annotated US plate crops by normalized plate identity. It assigns 70 crops to development and 152 to test. For each model it uses the score at the fifth-percentile index of the sorted development scores as its calibrated cutoff. Test retention counts annotated positive crops scoring at or above the cutoff. The video column counts accepted proposals after the temporal filter on the same recorded V4 proposals.

| Verifier | Cutoff | Test positives retained | Video proposals accepted |
| --- | ---: | ---: | ---: |
| Pilot | 0.5000 | 96/152 | 4,920 |
| Pilot | 0.3904 | 147/152 | 5,151 |
| Expanded | 0.5000 | 128/152 | 3,025 |
| Expanded | 0.5238 | 126/152 | 2,997 |
| Scale, frozen vertical checkpoint | 0.5000 | 125/152 | 2,948 |
| Scale, frozen vertical checkpoint | 0.1380 | 142/152 (93.4%) | 3,310 |

The exact selected cutoff is 0.13802316784858704. This test measures retention of supplied plate crops. The positive-only set cannot estimate false acceptance, and the video count includes repeat observations of the same vehicle. The separate 14-crop pilot validation accepted all seven plates and rejected five of seven nonplates at the 0.5 cutoff. See the [frozen baseline manifest](../v5-baseline.json) and [calibration procedure](../../scripts/v5_calibrate.py).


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
.venv-local-gpu/bin/python scripts/v5_calibrate.py --vertical
.venv-local-gpu/bin/python scripts/v5_recovery_check.py
```

Calibration expects `data/staged/v5/us/`, `minute.jsonl`, the pilot, expanded and vertical checkpoints, and expanded and vertical `V5-replay.csv` files. Recovery expects the frozen `baseline-vertical/` manifest and scaled decisions, the same minute proposals, and `check/street.jsonl` and `check/highway.jsonl` under `data/staged/v5/`.

## Labeled evaluation

Keep clips, related sequences and identities together when splitting data. Freeze the checkpoint and thresholds before evaluating a new camera or clip. Review original frames independently and record empty reviewed frames. Record full-resolution plate boxes and stable anonymous vehicle IDs. The [plate video benchmark](../../scripts/plate_video_benchmark.py) documents the labeled JSONL schema and reports one-to-one matching at IoU 0.5 and visible-track recall when given compatible candidate JSONL and `--labels`. The V5 annotator CSV holds accepted boxes only and uses a different schema.

Report box precision and recall with raw TP, FP and FN counts. For OCR, distinguish exact match on reference crops from exact match on matched pipeline detections, and count detector misses when reporting end-to-end plate reading. Report the oriented subset, readability criteria and denominators alongside any metric. Earlier experiments and dataset audits are indexed in [project status](../STATUS.md).

## Field observations

The visual review sampled 600 thumbnails at one-second intervals and inspected 15 cases more closely. It was a qualitative audit of the ten-minute run.

- **Text on vehicles can look like a plate.** At 09:59 the rear of a truck shows the company name as its voted plate. The last minute contained 1,246 raw readings of that word on one track. Voting can reinforce a persistent mistake.
- A plate may disappear under glare or occlusion. Boxes below 25 pixels wide are excluded from OCR. The verifier cannot recover a plate the detector never proposed.
- IDs are local to each clip. Crowded scenes can cause overlapping labels or track changes. The model cannot establish vehicle ownership or identity.
- The 4K run was offline. The measured throughput falls below the 59.94 fps source rate.

Use footage you have permission to process. Keep raw plate logs private and verify readings before using them to make decisions.
