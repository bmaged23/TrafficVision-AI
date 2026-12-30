# Fine-tuning

[Model-specific code and datasets](../../training/README.md) · [Model selection and results](../evaluation/README.md#model-selection)

| Component | How we trained it | Why it was selected |
| --- | --- | --- |
| RF-DETR Medium | Four epochs at 960 px on a balanced five-class mix. We selected the EMA checkpoint on validation. | Vehicle recall rose from 72% to 85%, with more false alarms and longer inference time. |
| YOLO26n V4 | We continued from the first plate checkpoint and added 5,345 degraded copies to the training split. | The matched crop test gained 2.55 points of mAP50–95. |
| MobileNetV3-Small | We froze the backbone and trained the head with reviewed crops and weighted negatives, including vertical grilles. | The vertical model accepted fewer repeated video proposals while retaining 142 of 152 positive test crops. |
| CCT-S | We combined 70% epoch-three weights with 30% original weights after training on real and synthetic crops. | Exact local accuracy improved from 76.1% to 80.1%. Three external sets regressed. |


[Code, dataset links and reproduction steps](../../training/README.md)

V5 adds a binary MobileNetV3-small verifier to the existing vehicle detection, V4 plate proposals and OCR stack. Its training unit is a plate candidate crop. The frozen vertical model uses an ImageNet-pretrained feature extractor and a two-class linear head. Its runtime cutoff was selected on grouped US development crops after training. See [evaluation](../evaluation/README.md) for the held-out retention comparison.

[Start with your own data](#reproduction-scope) · [Detector training](#4-train-a-candidate-plate-detector) · [Calibration](#5-fit-and-calibrate-the-verifier) · [OCR adaptation](#6-adapt-the-ocr-reader)

## Train a reviewed-crop verifier

Stage crops and a CSV with `file,label,group,split` columns. File paths are relative to the manifest. Use `plate` or `nonplate` for labels and `train` or `val` for splits. Keep every crop from the same source group on one side of the split and review the underlying candidates, including grille, bumper and text-like false positives. The loader requires both classes in each split and rejects exact file hashes crossing splits or carrying conflicting labels. Near-duplicate or related-source leakage still requires a source-level audit.

From the repository root, with the local training environment active, fit a new linear-head checkpoint. TorchVision needs the ImageNet weights in its cache or access to retrieve them.

```bash
python -m training.plate_verification.train \
  data/staged/v5/expanded/reviewed.csv data/staged/v5/experiments/verifier.pt \
  --pretrained --device cuda:0 --epochs 10 --batch-size 32 --seed 0
```

The [trainer](../../training/plate_verification/train.py) records architecture, class mapping, input size and normalization in the checkpoint. It selects the epoch with highest validation balanced accuracy, the mean of recall across the two classes. This command trains a compatible model on the chosen reviewed manifest. It uses a different recipe from the frozen vertical run.

## Reproduce the vertical experiment

The [scale training script](../../training/plate_verification/train_vertical.py) uses the expanded reviewed training crops plus auxiliary OCR crops as positives and upper vehicle crops from BDD training images as weak negatives. It weights auxiliary examples at 0.15 relative to the reviewed crops. For the vertical variant it adds hard negative regions with original, 8-pixel and 14-pixel views at weight 0.5, plus vertical-slot negatives with weight 0.22. The features are frozen. The script fits the head with AdamW at learning rate 0.01 for 50 passes through the assembled feature matrix using seed 41.

Stage the expanded review manifest and crops, `data/staged/ocr-finetune/`, `data/staged/vehicle-finetune/dataset/` and the local inputs referenced by the [hard-region](../../datasets/hard_negative_mining/regions.py) and [vertical-slot](../../datasets/hard_negative_mining/vertical_slots.py) scripts. The following command writes `data/staged/v5/vertical/trial.pt` and auxiliary provenance. Run it in a scratch copy of the staged tree to preserve the frozen artifact.

```bash
python -m training.plate_verification.train_vertical --vertical
```

Regenerate replay scores with the new weights before recalibrating. Keep calibration and test identities out of training, record the checkpoint digest, and evaluate against the same proposals and labeled clips before changing defaults. The original weights and replay inputs are indexed in the [frozen manifest](../v5-baseline.json).

## Detector training tools

Use the [crop builder](../../datasets/preparation/plate_crops.py) to carry plate annotations into vehicle crops. It uses the [detector scoring helper](../../evaluation/metrics/plate_detection.py) to check candidate negatives. Review the split manifests before running the [plate detector trainer](../../training/plate_detection/train_custom.py). Training data and intermediate checkpoints are separate from the source distribution.

For the separately trained components, see the [V4 plate detector notes](../PLATE-V4.md), [RF-DETR vehicle card](../model-cards/vehicle-rfdetr-medium.md) and [plate OCR card](../model-cards/plate-ocr-cct-s.md).

## Reproduction scope

The published image supports inference without training data. The commands below use your own authorized images and checkpoints in a separate workspace. The original source archives, reviewed manifests, Kaggle sessions and individual training environments are not shipped. The reconstructed example trains a candidate. Exact historical training settings are recorded separately below.

Start from the repository root in an environment with PyTorch, TorchVision, RF-DETR, Ultralytics, OpenCV, NumPy and Pillow. Check [the pinned inference versions](../../docker/requirements-v5.txt) and install matching CUDA wheels for your hardware. Training can require additional upstream packages, pretrained weights and network access. The commands below use `python` from your active environment.

### 1. Prepare data without leakage

Split before cropping or augmenting. Keep all frames of one vehicle or plate identity together. Keep an independent evaluation set with both readable plates and vehicles without plates. A blank annotation is a trustworthy negative only when the image was reviewed for missing labels.

Use YOLO labels with class `0` and normalized `center_x center_y width height`. Mirror every image path under `labels` with a matching text file. Repeat this structure for each source and split.

```text
data/plates/
  images/train/camera_a/001.jpg
  labels/train/camera_a/001.txt
  images/val/camera_b/002.jpg
  labels/val/camera_b/002.txt
  images/test/camera_c/003.jpg
  labels/test/camera_c/003.txt
```

### 2. Vehicle detector

The published RF-DETR Medium started with COCO weights and learned five classes in the order bicycle, car, motorcycle, bus, truck. A class-balanced mix of BDD100K, COCO, MIO-TCD, nuImages, Objects365 and Open Images supplied 74,480 training images per epoch. Validation used 3,876 images and testing used 7,114. The run used 960 px inputs, four epochs and two T4s. Selection used the best validation EMA checkpoint.

For a new detector, use the [RF-DETR training workflow](https://rf-detr.roboflow.com/learn/train/) with your own splits and preserve the class map. Validate both per-class AP and merged vehicle recall. Inspect missed vehicles before attributing missing plates to the plate model. The [vehicle card](../model-cards/vehicle-rfdetr-medium.md) includes the baseline, thresholds and latency.

### 3. Generate vehicle crops

Create `models.json` with paths to trusted local detectors. The second model provides an independent check for potentially missed annotations. Use different, independently trained weights for the two entries.

```json
[
  {"name":"primary","backend":"ultralytics","path":"weights/primary.pt","imgsz":640},
  {"name":"second","backend":"ultralytics","path":"weights/second.pt","imgsz":640}
]
```

Run a small smoke test before processing the full training and validation sets. Use fresh output directories for each attempt.

```bash
python -m datasets.preparation.plate_crops --dataset data/plates --splits train val \
  --vehicle-model weights/best_vehicle_rfdetr_medium.pth \
  --models models.json --ours primary --second second \
  --out data/crops-smoke --limit 50 --seed 42
```

Inspect `manifest.jsonl` and sample positive, easy negative and hard negative crops. Check truncated labels and plate-like text. Repeat without `--limit 50` and use `--out data/crops-full`. The builder uses a 0.4 vehicle threshold by default, excludes bicycles, and skips crops covering at least 85% of the original photo. The crop generator and production tracker have different goals.

### 4. Train a candidate plate detector

**The preparation command removes excluded files when run without `--dry-run`.** Keep the original crops intact. Start with a dry run, inspect counts, then prepare a new working copy.

```bash
python -m training.plate_detection.train_custom prepare --root data/crops-full --dry-run
```

The default hard-negative cap is 15% of positive crops per split. For `uae` and `open_images` sources the script excludes uncertain hard negatives at primary confidence 0.30 or above. Review these source names if using a different collection.

```bash
test ! -e data/crops-work && cp -a data/crops-full data/crops-work && \
  python -m training.plate_detection.train_custom prepare --root "$PWD/data/crops-work"
```

Check `prepare-report.json` and `data.yaml`. Choose a new run name since the trainer permits reuse. Supply your trusted starting checkpoint.

```bash
python -m training.plate_detection.train_custom train --root "$PWD/data/crops-work" \
  --init weights/primary.pt --out "$PWD/runs" --name plate-candidate-01 \
  --epochs 12 --patience 4 --imgsz 640 --batch 32 --workers 2 \
  --device 0 --lr0 0.0003 --close-mosaic 3
```

The shared trainer uses AdamW with seed 0. The historical V4 job started from a round-one vehicle-crop checkpoint, used seed 42, and included additional augmentation. Both the original and the candidate should be evaluated on the same untouched set.

| Historical V4 setting | Value |
| --- | --- |
| Training / validation / test | 32,070 / 3,338 / 3,573 images |
| Input / batch / optimizer | 640 px / 32 / AdamW |
| Schedule | LR 0.0003, one warmup epoch, up to 12 epochs, patience 4 |
| Augmentation | Mosaic 0.15, final 3 epochs without mosaic, scale 0.25, translate 0.06, rotation ±3°, perspective 0.0001, horizontal flips off |
| Evaluation | Same 3,243 annotated plates for both checkpoints, 76.81% V4 mAP50–95 |

[Detector comparison and inference](../../release/huggingface/cards/yolo26n-plate-detection.md)

### 5. Fit and calibrate the verifier

For the portable trainer above, each file path is relative to the CSV. This example shows the schema, not a sufficient training set.

```csv
file,label,group,split
crops/a.jpg,plate,vehicle-001,train
crops/b.jpg,nonplate,vehicle-002,train
crops/c.jpg,plate,vehicle-003,val
crops/d.jpg,nonplate,vehicle-004,val
```

The frozen vertical recipe uses a 576-feature MobileNetV3-Small representation, a two-logit linear head and weighted cross-entropy. Class index 1 means plate. The training command above for `v5_scale.py --vertical` is for a staged research workspace. For your own collection, train the portable head and calibrate against a separate development split.

1. Reserve identities for training, validation, threshold calibration and final testing. Do not select thresholds on test scores.
2. Run the new head on tight 96 × 160 RGB crops using the [normalization and scoring example](../../release/huggingface/cards/mobilenetv3-small-plate-verification.md).
3. For the historical retention target, sort the positive development scores and use zero-based index `floor(0.05 × N)`. With 70 positives this is the fourth smallest score. Check rejected positives and accepted negatives separately.
4. Save the cutoff with the checkpoint and validation report. V5 has no cutoff flag. A different head passed via `--verifier` still uses the installed cutoff unless you also provide a separate baseline file in an experimental environment.
5. Freeze settings before replaying the test clips. Record false positives per minute, track recall and exact OCR matches against labels.

The [historical calibration script](../../evaluation/benchmarks/calibrate.py) expects `data/staged/v5/us` crops and annotations, `minute.jsonl`, the pilot, expanded and vertical checkpoints and paired replay CSVs. Once staged, `python -m evaluation.benchmarks.calibrate --vertical` writes `V5-calibration.csv` and `V5-scaled-decisions.csv` under `data/staged/v5/vertical`. Use an isolated copy because these filenames are reused.

### 6. Adapt the OCR reader

The CCT-S run used 64 × 128 RGB crops, ten character slots and a Latin alphanumeric vocabulary plus padding. The training mixture was about 31% real, 57% synthetic and 12% Chinese plates with the province character removed. Train on transcriptions with a consistent alphabet, keep augmented copies grouped and evaluate exact strings per identity as well as per crop.

The original schedule used three epochs, learning rate 0.0001, plate-only loss and EMA weights. The deployed model blends compatible weight tensors from epoch three (70%) and the original model (30%). Evaluate the unmodified model, adapted model and blend separately on local and external plates. The [OCR card](../model-cards/plate-ocr-cct-s.md) documents the external-set tradeoffs. The [reproduction guide](../../training/README.md) includes the original synthetic generator and a reconstructed training launcher.

### 7. Decide whether to deploy

Keep each candidate outside frozen paths. Save split IDs, code revision, seed, model hashes and preprocessing settings with its report. Compare identical inputs using the [evaluation protocol](../evaluation/README.md), then smoke-test the packaged CLI. A change to a model requires a new manifest and release review. See [release checks](../../release/README.md).
