# Fine-tuning

V5 adds a binary MobileNetV3-small verifier to the existing vehicle detection, V4 plate proposals and OCR stack. Its training unit is a plate candidate crop. The frozen vertical model uses an ImageNet-pretrained feature extractor and a two-class linear head. Its runtime cutoff was selected on grouped US development crops after training. See [evaluation](../evaluation/README.md) for the held-out retention comparison.

## Train a reviewed-crop verifier

Stage crops and a CSV with `file,label,group,split` columns. File paths are relative to the manifest. Use `plate` or `nonplate` for labels and `train` or `val` for splits. Keep every crop from the same source group on one side of the split and review the underlying candidates, including grille, bumper and text-like false positives. The loader requires both classes in each split and rejects exact file hashes crossing splits or carrying conflicting labels. Near-duplicate or related-source leakage still requires a source-level audit.

From the repository root, with the local training environment active, fit a new linear-head checkpoint. TorchVision needs the ImageNet weights in its cache or access to retrieve them.

```bash
.venv-local-gpu/bin/python scripts/v5_train_verifier.py \
  data/staged/v5/expanded/reviewed.csv data/staged/v5/experiments/verifier.pt \
  --pretrained --device cuda:0 --epochs 10 --batch-size 32 --seed 0
```

The [trainer](../../scripts/v5_train_verifier.py) records architecture, class mapping, input size and normalization in the checkpoint. It selects the epoch with highest validation balanced accuracy, the mean of recall across the two classes. This command trains a compatible model on the chosen reviewed manifest. It uses a different recipe from the frozen vertical run.

## Reproduce the vertical experiment

The [scale training script](../../scripts/v5_scale.py) uses the expanded reviewed training crops plus auxiliary OCR crops as positives and upper vehicle crops from BDD training images as weak negatives. It weights auxiliary examples at 0.15 relative to the reviewed crops. For the vertical variant it adds hard negative regions with original, 8-pixel and 14-pixel views at weight 0.5, plus vertical-slot negatives with weight 0.22. The features are frozen. The script fits the head with AdamW at learning rate 0.01 for 50 passes through the assembled feature matrix using seed 41.

Stage the expanded review manifest and crops, `data/staged/ocr-finetune/`, `data/staged/vehicle-finetune/dataset/` and the local inputs referenced by the [hard-region](../../scripts/v5_hard.py) and [vertical-slot](../../scripts/v5_jeep.py) scripts. The following command writes `data/staged/v5/vertical/trial.pt` and auxiliary provenance. Run it in a scratch copy of the staged tree to preserve the frozen artifact.

```bash
.venv-local-gpu/bin/python scripts/v5_scale.py --vertical
```

Regenerate replay scores with the new weights before recalibrating. Keep calibration and test identities out of training, record the checkpoint digest, and evaluate against the same proposals and labeled clips before changing defaults. The original weights and replay inputs are indexed in the [frozen manifest](../v5-baseline.json).

## Detector training tools

Use the [crop builder](../../scripts/build_plate_crops.py) to carry plate annotations into vehicle crops. It uses the [detector scoring helper](../../scripts/score_plate_detectors.py) to check candidate negatives. Review the split manifests before running the [plate detector trainer](../../scripts/train_plate_detector.py). Training data and intermediate checkpoints are separate from the source distribution.

For the separately trained components, see the [V4 plate detector notes](../PLATE-V4.md), [RF-DETR vehicle card](../model-cards/vehicle-rfdetr-medium.md) and [plate OCR card](../model-cards/plate-ocr-cct-s.md).
