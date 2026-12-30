# Training

[Dataset sources](#dataset-sources) · [Vehicle detection](#vehicle-detection) · [Plate proposals](#plate-proposals) · [Verification](#verification) · [OCR](#ocr) · [Detailed recipes](../docs/fine-tuning/README.md)

**Looking for results?** The [evaluation guide](../evaluation/README.md) compares the candidates within each experiment and explains which weights shipped.

## Training history

This inventory separates models we fitted from off-the-shelf baselines. Only the four bold components run in V5. Historical runs are listed even when their intermediate weights or original launchers are unavailable.

| Stage | Run | Training data and recipe |
| --- | --- | --- |
| Vehicle pilot | YOLO11n and YOLO26n | BDD100K mirror pilot, 2,000 training and 500 validation images. SGD, 640 px, batch 4, seed 42, patience 10. The runs lasted 36 and 50 epochs respectively. |
| Vehicle selection | YOLO26m and RF-DETR Medium | Same class-balanced list of 12,000 examples per epoch, 960 px, eight epochs each. Both were fine-tuned. |
| Vehicle production | **RF-DETR Medium** | Separate full run from COCO initialization. 74,480 training examples per epoch, 960 px, four epochs on two T4s. Select EMA weights by validation. |
| Plate baseline | Still-image YOLO26n | About 20,900 images across five sources, 640 px. This model also supplied the initialization for one crop run. |
| Plate crop selection | YOLO26n from COCO, YOLO26s from COCO, YOLO26n from the still-image model | Three eight-epoch runs at 640 px and batch 32 on the same prepared vehicle crops. The preparation report records 24,414 positive crops. |
| Plate production | **YOLO26n V4** | Start from the plate-initialized nano crop run. Add 5,345 degraded views to 26,725 images. AdamW, initial LR 0.0003, batch 32, maximum 12 epochs, seed 42. |
| Later detector experiment | V4 plus reviewed negatives | The recorded job starts from V4 and adds ten variants per reviewed negative. AdamW, LR 0.0001, up to eight epochs on two GPUs, seed 741. |
| Verifier pilots | MobileNetV3-Small pilot and expanded | First fit on reviewed crops with a frozen ImageNet backbone, ten epochs and batch 8. The next checkpoint used the expanded reviewed set. |
| Verifier refinement | Scale, hard negatives, **vertical negatives** | Fit a binary head over frozen features. Scale adds weak positives and negatives. Hard adds difficult regions. Vertical adds annotated grille slots. The [recipe](../docs/fine-tuning/README.md#reproduce-the-vertical-experiment) records sample weights and the 50-update schedule. |
| Auxiliary verifier | V6 small-box head | Reuse frozen V5 features. Train a separate head on 22,728 views of 2,841 sources at widths 8–15 and 16–25 px. AdamW, LR 0.008, 80 updates, seed 601. Guarding and duplicate suppression are inference rules. |
| OCR pilot | Local CCT-XS fine-tune | Source-grouped character crops from [License Plate Characters v6](https://universe.roboflow.com/cardetection-avras/license-plate-characters-rkzpx/dataset/6), pretrained initialization, batch 16, LR 0.00005 and a 20-epoch limit in the local run. |
| OCR production | CCT-S epoch three and **CCT-S 70/30 blend** | Real, CCPD and synthetic crops, LR 0.0001, three epochs. Blend 70% adapted EMA weights with 30% original CCT-S weights. Blending requires no additional training. |

## Reproduce the training runs

Run modules from the repository root in an isolated environment after [installing the project](../README.md#develop-and-reproduce) with the inference and training extras. Start with the [runtime versions](../docker/requirements-v5.txt) and a compatible PyTorch build. Add `pycocotools` for vehicle metrics and `fast-plate-ocr[train]==1.1.0` for OCR. The inference container does not include this workspace.

The vehicle and OCR launchers reconstruct the recorded production settings. The V4 job is adapted to extracted data. The vertical verifier and synthetic generator come from the original experiments. Historical pilot runs above share the same task but may require different source data and software versions.

## Dataset sources

These are source catalogs. The private split manifests, crops, intermediate weights and training archives are excluded. Obtain permission from each provider. Freeze splits before augmenting, keep frames of one vehicle together and group repeated plate identities across sources. Record source version, split, label mapping and file hashes for each new run.

| Use | Data and provenance |
| --- | --- |
| Five-class vehicle training and evaluation | [BDD100K](https://www.bdd100k.com/), [COCO](https://cocodataset.org/), [MIO-TCD](https://tcd.miovision.com/), [nuImages](https://www.nuscenes.org/nuimages), [Objects365](https://www.objects365.org/) and [Open Images](https://storage.googleapis.com/openimages/web/index.html). The balanced run used 74,480 training examples per epoch, 3,876 validation images and 7,114 test images. |
| Plate annotations | [LPR](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e), [UC3M-LP](https://lsi.uc3m.es/2023/12/22/uc3m-lp-a-new-open-source-dataset/), [UAE](https://universe.roboflow.com/addinguae/uae-zcfqj), [European License Plates](https://universe.roboflow.com/patrick-neicu/european-license-plates/dataset/1) and Open Images were used in the detector experiments. V4 used the derived combined-v3 vehicle crops. The exact per-source composition of that split is unavailable here. |
| Verification | Reviewed Open Images candidates, auxiliary OCR positives, BDD upper-vehicle negatives, empty mounts and vertical grille crops. [OpenALPR US](https://github.com/openalpr/benchmarks) supplied positive calibration and test crops. |
| OCR training | [Roboflow Universe](https://universe.roboflow.com/) exports recorded as `v6`, `chars2`, `plateocr`, `saudi_full` and `lp_ocr_v3`, [CCPD](https://github.com/detectRecog/CCPD) without the province character and 300,000 generated images. The export aliases do not uniquely establish all project URLs. |
| OCR evaluation | Separate real validation and test crops, 249 Turkish examples and [OpenALPR EU, BR and US](https://github.com/openalpr/benchmarks). US crops also inform verifier evaluation, so component scores cannot establish independent end-to-end accuracy. |

## Vehicle detection

Prepare RF-DETR COCO directories `train`, `valid` and `test` with `_annotations.coco.json` in each. Use bicycle, car, motorcycle, bus and truck in that order. Select the EMA checkpoint on validation.

```bash
python -m training.vehicle_detection.workflow train data/vehicles --output runs/vehicles
```

## Plate proposals

Use a **fresh scratch copy** of combined-v3. The script adds 5,345 degraded copies to `images/train` and matching YOLO labels under `labels/train`. It checks the original train/val/test counts of 26,725/3,338/3,573. Supply your own round-one plate checkpoint. For other split sizes use the [general trainer](../training/plate_detection/train_custom.py).

```bash
python -m training.plate_detection.train data/scratch/combined-v3 round1.pt runs/plate-v4
```

After validation selection the job scores both checkpoints on the same test split and writes `comparison.json`. Use an unused output path. Never rerun augmentation on an already modified copy.

## Verification

Follow the [staging and hard-negative recipe](../docs/fine-tuning/README.md). These historical scripts require the reviewed workspace and replay caches. Regenerate scores for the candidate before calibration.

```bash
python -m training.plate_verification.train_vertical --vertical
```

Keep the deployed weights separate. Use the [standalone trainer](../training/plate_verification/train.py) for a new labeled CSV without historical caches.

## OCR

Supply `models/model.yaml`, `models/plate.yaml` and `models/pretrained.keras` under `data/ocr`. Use CSV headers `image_path,plate_text` with paths relative to each CSV. The generator produces `labels.csv`. Map `file` to the image path and `text` to the reference when combining generated and real training rows. Use only real validation images.

```bash
python -m training.plate_recognition.generate --out data/ocr/synthetic --n 300000 --seed 1
python -m training.plate_recognition.workflow train data/ocr runs/ocr
python -m training.plate_recognition.workflow blend data/ocr/models/pretrained.keras "$EPOCH3" runs/blend.keras
```

Set `EPOCH3` to the third-epoch EMA model. Use identical architectures, alphabet order and tensor ordering. The launcher uses batch 16 and seed 42 as reproduction defaults. The [training guide](../docs/fine-tuning/README.md) describes the historical configuration.
