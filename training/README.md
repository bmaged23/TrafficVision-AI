# Training and evaluating the four V5 components

**[Training recipes](../docs/fine-tuning/README.md)** · [Dataset sources](#dataset-sources) · [Why we chose these models](../docs/evaluation/README.md#model-selection)

Run modules from the repository root in an isolated environment after [installing the project](../README.md#develop-and-reproduce) with the inference and training extras. Start with the [runtime versions](../docker/requirements-v5.txt) and a compatible PyTorch build. Add `pycocotools` for vehicle metrics and `fast-plate-ocr[train]==1.1.0` for OCR. The inference container does not include this workspace.

| Stage | Implementation | Evidence |
| --- | --- | --- |
| Vehicle detection | [RF-DETR training and three-model scorer](vehicle_detection/workflow.py), reconstructed from the run settings | [Vehicle test](../docs/evaluation/README.md#model-selection) |
| Plate proposals | [Original V4 job](plate_detection/train.py), adapted for extracted files and a configurable output directory | [Matched crop test](../release/huggingface/cards/yolo26n-plate-detection.md) |
| Verification | [Original vertical experiment](../training/plate_verification/train_vertical.py) and [calibration](../evaluation/benchmarks/calibrate.py) | [Retention and replay](../docs/evaluation/README.md) |
| OCR | [Original synthetic generator](plate_recognition/generate.py) and [reconstructed CCT-S training, blending and scoring](plate_recognition/workflow.py) | [External and local tests](../docs/model-cards/plate-ocr-cct-s.md) |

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

Prepare RF-DETR COCO directories `train`, `valid` and `test` with `_annotations.coco.json` in each. Use bicycle, car, motorcycle, bus and truck in that order. Select the EMA checkpoint on validation. Set `BEST` to its path. Run each scorer on the same test directory.

```bash
python -m training.vehicle_detection.workflow train data/vehicles --output runs/vehicles
python -m training.vehicle_detection.workflow evaluate data/vehicles/test --model yolo
python -m training.vehicle_detection.workflow evaluate data/vehicles/test --model base
python -m training.vehicle_detection.workflow evaluate data/vehicles/test --model adapted --weights "$BEST"
```

The scorer reports five-class COCO AP, then collapses cars, buses and trucks into one category and counts matches at IoU 0.50 and confidence 0.25. It uses each RF-DETR checkpoint's configured inference resolution. Hardware, batching, preprocessing and library defaults may differ from the original two-T4 job.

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
python -m evaluation.benchmarks.calibrate --vertical
```

Keep the deployed weights separate. Use the [standalone trainer](../training/plate_verification/train.py) for a new labeled CSV without historical caches.

## OCR

Supply `models/model.yaml`, `models/plate.yaml` and `models/pretrained.keras` under `data/ocr`. Use CSV headers `image_path,plate_text` with paths relative to each CSV. The generator produces `labels.csv`. Map `file` to the image path and `text` to the reference when combining generated and real training rows. Use only real validation images.

```bash
python -m training.plate_recognition.generate --out data/ocr/synthetic --n 300000 --seed 1
python -m training.plate_recognition.workflow train data/ocr runs/ocr
python -m training.plate_recognition.workflow blend data/ocr/models/pretrained.keras "$EPOCH3" runs/blend.keras
for model in data/ocr/models/pretrained.keras "$EPOCH3" runs/blend.keras; do
  python -m training.plate_recognition.workflow evaluate "$model" data/ocr/models/plate.yaml data/ocr/test.csv
done
```

Set `EPOCH3` to the third-epoch EMA model. Use identical architectures, alphabet order and tensor ordering. The launcher uses batch 16 and seed 42 as reproduction defaults. The scorer compares complete strings per crop without merging visually similar characters. Repeat on each external set separately. The [training guide](../docs/fine-tuning/README.md) describes the historical configuration.
