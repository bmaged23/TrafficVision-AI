# M0 feasibility decisions

## Compute

Use Colab for data preparation, training, and benchmark runs. The verified profile is a Tesla T4 with 15,360 MiB VRAM, Python 3.13.16, and PyTorch 2.14.1+cu130. Accelerator and quota may vary by session. Use the local GTX 1660 Ti for integration and smoke tests.

## Vehicle detection

Compare the official YOLO11n and YOLO26n checkpoints on the frozen 10,000-image BDD100K mirror validation manifest. Both official checkpoints passed CUDA inference in Colab.

The upstream ETH archive host could not resolve for direct file requests. The pinned Hanshiya/bdd100k mirror exposes 10,000 unique annotated validation paths and a matching JPEG was downloaded and decoded. It is an E01 fallback with upstream BDD100K data terms. Report the exact mirror revision and label schema. The mirror has not been verified byte-for-byte against Detection 2020 labels.

Compare the shared vehicle classes car, truck, bus, motorcycle and bicycle. Exclude unsupported labels such as other vehicle and trailer from shared-class scoring and record their coverage.

## Plate detection and recognition

Start feasibility work with Spanish plates from UC3M-LP and keep Brazil provisional pending licensed access. Country and layout can return unknown. Keep registration category separate from appearance. The UC3M-LP training partition has masked plate identifiers, so it supports localization checks and evaluation on annotated OCR characters. Full-string OCR accuracy requires a source with complete ground truth. The masked identifiers cannot establish vehicle or session grouping. The university lab also reports modifying vehicle color, so the dataset is unsuitable for a color-accuracy benchmark.

The publisher-linked UC3M-LP Zenodo archive matched its MD5. Its published test partition stays reserved for final evaluation. The visual screen flagged one candidate across the official development and test partitions. Exclude the development-side image, leaving 1,579 images for provisional plate validation. Keep the 395-image test partition intact. Roboflow LPR v11 is a candidate training source. Its published splits are rejected for evaluation after byte-identical and visual cross-split matches. Use a single plate bounding-box class for E02.

The pretrained plate baseline candidate is the pinned MorseTechLab YOLO11n ONNX artifact. It was trained on Roboflow LPR, so evaluate it only on an independently screened manifest. Compare it with a custom fine-tuned YOLO26n on the same permitted validation samples.

Initial OCR candidates are PaddleOCR `latin_PP-OCRv5_mobile_rec`, docTR `crnn_mobilenet_v3_small`, and the plate-specific FastPlateOCR `cct-xs-v2-global-model`. Preserve them as candidates until runtime, vocabulary, artifact terms, and training provenance are checked.

## Additional benchmark sources

- **Speed.** UTFPR Vehicle Speed Measurement is a research fallback if BrnoCompSpeed access remains unavailable. The author page lists five video/XML pairs and offers research use with citation. We downloaded a sample XML with 119 vehicle records and 111 speed records and verified the matching H.264 prefix. The author's code includes lane geometry and calibration matrices. Frame timing, metric scale, and complete clip integrity still need validation. [Author dataset](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/) · [Calibration assets](https://github.com/dluvizon/vehicle-dsm/tree/master/dataset) · [Probe](../experiments/m0/utfpr-speed-probe.json)
- **Full-string OCR.** The author's CCPD2019 endpoint returned the expected XZ archive prefix. CCPD is a candidate for Chinese-plate OCR and robustness only. A complete archive, applicable data terms, and grouped splits need verification. Spanish full-string ground truth is still open. [Author repository](https://github.com/detectRecog/CCPD) · [Probe](../experiments/m0/ccpd-access-probe.json)
- **Color and temporal fusion.** UFPR-VCR and UFPR-SR-Plates require signed research access. LPLCv2 offers Brazilian plate text, vehicle colors, and camera IDs under an applicant-only academic research agreement, so it remains gated as well. [UFPR-VCR](https://github.com/Lima001/UFPR-VCR-Dataset) · [UFPR-SR-Plates](https://github.com/valfride/UFPR-SR-Plates) · [LPLCv2](https://github.com/UFPR-IPASP-PR/LPLCv2-Dataset)

## Scoped evaluation and deferred gates

- The initial evaluation covers E01 vehicle detection and E02 plate detection. The vehicle and plate validation image lists are frozen. Verify provenance and use the exact BDD100K mirror revision and pinned index in the vehicle results.
- Confirm plate and session grouping for confirmatory evaluation beyond the image-level overlap screen. Keep the published UC3M-LP test labels unused for development.
- Defer full-string OCR, calibrated speed, color, temporal plate tracking, and exhaustive ablations for this round. Those evaluations require eligible data. The Brazilian research datasets and UFPR-VCR have restricted access. BrnoCompSpeed access and use terms remain open.
- Verify the actual Colab runtime before running baselines or training. Freeze detector quality, latency, memory, and search budgets after the pilot, before final testing.

## Evidence

- [Colab environment](../experiments/m0/colab-environment.json)
- [Vehicle checkpoint smoke test](../experiments/m0/colab-detector-checkpoints.json)
- [BDD100K mirror access](../experiments/m0/bdd100k-mirror-probe.json)
- [UC3M-LP archive and annotation audit](../experiments/m0/uc3m-archive-audit.json)
- [Roboflow and UC3M-LP exact overlap](../experiments/m0/roboflow-uc3m-exact-overlap.json)
- [Roboflow and UC3M-LP reduced-resolution visual screen](../experiments/m0/roboflow-uc3m-visual-screen.json)
- [Frozen BDD100K mirror validation list](../data/manifests/bdd100k-mirror-validation.json)
- [Provisional UC3M-LP validation list](../data/manifests/uc3m-lp-plate-validation.json)
- [UC3M-LP development-side exclusion](../experiments/m0/uc3m-validation-exclusions.json)
- [Proposed E01 comparison configuration](../configs/e01-vehicle-baseline.json)
- [Roboflow exact overlap](../experiments/m0/roboflow-v11-split-audit.json)
- [Roboflow visual overlap](../experiments/m0/roboflow-v11-similarity-audit.json)
- [Pretrained plate detector smoke test](../experiments/m0/plate-checkpoint-probe.json)

## Sources

- [BDD100K data terms](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)
- [BDD100K validation mirror](https://huggingface.co/datasets/Hanshiya/bdd100k)
- [UC3M-LP Zenodo archive](https://zenodo.org/records/17152029)
- [UC3M-LP university record](https://doi.org/10.21950/OS5W4Z)
- [UC3M lab note on anonymization](https://lsi.uc3m.es/2023/12/22/uc3m-lp-a-new-open-source-dataset/)
- [MorseTechLab model card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)
- [PaddleOCR Latin recognition](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html)
- [docTR recognition models](https://mindee.github.io/doctr/models/recognition.html)
- [FastPlateOCR models](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/)
