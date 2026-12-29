---
pipeline_tag: object-detection
tags:
- traffic
- vehicle-detection
- license-plate-detection
- ocr
- rfdetr
- yolo
---

# TrafficVision V5 frozen baseline

The [public plate models](https://huggingface.co/bola23/trafficvision-plate-v5/tree/4ab014df02e4c1923a6d5efe90d145aff67d78b3) include the metadata-stripped V4 detector and exact V5 verifier. The original seven-file bundle remains private. Use the original detector for byte-level manifest verification.

V5 detects and tracks vehicles, proposes plate boxes inside those tracks, filters proposals with a MobileNetV3 Small verifier and temporal recovery, and runs Latin-script OCR on accepted crops at least 25 pixels wide. This is a research baseline for traffic videos with authorized access.

| Component | Frozen asset |
| --- | --- |
| Vehicle detection | Fine-tuned RF-DETR Medium, using five road-user classes |
| Plate proposals | V4 fine-tuned Ultralytics YOLO26n, using vehicle crops |
| Plate verifier | MobileNetV3 Small ImageNet initialization, with a binary linear head |
| Plate recognition | FastPlateOCR CCT-S v2 global, 70% fine-tuned plus 30% original weights |
| OCR initialization | FastPlateOCR fine-tuning checkpoint, model configuration, and plate preprocessing configuration |

The recovery threshold is 0.13802316784858704, with history weight 0.55, maximum gap 2 frames, and maximum jump 0.15 in normalized vehicle coordinates. The accompanying `v5-manifest.json` records exact sizes and SHA-256 values for the seven runtime assets and the frozen source/configuration. It records hashes of two private evaluation CSVs for provenance. Those CSVs are excluded from the model bundle.

## Reproduce the baseline

Use the matching TrafficVision AI source checkout and the documented runtime environment. Run these commands from its root.

```bash
python scripts/release/v5_artifacts.py restore --source /path/to/verified-v5-bundle
python scripts/release/v5_artifacts.py verify
python scripts/annotate_traffic_v5.py /path/to/input.mp4 /path/to/annotated.mp4
```

For a public Hub release authorized to distribute these exact bytes, install `huggingface_hub` and replace the local restore command with the command below. Substitute the repository name and its full commit SHA. The helper uses that fixed revision and the source checkout's trusted manifest to verify each asset before restoring it.

```bash
python scripts/release/v5_artifacts.py restore --repo-id OWNER/NAME --revision FULL_COMMIT_SHA
```

## Limitations

Performance depends on the camera angle, lighting, crop size, legibility, and local plate format. Small, blurred, distant, occluded, or non-Latin plates can be missed or misread. The temporal gate can suppress fleeting true detections and preserve consistent false detections. Automatic plate readings and overlays require human verification. Use footage and outputs under appropriate permissions and handle visible plate identifiers and OCR logs as sensitive data.

## Distribution review

| Component | Points to resolve before public upload |
| --- | --- |
| RF-DETR vehicle detector | Record the required notices for the Apache-2.0 base. Review the fine-tuning corpus, including documented non-commercial sources such as MIO-TCD and nuImages. The original PyTorch archive includes training metadata, local/cloud paths, and optimizer-related records. |
| Ultralytics V4 plate detector | Confirm the Ultralytics AGPL-3.0 corresponding-source obligations or applicable enterprise rights and the terms of each training source. The original PyTorch archive stores Ultralytics model objects, training summaries, and local/cloud paths. |
| V5 verifier | Review rights for the ImageNet-initialized weights and the development footage/derived crop labels used by the verifier. Static inspection identified tensor/container pickle imports and zero recognizable local/cloud path strings. |
| OCR assets | Preserve FastPlateOCR MIT notices for upstream work and verify the rights of all fine-tuning inputs and derivative weights. The two Keras archives include custom-layer references and serialized config. Narrow archive inspection found zero recognizable local/cloud path strings in Keras configuration and OCR YAML files. |

Keep the exact-byte research bundle in approved private storage while this review is open. Prepare metadata-minimized exports for public distribution where needed, verify inference parity, and issue a new manifest with new hashes for changed bytes. Verify all redistributed notices, corresponding source, and artifact-specific grants before assigning a license to a Hub release. Static archive inspection has limited coverage. PyTorch pickle archives should only be loaded from a trusted source.

[RF-DETR upstream](https://github.com/roboflow/rf-detr) · [Ultralytics terms](https://www.ultralytics.com/license) · [FastPlateOCR MIT terms](https://github.com/ankandrew/fast-plate-ocr/blob/master/LICENSE) · [FastPlateOCR weights statement](https://github.com/ankandrew/fast-plate-ocr/issues/98) · [Hugging Face pickle scanning](https://huggingface.co/docs/hub/security-pickle)

