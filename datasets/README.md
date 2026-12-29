# Dataset tooling

[Dataset names, sources and split sizes](../training/README.md#dataset-sources) · [Crop preparation](../docs/fine-tuning/README.md)

Run `python -m datasets.preparation.validate` from the repository root to verify the committed validation lists offline. The [manifests](manifests/) record identifiers and hashes. Images and training archives are supplied separately.

- [Preparation](preparation/) stages BDD validation, constructs vehicle crops and assembles reviewed examples.
- [Hard-negative mining](hard_negative_mining/) finds plate-like details such as grille slots. Review candidates before assigning labels and restrict mining to the training split.
- [Synthetic OCR](../training/plate_recognition/generate.py) generates plate images from the shared layout library.

Install the `mining` extra alongside `inference` for Open Image Models and Hugging Face utilities. Historical collection jobs may download data or write crops. Run only the required module in a separate workspace.
