# Data

This directory holds the PlantVillage dataset. **No data is committed to Git.**

## Layout

```
data/
├── raw/        # Original archive and extracted PlantVillage images
└── processed/  # Model-ready images and split manifests
```

Expected raw layout (as distributed by PlantVillage):

```
data/raw/PlantVillage/
└── <class_name>/          # 38 class folders, e.g. Tomato___Late_blight
    └── *.JPG              # ~54,305 images in total
```

## Conventions

- `raw/` is immutable once downloaded; all transforms are written to `processed/`.
- Dataset versioning is handled with DVC (`dvc add data/raw`), not Git.
- Splits (train/val/test) are generated from the seed and fractions in
  `configs/data.yaml` and stored as manifests under `data/processed/`.

Populate this directory with `python -m src.data.download` once phase M1 is
implemented. Do not download the dataset during project setup.