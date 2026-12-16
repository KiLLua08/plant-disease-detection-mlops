# Data

This directory holds the PlantVillage dataset. **No data is committed to Git.**

## Layout

```
data/
├── raw/        # extracted PlantVillage class folders (git-ignored)
└── processed/  # splits.json + class_names.json (git-ignored)
```

Expected raw layout:

```
data/raw/PlantVillage/
└── <class_name>/          # 38 class folders, e.g. Tomato___Late_blight
    └── *.JPG              # ~54,305 images in total
```

An extra nesting level (`data/raw/PlantVillage/PlantVillage/`,
`.../plantvillage dataset/color/`) is detected automatically.

## Commands

```powershell
# inspect: class counts, corrupted images, optional duplicate check
python -m src.data.inspect_dataset --check-duplicates

# build the stratified 70/15/15 split manifest
python -m scripts.preprocess_data
```

- `raw/` is immutable once downloaded; all derived files go to `processed/`.
- Splits come from `configs/data.yaml` (seed 42) and are written as relative
  paths in `data/processed/splits.json`.
- Dataset versioning is handled with DVC (`dvc add data/raw/PlantVillage`), not
  Git. See the root README for remote setup.
