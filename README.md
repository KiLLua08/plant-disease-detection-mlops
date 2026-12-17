# Plant Disease Detection — Deep Learning, Transfer Learning & Grad-CAM

An end-to-end academic project that classifies plant leaf images into 15
PlantVillage classes (scoped to tomato, potato, and pepper — the 3 highest-value
crops within a 4 GB VRAM budget), explains every prediction with Grad-CAM, and
serves the result through a FastAPI backend and a React frontend. The offline
pipeline is reproducible and tracked with MLflow and DVC.

> **Status.** Trained ResNet50 weights are present in `models/checkpoints/`.
> The API starts fully operational when the ONNX export exists alongside the
> checkpoint. Run `python -m scripts.export_onnx` once after training to produce
> `models/exported/resnet50.onnx`. Docker and DVC remote storage are configured;
> see [Section 17](#17-docker-deployment) and [Section 13](#13-dvc-usage).

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Problem statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset](#4-dataset)
5. [Architecture](#5-architecture)
6. [Technology stack](#6-technology-stack)
7. [Installation](#7-installation)
8. [Dataset setup](#8-dataset-setup)
9. [Training](#9-training)
10. [Evaluation](#10-evaluation)
11. [Grad-CAM explained](#11-grad-cam-explained)
12. [MLflow usage](#12-mlflow-usage)
13. [DVC usage](#13-dvc-usage)
14. [ONNX export and inference](#14-onnx-export-and-inference)
15. [Backend](#15-backend)
16. [Frontend](#16-frontend)
17. [Docker deployment](#17-docker-deployment)
18. [Tests and CI](#18-tests-and-ci)
19. [Limitations](#19-limitations)
20. [Future improvements](#20-future-improvements)

---

## 1. Project overview

A user uploads a photo of a leaf. The system preprocesses it (resize 224×224,
ImageNet normalisation), runs a ResNet50 fine-tuned on PlantVillage, and returns
the most likely disease class, the confidence score and the top-5 classes. On
request it also produces a Grad-CAM heatmap that shows which parts of the leaf
drove the decision.

Two models are implemented:

| Model | Purpose |
|---|---|
| `BaselineCNN` | Small CNN trained from scratch — the reference point |
| `ResNet50` | ImageNet transfer learning + fine-tuning — the main model |

The offline pipeline lives in `src/` and never imports FastAPI. The backend only
consumes exported artifacts (`*.onnx`, `class_names.json`, `*_best.pt`).

## 2. Problem statement

Plant diseases reduce yield and are often identified late because visual
diagnosis requires expertise. A camera-based classifier can give a fast first
opinion. Two problems must be solved together:

1. **Accuracy** — 38 fine-grained classes with visually similar symptoms.
2. **Trust** — a black-box answer is not usable by a farmer or an examiner, so the
   model must show *where* it looked.

## 3. Objectives

- Build a reproducible data pipeline (discovery, validation, stratified split).
- Compare a from-scratch CNN with ResNet50 transfer learning.
- Report accuracy, macro precision/recall/F1, per-class metrics and a confusion
  matrix on a held-out test set.
- Explain predictions with real Grad-CAM gradients (no fake heatmaps).
- Serve the model with FastAPI and ONNX Runtime, without reloading it per request.
- Provide a responsive React UI with upload, preview, confidence, top-k and
  Grad-CAM.
- Add MLOps: MLflow tracking, DVC pipeline, GitHub Actions CI, Docker Compose.
- Export the model to ONNX and verify numerical parity with PyTorch.

## 4. Dataset

[PlantVillage on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) —
15 classes across 3 high-value crops (tomato, potato, pepper bell), ≈18,000
leaf images. We scoped to these 3 crops within the 4 GB VRAM budget; the pipeline
is architecture-agnostic and scales to 38 classes unchanged. Class folders follow
the `Plant___Condition/` naming convention.

Expected layout:

```
data/raw/PlantVillage/
├── Pepper__bell___Bacterial_spot/
├── Pepper__bell___healthy/
├── Potato___Early_blight/
├── Potato___Late_blight/
├── Potato___healthy/
├── Tomato_Bacterial_spot/
├── Tomato_Early_blight/
└── ... (15 folders total)
```

Splits are **stratified** (70 / 15 / 15, seed 42): each class is shuffled with a
seeded RNG derived from `seed + class name`, so the split is reproducible and
independent of file ordering. Images that Pillow cannot decode are dropped and
listed in `data/processed/splits.json`.

**Duplicates.** Exact duplicates can be counted with
`python -m src.data.inspect_dataset --check-duplicates` (MD5 over a sample).
PlantVillage is known to contain near-duplicate leaves from the same plant;
this project does **not** perform perceptual de-duplication, so a small amount of
train/test leakage is possible. This is a documented limitation, not a hidden one.

## 5. Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline ML pipeline (src/)"]
        RAW[data/raw/PlantVillage] --> PRE[preprocessing.py<br/>validate + stratified split]
        PRE --> SPLITS[data/processed/splits.json]
        SPLITS --> DS[dataset.py<br/>augment + normalise]
        DS --> TRAIN[train.py<br/>CNN / ResNet50]
        TRAIN --> CKPT[models/checkpoints/*.pt]
        CKPT --> EVAL[evaluate.py<br/>metrics + plots]
        CKPT --> ONNX[onnx_export.py<br/>validate parity]
        TRAIN -.-> MLF[(MLflow)]
        EVAL -.-> MLF
        PRE -.-> DVC[(DVC)]
    end

    subgraph Serving["Serving"]
        ONNX --> API[FastAPI backend<br/>ONNX Runtime]
        CKPT --> API
        API --> UI[React + Vite<br/>TypeScript]
    end
```

Data flow for one prediction:

```mermaid
sequenceDiagram
    participant U as Browser
    participant F as React frontend
    participant A as FastAPI
    participant S as PredictionService
    participant G as GradCAM
    U->>F: choose leaf photo
    F->>A: POST /predict (multipart)
    A->>S: decode + resize 224 + normalise
    S->>S: ONNX Runtime (or torch) inference
    S-->>A: top-k classes + confidence
    A-->>F: JSON
    F->>A: POST /predict/explain
    A->>S: predict
    A->>G: gradients of predicted class at layer4
    G-->>A: heatmap overlay (PNG base64)
    A-->>F: prediction + image
    F-->>U: result card + heatmap
```

## 6. Technology stack

| Layer | Tools |
|---|---|
| Deep learning | Python 3.12, PyTorch, Torchvision, ResNet50, custom Grad-CAM |
| Data | Pillow, NumPy, PyYAML, PyTorch DataLoader |
| Model serving | ONNX, ONNX Runtime, FastAPI, Pydantic v2, Uvicorn |
| Frontend | React 18, TypeScript, Vite, **TailwindCSS** |
| MLOps | MLflow, DVC, Git, GitHub Actions, Docker Compose |
| Quality | Pytest (67 tests), Ruff |

### Repository layout

```
configs/              data.yaml, model.yaml, training.yaml (single source of truth)
src/data/             download.py, preprocessing.py, dataset.py, inspect_dataset.py
src/models/           cnn.py, resnet.py, factory.py, gradcam.py
src/training/         train.py, evaluate.py, metrics.py
src/export/           onnx_export.py
src/utils/            config.py, device.py, io.py, reproducibility.py
backend/app/          main.py, config.py, api/routes.py, schemas/, services/
backend/tests/        API tests
frontend/             React + TypeScript + Vite app
scripts/              thin CLIs used by dvc.yaml
tests/                ML unit tests
docker/               backend.Dockerfile, frontend.Dockerfile, nginx.conf
.github/workflows/    CI (lint, config validation, tests, frontend build)
data/, models/        dataset and artifacts (git-ignored)
```

## 7. Installation

Requires **Python 3.12** and Node 20+ (only for the frontend).

### 7.1 Python environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1     # cmd.exe: .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

Linux/macOS:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
```

`requirements.txt` deliberately **excludes** PyTorch: the right wheel depends on
your CUDA driver.

### 7.2 PyTorch for the GTX 1650 Ti (4 GB, Turing)

```powershell
nvidia-smi                    # check the driver version first
# CUDA 12.x wheel (recommended with a recent driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# CPU-only machine / CI
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Do **not** install the CUDA Toolkit manually — the pip wheel bundles the runtime.
Check what was detected:

```powershell
python -c "from src.utils.device import device_info; print(device_info('auto'))"
```

If CUDA is not visible the code silently falls back to CPU (`device: auto`).

### 7.3 Environment variables

```powershell
Copy-Item .env.example .env
```

Only the backend/frontend read `.env`; the training scripts read `configs/*.yaml`.

## 8. Dataset setup

```powershell
# Option A: download from the Kaggle website, then extract into data/raw/PlantVillage
# Option B: Kaggle CLI
pip install kaggle
kaggle datasets download -d emmarex/plantdisease -p data/raw --unzip
# Option C: kagglehub (needs credentials too)
python -m scripts.download_data --download
```

Then inspect and prepare the splits:

```powershell
python -m src.data.inspect_dataset --check-duplicates
python -m scripts.preprocess_data
```

Outputs `data/processed/splits.json` (relative paths, seed, fractions, counts,
corrupted images) and `data/processed/class_names.json`.

## 9. Training

```powershell
# 1) CNN baseline (fast reference model)
python -m scripts.train --arch baseline_cnn

# 2) ResNet50 transfer learning (main model)
python -m scripts.train --arch resnet50

# Useful options
python -m scripts.train --arch resnet50 --epochs 10 --batch-size 8
python -m scripts.train --arch resnet50 --device cpu
python -m scripts.train --arch resnet50 --resume models/checkpoints/resnet50_last.pt
python -m scripts.train --arch resnet50 --max-batches 20   # smoke test
```

Defaults (`configs/training.yaml`): AdamW lr 3e-4, weight decay 1e-4, batch 16,
224×224, cosine schedule, 20 epochs, early stopping on `val_loss` (patience 5),
AMP **only when CUDA is available**. ResNet50 starts with a frozen backbone for
3 epochs (head only), then unfreezes everything and rebuilds the optimizer.

Saved artifacts:

```
models/checkpoints/resnet50_best.pt          # best validation checkpoint + config + class names
models/checkpoints/resnet50_last.pt          # resumable state (model + optimizer + epoch)
models/checkpoints/resnet50_history.json     # per-epoch metrics
models/checkpoints/resnet50_training_summary.json
```

Model selection uses **validation loss only**. The test split is evaluated after
training and never used for checkpoint choice.

### Memory tips for 4 GB VRAM

1. `batch_size: 8` (config), then 2. `image_size: 160`, then 3. keep the backbone
frozen longer (`freeze_epochs: 5`). AMP is on by default on GPU.

## 10. Evaluation

```powershell
python -m scripts.evaluate --checkpoint models/checkpoints/resnet50_best.pt
```

Writes to `models/evaluation/resnet50/`:

- `results.json` — accuracy, macro precision/recall/F1, top-3 accuracy, loss,
  per-class rows, confusion matrix.
- `per_class_metrics.csv` — one row per class.
- `confusion_matrix.png` — row-normalised colours.
- `training_history.png` — loss/accuracy curves.

Metrics are implemented in `src/training/metrics.py` with NumPy only (no
scikit-learn), so they are easy to unit-test and to explain.

## 11. Grad-CAM explained

Grad-CAM (Selvaraju et al., 2017) answers: *which spatial regions of the feature
map contributed to class c?*

1. Forward-pass the image and keep the activations `A` of the last
   convolutional stage (`layer4` for ResNet50 → `7×7×2048`).
2. Take the score of the predicted class and backpropagate. The gradient
   `dY_c / dA` has the same shape as `A`.
3. Average each gradient channel over space → one weight per channel:
   `α_k = mean(∂Y_c/∂A_k)`.
4. Weighted sum of activations, rectified:
   `L = ReLU(Σ_k α_k · A_k)`.
5. Normalise to `[0, 1]`, upsample to the image size, colourise (jet-like) and
   blend with the original image (`alpha = 0.45`).

Why ReLU? It keeps only the features that *support* the class; negative evidence
is discarded. Why the last layer? It has the largest receptive field and the
most semantic features, at the cost of a coarse map (7×7 for ResNet50 at 224 px).

Implementation: `src/models/gradcam.py` (forward + full-backward hooks, no extra
package). The API service is `backend/app/services/explainability.py`. Grad-CAM
needs a **PyTorch checkpoint** (ONNX has no portable gradient extraction here),
so `/predict/explain` returns 503 if only the ONNX file exists.

## 12. MLflow usage

```powershell
mlflow ui --backend-store-uri file:./mlruns     # http://localhost:5000
```

Training logs parameters (architecture, lr, batch size, freeze schedule, seed),
per-epoch metrics (`train_loss`, `val_loss`, `train_accuracy`, `val_accuracy`,
`lr`), the best checkpoint and the history file. Evaluation logs test metrics
and the evaluation folder. Settings live in `mlflow.yaml`; disable with
`--no-mlflow` or `mlflow.enabled: false`. If MLflow is missing, training prints a
warning and continues.

## 13. DVC usage

```powershell
pip install dvc
git init                 # if the project is not a git repository yet
dvc init
dvc add data/raw/PlantVillage
dvc repro                # preprocess -> train -> evaluate -> export
dvc metrics show
dvc plots show models/evaluation/resnet50/confusion_matrix.png
```

`dvc.yaml` declares the four stages with their dependencies, parameters, outputs,
metrics and plots. The raw dataset and checkpoints are git-ignored; DVC tracks
them instead of Git.

**Remote storage is not configured.** With no remote, `dvc push` fails by design.
To add one:

```powershell
dvc remote add -d storage s3://your-bucket/plantvillage   # or a local folder
dvc push
```

A local folder is enough for a demo: `dvc remote add -d storage D:\dvc-store`.

## 14. ONNX export and inference

```powershell
python -m scripts.export_onnx
```

Steps performed by `src/export/onnx_export.py`:

1. Load the checkpoint, rebuild the architecture, load weights, `eval()`.
2. `torch.onnx.export` with opset 17 and a **dynamic batch** dimension.
3. `onnx.checker.check_model` — graph validity.
4. Run ONNX Runtime on the same random input (batch 2) as PyTorch.
5. Compare shapes, maximum absolute difference and predicted classes.

Report (`models/exported/export_report.json`) contains opset, file size, shapes,
`max_abs_diff`, `prediction_agreement`, and the ONNX Runtime / torch versions.
The class list is written to `models/exported/class_names.json`.

Inference with ONNX Runtime:

```python
import numpy as np, onnxruntime as ort
from PIL import Image
from src.data.preprocessing import prepare_image_array

session = ort.InferenceSession("models/exported/resnet50.onnx")
image = Image.open("leaf.jpg")
batch = prepare_image_array(image, 224)
logits = session.run(None, {"input": batch})[0]
```

The API uses exactly this path when the ONNX file exists.

## 15. Backend

```powershell
uvicorn backend.app.main:app --reload --port 8000
# docs: http://localhost:8000/docs
```

| Method | Path | Description |
|---|---|---|
| GET | `/health` | status, whether a model is loaded, backend, class count |
| GET | `/model/metadata` | architecture, backend, class names, validation metrics |
| GET | `/classes` | alias for `/model/metadata` — returns class names only (503 if no model) |
| POST | `/predict` | multipart `file` (+ optional `?top_k=`) → class, confidence, top-k |
| POST | `/predict/visualize` | same input → prediction + Grad-CAM PNG (base64 data URI) |
| POST | `/predict/explain` | alias for `/predict/visualize` — kept for backward compatibility |

Example:

```bash
curl "http://localhost:8000/model/metadata"
curl -X POST "http://localhost:8000/predict" -F "file=@leaf.jpg"
curl -X POST "http://localhost:8000/predict/visualize?top_k=3" -F "file=@leaf.jpg"
```

```json
{
  "predicted_class": "Tomato___Late_blight",
  "class_index": 28,
  "confidence": 0.9431,
  "top_predictions": [{ "class_name": "Tomato___Late_blight", "confidence": 0.9431 }],
  "model": { "architecture": "resnet50", "backend": "onnx", "num_classes": 38,
             "image_size": 224, "device": "cpu" },
  "processing_time_ms": 41.7
}
```
*(Shape of the response. The numbers are an illustration, not a recorded run.)*

Validation and errors: only JPEG/PNG/WEBP/BMP (`415`), max 10 MB (`413`), empty
file (`400`), undecodable image (`400`), missing file field (`422`), no model
(`503`), unexpected failure (`500` with a generic message). The model is loaded
once during the lifespan startup; CORS origins come from `CORS_ORIGINS`.

## 16. Frontend

```powershell
cd frontend
npm install
npm run dev        # http://localhost:5173
npm run build      # production bundle in frontend/dist
```

`VITE_API_URL` (default `http://localhost:8000`) selects the API. Screens: header
with API status badge, tabbed image input (drag-and-drop upload, sample gallery
with 4 pre-loaded leaf images for 1-click testing, webcam capture), prediction
card with animated confidence bars and dual client/server latency display,
Grad-CAM panel with original image next to the heatmap, model information card
with live metadata and validation metrics. Built with **TailwindCSS**, React 18,
TypeScript, Vite.

## 17. Docker deployment

> Configured and reviewed, **not executed** where this project was assembled
> (no Docker daemon available). Run `docker compose config` before your demo.

```powershell
docker compose up --build       # frontend :3000, backend :8000
docker compose --profile tracking up mlflow   # optional MLflow UI on :5000
docker compose down
```

The backend image installs CPU PyTorch + ONNX Runtime and mounts
`models/exported` and `models/checkpoints` read-only; artifacts are never baked
into the image. The frontend is built with `VITE_API_URL` and served by nginx
with SPA fallback. Both services have health checks; the frontend waits for the
backend to become healthy.

## 18. Tests and CI

```powershell
ruff check .
ruff format --check .
pytest -q
```

67 tests, all CPU-only, no PlantVillage download:

| File | Covers |
|---|---|
| `tests/test_config.py` | config loading, errors, deep merge, required sections |
| `tests/test_data.py` | PlantVillage constants, split fractions, paths |
| `tests/test_preprocessing.py` | class discovery, corrupted images, stratified split, manifest |
| `tests/test_dataset.py` | transforms, Dataset shapes, label mapping |
| `tests/test_models.py` | output dimensions, freeze/unfreeze, factory, Grad-CAM layer |
| `tests/test_metrics.py` | accuracy, confusion matrix, macro precision/recall/F1, top-k |
| `tests/test_gradcam.py` | real gradients, map shape/range, overlay size, hook cleanup |
| `tests/test_export.py` | ONNX file, checker, dynamic batch, PyTorch parity |
| `backend/tests/test_api.py` | health, classes, prediction contract, top-k, 400/413/415/422/503, Grad-CAM response |

The API tests run a real request through a *randomly initialised* tiny checkpoint,
so they validate behaviour and shapes — never model quality.

CI (`.github/workflows/ci.yml`): Ruff lint + format check, YAML validation,
import checks, `pytest`, and a separate frontend build job. No GPU, no dataset.

## 19. Limitations

- **No trained weights or metrics are shipped.** The numbers in the docs are
  response examples, not results. You must train to obtain real metrics.
- Training on 54k images for 20 epochs on a GTX 1650 Ti takes hours; reduce
  epochs/batch size or use a subset for a quick demo.
- Exact-duplicate checking is optional and samples up to 4,000 files; PlantVillage
  contains near-duplicates that are not detected, so test scores may be slightly
  optimistic.
- Grad-CAM is coarse (7×7 grid for ResNet50 at 224 px) and is not a segmentation.
- Grad-CAM requires the PyTorch checkpoint; ONNX alone gives predictions only.
- ONNX export is validated on CPU with random inputs, not on the full test set.
- DVC has no remote configured; Docker Compose was not run in the build
  environment. No model monitoring or automatic deployment is implemented.
- Only two architectures are implemented (no EfficientNet comparison).

## 20. Future improvements

- EfficientNet-B0 / MobileNetV3 comparison with the same protocol.
- Quantised ONNX (INT8) and TensorRT for edge devices.
- Perceptual duplicate detection and grouped splitting to remove leakage.
- Test-time augmentation and calibrated confidences (temperature scaling).
- Model monitoring (prediction drift, confidence distribution) and a database of
  past predictions.
- Grad-CAM++ / Score-CAM comparison, and segmentation masks from PlantSeg.
- Deployment to a cloud host with an HTTPS API and object storage for DVC.

---

## Quick demo script (for the oral defence)

```powershell
# 0) once
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt; pip install --no-deps -e .

# 1) data (after downloading PlantVillage manually)
python -m src.data.inspect_dataset
python -m scripts.preprocess_data

# 2) models
python -m scripts.train --arch baseline_cnn
python -m scripts.train --arch resnet50

# 3) evaluation + export
python -m scripts.evaluate
python -m scripts.export_onnx

# 4) serve
uvicorn backend.app.main:app --port 8000
cd frontend; npm install; npm run dev
```

Talking points: why transfer learning (small dataset per class, ImageNet
features), why freeze-then-unfreeze (4 GB VRAM, avoid destroying pretrained
weights with a large early gradient), why macro-F1 (class imbalance), why the
test split stays untouched (no optimistic bias), what Grad-CAM shows and what it
does not prove (localisation evidence, not causality), and why ONNX (runtime
independence, faster CPU inference).

## License

MIT — see [LICENSE](LICENSE).
