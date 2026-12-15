# Plant Disease Detection — Deep Learning & MLOps

End-to-end application that classifies plant leaf diseases from images, explains
each prediction with Grad-CAM, and serves the model through a FastAPI backend
with a React frontend. Built as an individual academic project with an MLOps
workflow (DVC, MLflow, Docker, GitHub Actions).

**Status:** project scaffolding complete — data pipeline, training, API and
frontend are implemented phase by phase (see [Roadmap](#roadmap)).

---

## Features (target)

- Upload a leaf image → predicted disease class + confidence score.
- Grad-CAM heatmap overlay explaining what the model looked at.
- 38-class PlantVillage classification (~54,305 images).
- CNN baseline vs. ResNet50 transfer learning (optional EfficientNet-B0).
- ONNX export for fast CPU/GPU inference via ONNX Runtime.
- Reproducible training: seeded runs, YAML configs, MLflow tracking, DVC data versioning.
- CI (lint + tests) on every push, containerized deployment.

## Architecture

```
┌───────────────────┐   POST /predict   ┌───────────────────────┐
│  React + Vite     │ ────────────────▶ │  FastAPI backend      │
│  (TypeScript)     │ ◀──────────────── │  ONNX Runtime         │
└───────────────────┘  JSON + Grad-CAM  └───────────────────────┘
                       PNG (base64)                ▲
                                                   │ models/exported/*.onnx
                                                   │ + class_names.json
┌──────────────────────────────────────────────────┴────────────────┐
│                     Offline ML pipeline (src/)                    │
│  data → preprocessing → training (PyTorch) → evaluation → ONNX    │
│  experiment tracking: MLflow · data/model versioning: DVC         │
└───────────────────────────────────────────────────────────────────┘
```

Design principles:

- The ML pipeline (`src/`) is fully independent from the API (`backend/`); they
  communicate only through the exported ONNX model and `class_names.json`.
- All hyperparameters live in `configs/*.yaml` — no hardcoded values in code.
- Training is configured for a 4 GB VRAM GPU (GTX 1650 Ti): small default batch
  size, AMP, backbone freezing warm-up, configurable image size and device.

## Repository layout

| Path | Responsibility |
|---|---|
| `src/data/` | Dataset download, preprocessing, PyTorch Dataset/DataLoader |
| `src/training/` | Training loop, evaluation, metrics |
| `src/models/` | CNN baseline, ResNet50 transfer learning, Grad-CAM |
| `src/utils/` | Config loading (`config.py`), reproducibility (`reproducibility.py`) |
| `backend/app/` | FastAPI app: routes, Pydantic schemas, prediction & explainability services |
| `backend/tests/` | API tests |
| `frontend/` | React + TypeScript + Vite UI (phase M7) |
| `configs/` | `data.yaml`, `model.yaml`, `training.yaml` — single source of truth |
| `data/` | Dataset (git-ignored, DVC-tracked) — see `data/README.md` |
| `models/` | Checkpoints & ONNX exports (git-ignored) — see `models/README.md` |
| `notebooks/` | Exploration only; production logic lives in `src/` |
| `scripts/` | Thin CLI entrypoints wired into `dvc.yaml` stages |
| `tests/` | Unit tests for the ML code and configs |
| `docker/` | Backend/frontend Dockerfiles |
| `.github/workflows/` | CI: Ruff lint + Pytest |

## Technology stack

| Layer | Tools |
|---|---|
| Deep learning | Python 3.12, PyTorch, Torchvision, ResNet50 / EfficientNet-B0, Grad-CAM (custom hooks) |
| Model serving | ONNX, ONNX Runtime |
| MLOps | DVC, MLflow, Git, GitHub Actions |
| Backend | FastAPI, Pydantic v2, Uvicorn |
| Frontend | React, TypeScript, Vite |
| Infra & QA | Docker, Docker Compose, Pytest, Ruff |

## Getting started

### 1. Python environment (3.12 required)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
:: PowerShell: .venv\Scripts\Activate.ps1
:: cmd.exe:    .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .      :: installs src/ and backend/ packages
```

> The project requires Python 3.12 (`requires-python = ">=3.12,<3.13"`). If 3.12
> is missing: `winget install -e --id Python.Python.3.12 --scope user`, then open
> a new terminal so the `py` launcher detects it. Run one command per line —
> `;` is not a separator in cmd.exe.

### 2. PyTorch installation

PyTorch is **not** in `requirements.txt` because the correct wheel depends on
the machine's CUDA setup. For the GTX 1650 Ti (Turing, 4 GB), install the CUDA
build once the driver/CUDA situation is confirmed:

```bash
# check your driver first
nvidia-smi

# CUDA 12.x build (recommended if the driver is recent enough)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# or CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

> Do not install the CUDA Toolkit manually; the pip wheels bundle what they need.
> If you use the GPU, note that `onnxruntime` (CPU) suffices for the API; swap to
> `onnxruntime-gpu` only if GPU inference is needed.

### 3. Configuration

```bash
copy .env.example .env          # then edit values
```

Edit `configs/data.yaml`, `configs/model.yaml`, `configs/training.yaml` as needed.

### 4. Verify the setup

```bash
ruff check .
pytest
```

## Dataset

PlantVillage (38 classes, ~54,305 images) is **not** committed.

- Place the raw archive/extracted folders under `data/raw/PlantVillage/`.
- Version data with DVC: `dvc init` (first time) then `dvc add data/raw`.
- See `data/README.md` for the expected layout.

## Reproducibility & experiment tracking

- Seeds: `configs/training.yaml:seed`, applied via `src.utils.reproducibility.seed_everything`.
- Configs: loaded with `src.utils.config.load_config("data" | "model" | "training")`;
  nested overrides via `deep_merge`.
- MLflow: settings in `mlflow.yaml` (`file:./mlruns` by default);
  `mlflow ui` to browse runs.
- DVC pipeline stages (`dvc.yaml`) are added as each script lands.

## Roadmap

| Phase | Scope |
|---|---|
| M1 | Data download, preprocessing, splits (DVC stage 1) |
| M2 | CNN baseline training + metrics |
| M3 | ResNet50 transfer learning + evaluation (optional EfficientNet-B0) |
| M4 | Grad-CAM implementation |
| M5 | ONNX export + ONNX Runtime validation |
| M6 | FastAPI backend (`/health`, `/predict` with Grad-CAM PNG) |
| M7 | React + TypeScript + Vite frontend |
| M8 | Dockerfiles + Compose, CI extensions, deployment notes |

## Hardware notes

Defaults in `configs/training.yaml` target 4 GB VRAM: `batch_size: 16`,
`amp: true`, frozen backbone for the first epochs, image size 224. If you hit
OOM, lower `batch_size`/`image_size` before touching the architecture.

## License

MIT — see `LICENSE`.