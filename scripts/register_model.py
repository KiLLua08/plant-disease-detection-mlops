"""MLflow Model Registry — Guide §5.3.

Loads the local ResNet50 checkpoint, rebuilds the model with the project
factory, logs it as a proper MLflow PyTorch model (``mlflow.pytorch.log_model``),
registers it as *model_name* in the Model Registry, and transitions the new
version to the **Production** stage.

Why the rewrite?  MLflow 3.x ``mlflow.register_model()`` strictly requires the
model to have been logged via ``mlflow.pytorch.log_model()`` (or an equivalent
flavour logger).  The previous version logged the raw ``.pt`` file with
``mlflow.log_artifact()``, which produces a plain file artifact — not a logged
model — so ``register_model()`` raised::

    MlflowException: Unable to find a logged_model with artifact_path checkpoint under run ...

This version loads the checkpoint locally, rebuilds the architecture, and logs
it correctly before registering.

Usage::

    python -m scripts.register_model
    python -m scripts.register_model --experiment "plant-disease-detection" \\
                                     --model-name "plant-disease-resnet50" \\
                                     --checkpoint "models/checkpoints/resnet50_best.pt"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Must be set BEFORE importing mlflow so the file-based tracking store is
# accepted without raising "MlflowException: ...MLFLOW_ALLOW_FILE_STORE...".
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults — match mlflow.yaml and the project's directory layout
# ---------------------------------------------------------------------------
EXPERIMENT_NAME = "plant-disease-detection"
REGISTERED_MODEL_NAME = "plant-disease-resnet50"
DEFAULT_CHECKPOINT = "models/checkpoints/resnet50_best.pt"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_tracking_uri() -> str:
    """Return the MLflow tracking URI, honouring the env var and mlflow.yaml."""
    import mlflow
    from src.utils.config import PROJECT_ROOT, load_yaml

    # Explicit env var wins
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri

    # Fall back to mlflow.yaml
    try:
        settings = load_yaml(PROJECT_ROOT / "mlflow.yaml")
        raw = settings.get("tracking_uri", "file:./mlruns")
        # Resolve relative file: URIs against the project root
        if raw.startswith("file:./"):
            return f"file:{PROJECT_ROOT / raw[7:]}"
        if raw.startswith("file:"):
            return raw
    except Exception as exc:  # mlflow.yaml absent or malformed — not fatal
        logger.warning("Could not read mlflow.yaml (%s); defaulting to file:./mlruns", exc)

    # Last resort: use whatever mlflow resolved on import
    return mlflow.get_tracking_uri()


def _load_checkpoint(checkpoint_path: str) -> dict:
    """Load and return the checkpoint dict, or exit with a clear message."""
    import torch
    from pathlib import Path

    path = Path(checkpoint_path)
    if not path.is_file():
        logger.error(
            "Checkpoint not found: %s\n"
            "Train the model first:\n"
            "  python -m scripts.train --arch resnet50",
            path.resolve(),
        )
        sys.exit(1)

    logger.info("Loading checkpoint from %s", path.resolve())
    # weights_only=False is required because the checkpoint stores class_names
    # and config dicts alongside the state dict.
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    return state


def _rebuild_model(state: dict):
    """Reconstruct the ResNet50 from the checkpoint metadata and load weights."""
    from src.models.factory import build_model, UnknownArchitectureError

    architecture = str(state.get("architecture", "resnet50"))
    num_classes   = int(state.get("num_classes", len(state.get("class_names", []))))

    if num_classes == 0:
        logger.error(
            "Cannot determine num_classes from checkpoint.  "
            "Keys present: %s",
            list(state.keys()),
        )
        sys.exit(1)

    logger.info("Rebuilding %s with %d classes…", architecture, num_classes)
    try:
        # pretrained=False  — we are loading our own weights, not ImageNet
        # dropout=0.0       — eval mode; dropout layers must match the saved graph
        #                     (the checkpoint stores the trained dropout value but
        #                      torch.nn.Dropout is inactive at eval() regardless)
        model = build_model(
            architecture=architecture,
            num_classes=num_classes,
            pretrained=False,
            dropout=float(state.get("config", {}).get("model", {}).get("dropout", 0.0)),
            freeze_backbone=False,
        )
    except UnknownArchitectureError as exc:
        logger.error("Model factory failed: %s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.error("Unexpected error building model: %s", exc)
        sys.exit(1)

    # The key used by train.py when saving the best checkpoint is "model_state"
    if "model_state" not in state:
        logger.error(
            "Checkpoint does not contain key 'model_state'.  "
            "Keys found: %s",
            list(state.keys()),
        )
        sys.exit(1)

    model.load_state_dict(state["model_state"])
    model.eval()
    logger.info("Weights loaded and model set to eval().")
    return model


def _ensure_registered_model(client, model_name: str) -> None:
    """Create the registered model entry if it does not exist yet."""
    import mlflow

    try:
        client.create_registered_model(
            name=model_name,
            description=(
                "ResNet50 fine-tuned on PlantVillage "
                "(15 classes — tomato, potato, pepper bell). "
                "Registered by scripts/register_model.py via mlflow.pytorch.log_model."
            ),
        )
        logger.info("Created registered model entry '%s'.", model_name)
    except mlflow.exceptions.MlflowException as exc:
        msg = str(exc)
        if "already exists" in msg.lower() or "RESOURCE_ALREADY_EXISTS" in msg:
            logger.info("Registered model '%s' already exists — a new version will be added.", model_name)
        else:
            raise


# ---------------------------------------------------------------------------
# Main registration logic
# ---------------------------------------------------------------------------

def register(experiment_name: str, model_name: str, checkpoint_path: str) -> None:
    import mlflow
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient

    tracking_uri = _resolve_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    logger.info("Tracking URI: %s", tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)

    # ── 1. Load checkpoint and rebuild model ────────────────────────────────
    state = _load_checkpoint(checkpoint_path)
    model = _rebuild_model(state)

    # ── 2. Collect metadata to log alongside the model ──────────────────────
    class_names   = state.get("class_names", [])
    image_size    = int(state.get("image_size", 224))
    architecture  = str(state.get("architecture", "resnet50"))
    num_classes   = int(state.get("num_classes", len(class_names)))

    # Pull test metrics from the training summary if available
    from pathlib import Path
    from src.utils.config import PROJECT_ROOT
    test_metrics: dict = {}
    summary_path = PROJECT_ROOT / "models" / "checkpoints" / f"{architecture}_training_summary.json"
    if summary_path.is_file():
        import json
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            test_metrics = summary.get("test_metrics", {})
        except Exception as exc:
            logger.warning("Could not read training summary: %s", exc)

    # ── 3. Start a new dedicated MLflow run and log the model properly ───────
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="model-registration") as run:
        run_id = run.info.run_id
        logger.info("Started MLflow run %s (experiment: %s)", run_id, experiment_name)

        # Log hyperparameters / metadata as params so they appear in the UI
        mlflow.log_params({
            "architecture":  architecture,
            "num_classes":   num_classes,
            "image_size":    image_size,
            "checkpoint":    str(Path(checkpoint_path).resolve()),
            "source":        "scripts/register_model.py",
        })

        # Log test metrics if we have them
        if test_metrics:
            mlflow.log_metrics({k: float(v) for k, v in test_metrics.items() if isinstance(v, (int, float))})
            logger.info("Logged test metrics: %s", test_metrics)

        # Log the class list as a JSON artifact
        import json
        mlflow.log_dict({"class_names": class_names}, "class_names.json")

        # MLflow 3.x defaults to serialization_format="pt2", which traces the
        # computation graph and requires the input_example to carry a TensorSpec
        # signature — a stricter contract than a plain torch.Tensor satisfies.
        # Without it the call raises:
        #   MlflowException: If `serialization_format` is set to 'pt2', then
        #   input_example is required … must be a numpy array or torch tensor.
        # or, when a plain tensor IS supplied:
        #   MlflowException: Unsupported signature type … must be specified using
        #   TensorSpec … set `serialization_format` to 'pickle'.
        #
        # Solution: use serialization_format="pickle", which serialises the model
        # with torch.save() (the same mechanism train.py uses) and accepts any
        # input_example without needing a TensorSpec signature.  This is the
        # valid alternative to "pt2" in MLflow 3.x (valid values: 'pickle'|'pt2').
        # We also switch from the deprecated `artifact_path` kwarg to `name`
        # (same string; MLflow 3.x uses it as the artifact path, so the downstream
        # f"runs:/{run_id}/model" URI stays correct).
        import torch

        # Build a single-image dummy tensor on CPU matching the stored image_size.
        # 3 = RGB channels; height and width both equal image_size.
        input_example = torch.randn(1, 3, image_size, image_size)

        logger.info("Logging PyTorch model (name='model', image_size=%d)…", image_size)
        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",                        # replaces deprecated artifact_path=
            input_example=input_example,         # satisfies the pt2/pickle contract
            serialization_format="pickle",       # avoids TensorSpec requirement of pt2
            pip_requirements=["torch", "torchvision"],
        )
        logger.info("Model logged successfully.")

    # ── 4. Register the logged model in the Model Registry ──────────────────
    _ensure_registered_model(client, model_name)

    model_uri = f"runs:/{run_id}/model"
    logger.info("Registering model URI '%s' as '%s'…", model_uri, model_name)
    version = mlflow.register_model(model_uri=model_uri, name=model_name)
    logger.info(
        "Registered as version %s (current stage: %s)",
        version.version,
        version.current_stage,
    )

    # ── 5. Transition to Production ──────────────────────────────────────────
    client.transition_model_version_stage(
        name=model_name,
        version=version.version,
        stage="Production",
        archive_existing_versions=True,  # older Production versions → Archived
    )
    logger.info(
        "Version %s of '%s' transitioned to Production.",
        version.version,
        model_name,
    )
    logger.info(
        "Done. View in the MLflow UI:\n"
        "  mlflow ui --backend-store-uri %s\n"
        "  → http://localhost:5000/#/models/%s",
        tracking_uri,
        model_name,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Load the local ResNet50 checkpoint, log it as a proper MLflow PyTorch "
            "model, register it, and transition it to Production."
        )
    )
    parser.add_argument(
        "--experiment",
        default=EXPERIMENT_NAME,
        help=f"MLflow experiment name  (default: {EXPERIMENT_NAME!r})",
    )
    parser.add_argument(
        "--model-name",
        default=REGISTERED_MODEL_NAME,
        help=f"Registered model name  (default: {REGISTERED_MODEL_NAME!r})",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"Path to the .pt checkpoint  (default: {DEFAULT_CHECKPOINT!r})",
    )
    args = parser.parse_args()
    register(args.experiment, args.model_name, args.checkpoint)


if __name__ == "__main__":
    main()
