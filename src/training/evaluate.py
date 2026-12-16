"""Evaluation entrypoint: test metrics, confusion matrix, per-class report.

The test split is touched only here, after model selection is finished, which
keeps it out of the training loop.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from src.data.dataset import create_dataloaders
from src.models.factory import build_model
from src.training.metrics import compute_metrics, top_k_accuracy
from src.utils.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.device import get_device
from src.utils.io import save_json

logger = logging.getLogger(__name__)


def _text_palette() -> tuple[int, int, int]:
    return (20, 30, 25)


def save_confusion_matrix_png(
    matrix: np.ndarray,
    class_names: list[str],
    path: str | Path,
    cell: int = 14,
    margin: int = 8,
) -> Path:
    """Render a confusion matrix as a PNG, normalised per row."""
    counts = np.asarray(matrix, dtype=np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    normalised = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)

    size = len(class_names) * cell + margin
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            value = float(normalised[row, column])
            shade = int(255 * (1.0 - value))
            colour = (shade, max(0, shade - 30), shade) if value > 0 else (245, 245, 245)
            draw.rectangle(
                [column * cell, row * cell, (column + 1) * cell - 1, (row + 1) * cell - 1],
                fill=colour,
            )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    return output


def save_history_png(history: list[Mapping[str, Any]], path: str | Path) -> Path | None:
    """Plot loss and accuracy curves as a simple PNG line chart."""
    if not history:
        return None
    width, height, pad = 640, 360, 40
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    epochs = len(history)

    def line(values: list[float], colour: tuple[int, int, int], top: float, bottom: float) -> None:
        points = []
        for index, value in enumerate(values):
            x = pad + index * (width - 2 * pad) / max(1, epochs - 1)
            y = top + (1 - (value - bottom) / max(1e-9, 1.0 - bottom)) * 120
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=colour, width=2)

    draw.rectangle([pad, pad, width - pad, pad + 120], outline=(200, 200, 200))
    line([float(record["train_accuracy"]) for record in history], (34, 120, 60), pad, 0.0)
    line([float(record["val_accuracy"]) for record in history], (200, 120, 30), pad, 0.0)
    draw.text(
        (pad, pad + 140), "train accuracy (green) / val accuracy (orange)", fill=_text_palette()
    )
    draw.rectangle([pad, pad + 170, width - pad, pad + 290], outline=(200, 200, 200))
    line([float(record["train_loss"]) for record in history], (34, 90, 160), pad + 170, 0.0)
    line([float(record["val_loss"]) for record in history], (170, 40, 60), pad + 170, 0.0)
    draw.text((pad, pad + 310), "train loss (blue) / val loss (red)", fill=_text_palette())

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    return output


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_config: Mapping[str, Any] | None = None,
    training_config: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on the test split and write report files.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    data_config = data_config or load_config("data")
    training_config = dict(training_config or load_config("training"))
    path = resolve_path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = get_device(str(training_config.get("device", "auto")))
    state = torch.load(path, map_location=device, weights_only=False)
    class_names = list(state["class_names"])
    model = build_model(
        architecture=state["architecture"],
        num_classes=len(class_names),
        pretrained=False,
        dropout=0.0,
    )
    model.load_state_dict(state["model_state"])
    model.to(device).eval()

    loaders, _, _ = create_dataloaders(data_config, training_config, splits=("test",))
    criterion = torch.nn.CrossEntropyLoss()
    targets: list[int] = []
    predictions: list[int] = []
    logits_batches: list[np.ndarray] = []
    total_loss = 0.0

    with torch.no_grad():
        for index, (images, labels) in enumerate(loaders["test"]):
            if max_batches is not None and index >= max_batches:
                break
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            count = labels.size(0)
            total_loss += float(criterion(logits, labels).item()) * count
            logits_batches.append(logits.cpu().numpy())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    logits_array = np.concatenate(logits_batches, axis=0) if logits_batches else np.zeros((0, 1))
    metrics = compute_metrics(targets, predictions, len(class_names), class_names)
    metrics["loss"] = round(total_loss / max(1, len(targets)), 4)
    metrics["top3_accuracy"] = round(top_k_accuracy(logits_array, targets, k=3), 4)
    metrics["architecture"] = state["architecture"]
    metrics["checkpoint"] = (
        str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)
    )

    destination = (
        resolve_path(output_dir)
        if output_dir
        else resolve_path("models/evaluation") / state["architecture"]
    )
    destination.mkdir(parents=True, exist_ok=True)

    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix_png(matrix, class_names, destination / "confusion_matrix.png")
    save_history_png(state.get("history", []), destination / "training_history.png")
    save_json(metrics, destination / "results.json")

    csv_lines = ["class_name,precision,recall,f1,support"]
    for row in metrics["per_class"]:
        csv_lines.append(
            f"{row['class_name']},{row['precision']},{row['recall']},{row['f1']},{row['support']}"
        )
    (destination / "per_class_metrics.csv").write_text(
        "\n".join(csv_lines) + "\n", encoding="utf-8"
    )

    try:
        import os

        # MLflow 3 refuses the local file store unless this opt-in is set.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        settings = load_config("training")
        experiment = settings.get("mlflow", {}).get("experiment_name", "plant-disease-detection")
        mlflow.set_tracking_uri(f"file:{resolve_path('mlruns')}")
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"evaluate-{state['architecture']}"):
            mlflow.log_metrics(
                {
                    "test_accuracy": metrics["accuracy"],
                    "test_f1_macro": metrics["f1_macro"],
                    "test_precision_macro": metrics["precision_macro"],
                    "test_recall_macro": metrics["recall_macro"],
                    "test_top3_accuracy": metrics["top3_accuracy"],
                    "test_loss": metrics["loss"],
                }
            )
            mlflow.log_artifacts(str(destination), artifact_path="evaluation")
    except Exception as exc:  # MLflow is optional
        logger.warning("MLflow evaluation logging skipped: %s", exc)

    logger.info(
        "Test accuracy %.4f | macro F1 %.4f | top-3 %.4f",
        metrics["accuracy"],
        metrics["f1_macro"],
        metrics["top3_accuracy"],
    )
    return metrics


def main() -> int:
    """CLI: evaluate ``models/checkpoints/<arch>_best.pt``."""
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    parser.add_argument(
        "--checkpoint", default=None, help="Defaults to the configured architecture"
    )
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_config = load_config("model")
    checkpoint = args.checkpoint or f"models/checkpoints/{model_config['architecture']}_best.pt"
    metrics = evaluate_checkpoint(checkpoint, max_batches=args.max_batches)
    print(
        json.dumps(
            {k: v for k, v in metrics.items() if k not in {"confusion_matrix", "per_class"}},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
