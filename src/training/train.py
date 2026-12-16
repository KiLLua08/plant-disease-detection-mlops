"""Training entrypoint: CNN baseline and ResNet50 transfer learning.

Run with::

    python -m src.training.train --arch resnet50
    python -m src.training.train --arch baseline_cnn --epochs 5

The loop supports:
  * mixed precision (only when CUDA is available),
  * a frozen-backbone warm-up followed by full fine-tuning,
  * early stopping on validation loss,
  * resuming from ``models/checkpoints/<arch>_last.pt``,
  * optional MLflow logging.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from src.data.dataset import create_dataloaders
from src.models.factory import build_model
from src.models.resnet import trainable_parameters, unfreeze_all
from src.training.metrics import accuracy_score, compute_metrics
from src.utils.config import PROJECT_ROOT, load_config, load_yaml, resolve_path
from src.utils.device import device_info, get_device, supports_amp
from src.utils.io import save_json
from src.utils.reproducibility import seed_everything
from torch import nn

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "{architecture}_best.pt"


def _build_optimizer(model: nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    """Create the optimizer named in the training config."""
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    name = str(config.get("name", "adamw")).lower()
    lr = float(config.get("lr", 3e-4))
    weight_decay = float(config.get("weight_decay", 1e-4))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def _build_scheduler(optimizer: torch.optim.Optimizer, config: Mapping[str, Any], epochs: int):
    """Create the learning-rate scheduler named in the training config."""
    name = str(config.get("name", "cosine")).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.3)
    if name in {"none", "constant"}:
        return None
    raise ValueError(f"Unsupported scheduler: {name}")


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Any | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return ``(mean_loss, accuracy)``."""
    model.train()
    total_loss = 0.0
    predictions: list[int] = []
    targets: list[int] = []

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and scaler.is_enabled():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    seen = max(1, len(targets))
    return total_loss / seen, accuracy_score(targets, predictions)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a model on one split and return loss/accuracy/logits."""
    model.eval()
    total_loss = 0.0
    predictions: list[int] = []
    targets: list[int] = []
    all_logits: list[np.ndarray] = []

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        all_logits.append(logits.detach().cpu().numpy())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    seen = max(1, len(targets))
    logits_array = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 1))
    return {
        "loss": total_loss / seen,
        "accuracy": accuracy_score(targets, predictions),
        "predictions": predictions,
        "targets": targets,
        "logits": logits_array,
    }


def _mlflow_log_setup(training_config: Mapping[str, Any]) -> Any | None:
    """Start an MLflow run if enabled and installed; never fail training."""
    mlflow_cfg = training_config.get("mlflow", {})
    if not mlflow_cfg.get("enabled", False):
        logger.info("MLflow logging disabled by config.")
        return None
    try:
        import os

        # MLflow 3 refuses the local file store unless this opt-in is set.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        settings = load_yaml(PROJECT_ROOT / "mlflow.yaml")
        tracking_uri = settings.get("tracking_uri", "file:./mlruns")
        if tracking_uri.startswith("file:./"):
            tracking_uri = f"file:{resolve_path(tracking_uri[7:])}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(mlflow_cfg.get("experiment_name", "plant-disease-detection"))
        run = mlflow.start_run(run_name=f"train-{time.strftime('%Y%m%d-%H%M%S')}")
        return run
    except Exception as exc:  # MLflow is optional at runtime
        logger.warning("MLflow unavailable, continuing without tracking: %s", exc)
        return None


def train_model(
    data_config: Mapping[str, Any] | None = None,
    model_config: Mapping[str, Any] | None = None,
    training_config: Mapping[str, Any] | None = None,
    architecture: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    resume: str | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train one model end to end and return a summary dictionary.

    Args:
        data_config: Defaults to ``configs/data.yaml``.
        model_config: Defaults to ``configs/model.yaml``.
        training_config: Defaults to ``configs/training.yaml``.
        architecture: Optional override, e.g. ``"baseline_cnn"``.
        epochs: Optional epoch override (handy for quick runs).
        batch_size: Optional batch-size override.
        resume: Path to a ``*_last.pt`` checkpoint to continue from.
        max_batches: Limit the number of batches per epoch (smoke tests).
    """
    data_config = data_config or load_config("data")
    model_config = dict(model_config or load_config("model"))
    training_config = dict(training_config or load_config("training"))
    if architecture:
        model_config["architecture"] = architecture
    if epochs:
        training_config["epochs"] = epochs
    if batch_size:
        training_config["batch_size"] = batch_size

    seed_everything(
        int(training_config.get("seed", 42)), bool(training_config.get("deterministic", False))
    )
    device = get_device(str(training_config.get("device", "auto")))
    logger.info("Training on %s (%s)", device, device_info(str(device))["torch_version"])

    loaders, class_names, manifest = create_dataloaders(data_config, training_config)
    if len(loaders["train"]) == 0:
        raise RuntimeError("Training split is empty; check the split manifest.")

    arch = str(model_config["architecture"])
    freeze_epochs = int(model_config.get("freeze_epochs", 0))
    freeze_backbone = bool(model_config.get("freeze_backbone", False)) and freeze_epochs > 0
    model = build_model(
        architecture=arch,
        num_classes=len(class_names),
        pretrained=bool(model_config.get("pretrained", True)),
        dropout=float(model_config.get("dropout", 0.3)),
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(model, training_config.get("optimizer", {}))
    epochs_total = int(training_config.get("epochs", 20))
    scheduler = _build_scheduler(optimizer, training_config.get("scheduler", {}), epochs_total)
    amp_enabled = bool(training_config.get("amp", True)) and supports_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    checkpoint_dir = resolve_path(training_config.get("checkpoint_dir", "models/checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / CHECKPOINT_NAME.format(architecture=arch)
    last_path = checkpoint_dir / f"{arch}_last.pt"

    early_cfg = training_config.get("early_stopping", {})
    monitor = str(early_cfg.get("monitor", "val_loss"))
    patience = int(early_cfg.get("patience", 5))
    min_delta = float(early_cfg.get("min_delta", 0.0))
    higher_is_better = monitor != "val_loss"

    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_score = float("-inf") if higher_is_better else float("inf")
    epochs_without_improvement = 0

    if resume:
        resume_path = resolve_path(resume)
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"]) if "optimizer_state" in state else None
        start_epoch = int(state.get("epoch", -1)) + 1
        history = list(state.get("history", []))
        best_score = float(state.get("best_score", best_score))
        logger.info("Resumed from %s at epoch %d", resume_path, start_epoch)

    mlflow_run = _mlflow_log_setup(training_config)
    mlflow_module = None
    if mlflow_run is not None:
        import mlflow as mlflow_module  # noqa: F811

        mlflow_module.log_params(
            {
                "architecture": arch,
                "num_classes": len(class_names),
                "image_size": data_config["dataset"]["image_size"],
                "batch_size": training_config["batch_size"],
                "epochs": epochs_total,
                "optimizer": training_config.get("optimizer", {}).get("name"),
                "lr": training_config.get("optimizer", {}).get("lr"),
                "weight_decay": training_config.get("optimizer", {}).get("weight_decay"),
                "freeze_epochs": freeze_epochs,
                "pretrained": model_config.get("pretrained"),
                "amp": amp_enabled,
                "seed": training_config.get("seed"),
                "train_images": manifest["counts"]["train"],
                "val_images": manifest["counts"]["val"],
            }
        )

    frozen_phase = freeze_backbone
    try:
        for epoch in range(start_epoch, epochs_total):
            if frozen_phase and epoch >= freeze_epochs:
                unfreeze_all(model)
                optimizer = _build_optimizer(model, training_config.get("optimizer", {}))
                scheduler = _build_scheduler(
                    optimizer, training_config.get("scheduler", {}), max(1, epochs_total - epoch)
                )
                frozen_phase = False
                logger.info(
                    "Epoch %d: backbone unfrozen (%d trainable params)",
                    epoch + 1,
                    trainable_parameters(model),
                )

            started = time.time()
            train_loss, train_acc = train_one_epoch(
                model, loaders["train"], criterion, optimizer, device, scaler, max_batches
            )
            val = evaluate_split(model, loaders["val"], criterion, device, max_batches)
            if scheduler is not None:
                scheduler.step()

            record = {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_loss": round(val["loss"], 4),
                "val_accuracy": round(val["accuracy"], 4),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                "seconds": round(time.time() - started, 2),
            }
            history.append(record)
            logger.info(
                "Epoch %d/%d loss %.4f acc %.4f | val loss %.4f acc %.4f",
                epoch + 1,
                epochs_total,
                train_loss,
                train_acc,
                val["loss"],
                val["accuracy"],
            )

            if mlflow_module is not None:
                mlflow_module.log_metrics(
                    {
                        "train_loss": record["train_loss"],
                        "train_accuracy": record["train_accuracy"],
                        "val_loss": record["val_loss"],
                        "val_accuracy": record["val_accuracy"],
                        "lr": record["lr"],
                    },
                    step=epoch + 1,
                )

            current = val["loss"] if monitor == "val_loss" else val["accuracy"]
            improved = (
                current > best_score + min_delta
                if higher_is_better
                else current < best_score - min_delta
            )
            if improved or not best_path.exists():
                best_score = current
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "architecture": arch,
                        "num_classes": len(class_names),
                        "class_names": class_names,
                        "image_size": data_config["dataset"]["image_size"],
                        "mean": data_config["dataset"]["mean"],
                        "std": data_config["dataset"]["std"],
                        "epoch": epoch,
                        "val_loss": val["loss"],
                        "val_accuracy": val["accuracy"],
                        "config": {
                            "data": dict(data_config),
                            "model": dict(model_config),
                            "training": dict(training_config),
                        },
                        "history": history,
                    },
                    best_path,
                )
                logger.info("Saved new best checkpoint to %s", best_path)
            else:
                epochs_without_improvement += 1

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "architecture": arch,
                    "class_names": class_names,
                    "epoch": epoch,
                    "best_score": best_score,
                    "history": history,
                },
                last_path,
            )

            if epochs_without_improvement >= patience:
                logger.info("Early stopping: no improvement for %d epochs.", patience)
                break
    finally:
        save_json(
            {
                "architecture": arch,
                "monitor": monitor,
                "best_score": best_score,
                "history": history,
            },
            checkpoint_dir / f"{arch}_history.json",
        )
        if mlflow_module is not None:
            try:
                if best_path.exists():
                    mlflow_module.log_artifact(str(best_path))
                mlflow_module.log_dict({"history": history}, "history.json")
            except Exception as exc:  # logging must not break training
                logger.warning("MLflow artifact logging failed: %s", exc)
            mlflow_module.end_run()

    # Final test evaluation with the best checkpoint (never used for selection).
    summary: dict[str, Any] = {
        "architecture": arch,
        "device": str(device),
        "class_names": class_names,
        "epochs_run": len(history),
        "best_score": best_score,
        "monitor": monitor,
        "checkpoint": str(best_path.relative_to(PROJECT_ROOT)) if best_path.exists() else None,
        "history": history,
    }

    if best_path.exists() and "test" in loaders:
        best_state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])
        test = evaluate_split(model, loaders["test"], criterion, device, max_batches)
        test_metrics = compute_metrics(
            test["targets"], test["predictions"], len(class_names), class_names
        )
        summary["test_metrics"] = {
            key: test_metrics[key]
            for key in ("accuracy", "f1_macro", "precision_macro", "recall_macro")
        }
        save_json(summary, checkpoint_dir / f"{arch}_training_summary.json")
        logger.info("Test metrics: %s", summary["test_metrics"])
        if mlflow_module is not None:
            pass

    return summary


def main() -> int:
    """CLI entrypoint used by DVC, scripts and manual runs."""
    parser = argparse.ArgumentParser(description="Train a PlantVillage classifier")
    parser.add_argument("--arch", default=None, help="baseline_cnn | resnet50 (overrides config)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto | cuda | cpu")
    parser.add_argument("--resume", default=None, help="Path to <arch>_last.pt")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    training_config = load_config("training")
    if args.device:
        training_config["device"] = args.device
    if args.no_mlflow:
        training_config["mlflow"] = {"enabled": False}

    summary = train_model(
        training_config=training_config,
        architecture=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        resume=args.resume,
        max_batches=args.max_batches,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
