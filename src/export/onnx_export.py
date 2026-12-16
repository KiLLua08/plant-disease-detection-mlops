"""ONNX export and validation.

The export is only reported as successful after:
  1. ``torch.onnx.export`` wrote the file,
  2. ``onnx.checker`` accepted the graph,
  3. ONNX Runtime produced logits for the same input as PyTorch,
  4. both agree on the predicted class and are numerically close.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from src.models.factory import build_model
from src.utils.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.io import save_json

logger = logging.getLogger(__name__)


class ExportError(RuntimeError):
    """Raised when export or ONNX validation fails."""


def _display_path(path: Path) -> str:
    """Return a project-relative path when possible, else the absolute path."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def export_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    opset: int = 17,
    dynamic_batch: bool = True,
    image_size: int = 224,
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Export a checkpoint to ONNX and validate it against PyTorch.

    Args:
        checkpoint_path: ``*_best.pt`` produced by training.
        output_path: Destination ``.onnx`` file.
        opset: ONNX opset version.
        dynamic_batch: Export a dynamic batch dimension.
        image_size: Input resolution used at training time.
        tolerance: Maximum allowed absolute difference between outputs.

    Raises:
        FileNotFoundError: If the checkpoint is missing.
        ExportError: If validation or parity checks fail.
    """
    checkpoint = resolve_path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    class_names = list(state["class_names"])
    model = build_model(
        architecture=state["architecture"],
        num_classes=len(class_names),
        pretrained=False,
        dropout=0.0,
    )
    model.load_state_dict(state["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size)
    destination = resolve_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}} if dynamic_batch else None
    try:
        torch.onnx.export(
            model,
            dummy,
            str(destination),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(
            model,
            dummy,
            str(destination),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )

    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(destination))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    sample = torch.randn(2, 3, image_size, image_size) if dynamic_batch else dummy
    with torch.no_grad():
        torch_output = model(sample).numpy()
    onnx_output = session.run(None, {"input": sample.numpy()})[0]

    if torch_output.shape != onnx_output.shape:
        raise ExportError(f"Shape mismatch: torch {torch_output.shape} vs onnx {onnx_output.shape}")

    max_abs_diff = float(np.max(np.abs(torch_output - onnx_output)))
    torch_predictions = torch_output.argmax(axis=1)
    onnx_predictions = onnx_output.argmax(axis=1)
    agreement = float(np.mean(torch_predictions == onnx_predictions))
    if max_abs_diff > tolerance or agreement < 1.0:
        raise ExportError(
            f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6f}, agreement={agreement:.3f}"
        )

    class_names_path = destination.parent / "class_names.json"
    save_json(class_names, class_names_path)

    report = {
        "onnx_path": _display_path(destination),
        "class_names_path": _display_path(class_names_path),
        "architecture": state["architecture"],
        "opset": opset,
        "dynamic_batch": dynamic_batch,
        "file_size_mb": round(destination.stat().st_size / 1024**2, 2),
        "input_shape": list(sample.shape),
        "output_shape": list(onnx_output.shape),
        "max_abs_diff": round(max_abs_diff, 8),
        "prediction_agreement": agreement,
        "onnxruntime_version": ort.__version__,
        "torch_version": torch.__version__,
    }
    save_json(report, destination.parent / "export_report.json")
    logger.info("Export OK: %s (max |diff| %.2e)", destination, max_abs_diff)
    return report


def main() -> int:
    """CLI: export the configured architecture's best checkpoint."""
    parser = argparse.ArgumentParser(description="Export a checkpoint to ONNX")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--opset", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_config = load_config("model")
    export_config = model_config.get("export", {})
    checkpoint = args.checkpoint or f"models/checkpoints/{model_config['architecture']}_best.pt"
    output = args.output or f"models/exported/{model_config['architecture']}.onnx"
    report = export_to_onnx(
        checkpoint,
        output,
        opset=args.opset or int(export_config.get("opset", 17)),
        dynamic_batch=bool(export_config.get("dynamic_batch", True)),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
