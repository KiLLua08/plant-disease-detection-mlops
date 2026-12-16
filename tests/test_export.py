"""ONNX export and PyTorch/ONNX Runtime parity test (CPU, tiny model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from src.export.onnx_export import ExportError, export_to_onnx  # noqa: E402
from src.models.cnn import BaselineCNN  # noqa: E402


def _save_checkpoint(tmp_path: Path, num_classes: int = 3) -> Path:
    torch.manual_seed(0)
    model = BaselineCNN(num_classes=num_classes, dropout=0.0)
    path = tmp_path / "tiny_best.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "architecture": "baseline_cnn",
            "num_classes": num_classes,
            "class_names": [f"class_{index}" for index in range(num_classes)],
            "image_size": 64,
            "history": [],
        },
        path,
    )
    return path


def test_export_produces_valid_onnx_with_matching_outputs(tmp_path) -> None:
    checkpoint = _save_checkpoint(tmp_path)
    report = export_to_onnx(
        checkpoint, tmp_path / "tiny.onnx", opset=17, dynamic_batch=True, image_size=64
    )

    assert (tmp_path / "tiny.onnx").is_file()
    assert report["max_abs_diff"] < 1e-3
    assert report["prediction_agreement"] == 1.0
    assert report["output_shape"][0] == 2, "dynamic batch must be preserved"

    class_names = json.loads((tmp_path / "class_names.json").read_text())
    assert class_names == ["class_0", "class_1", "class_2"]
    assert (tmp_path / "export_report.json").is_file()


def test_export_reports_missing_checkpoint(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        export_to_onnx(tmp_path / "missing.pt", tmp_path / "x.onnx")


def test_export_rejects_impossible_tolerance(tmp_path) -> None:
    checkpoint = _save_checkpoint(tmp_path)
    with pytest.raises(ExportError):
        export_to_onnx(
            checkpoint, tmp_path / "x.onnx", dynamic_batch=False, image_size=64, tolerance=0.0
        )
