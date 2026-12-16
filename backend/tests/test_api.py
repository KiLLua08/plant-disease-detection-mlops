"""API tests: startup, health, validation and real inference with a checkpoint.

No network and no PlantVillage data are needed. A randomly initialised
BaselineCNN checkpoint is used, so the assertions are about shapes, contract and
HTTP behaviour - never about a specific disease prediction.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from backend.app.config import Settings
from backend.app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image
from tests.helpers import CLASS_NAMES


@pytest.fixture(scope="module")
def client(tiny_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    missing_dir = tmp_path_factory.mktemp("missing_artifacts")
    settings = Settings(
        onnx_model_path=str(missing_dir / "absent.onnx"),
        checkpoint_path=str(tiny_checkpoint),
        class_names_path=str(missing_dir / "absent.json"),
        device="cpu",
        gradcam_enabled=True,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def empty_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    directory = tmp_path_factory.mktemp("no_model")
    settings = Settings(
        onnx_model_path=str(directory / "absent.onnx"),
        checkpoint_path=str(directory / "absent.pt"),
        class_names_path=str(directory / "absent.json"),
        gradcam_enabled=False,
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _leaf_png(size: int = 96) -> bytes:
    rng = np.random.default_rng(0)
    array = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["backend"] == "torch"
    assert body["num_classes"] == len(CLASS_NAMES)


def test_health_is_degraded_without_artifacts(empty_client: TestClient) -> None:
    response = empty_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False
    assert "No model artifacts" in body["message"]


def test_classes_returns_all_names(client: TestClient) -> None:
    response = client.get("/classes")
    assert response.status_code == 200
    body = response.json()
    assert body["num_classes"] == len(CLASS_NAMES)
    assert body["class_names"] == CLASS_NAMES


def test_classes_returns_503_without_model(empty_client: TestClient) -> None:
    assert empty_client.get("/classes").status_code == 503


def test_predict_returns_valid_contract(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("leaf.png", _leaf_png(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] in CLASS_NAMES
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_predictions"]) == min(5, len(CLASS_NAMES))
    confidences = [row["confidence"] for row in body["top_predictions"]]
    assert confidences == sorted(confidences, reverse=True)
    assert all(0.0 <= value <= 1.0 for value in confidences)
    assert body["model"]["architecture"] == "baseline_cnn"
    assert body["processing_time_ms"] >= 0


def test_predict_honours_top_k_query(client: TestClient) -> None:
    response = client.post(
        "/predict?top_k=2",
        files={"file": ("leaf.png", _leaf_png(), "image/png")},
    )
    assert response.status_code == 200
    assert len(response.json()["top_predictions"]) == 2


def test_top_predictions_cover_all_classes_and_sum_to_one(client: TestClient) -> None:
    response = client.post(
        f"/predict?top_k={len(CLASS_NAMES)}",
        files={"file": ("leaf.png", _leaf_png(), "image/png")},
    )
    assert response.status_code == 200
    total = sum(row["confidence"] for row in response.json()["top_predictions"])
    assert total == pytest.approx(1.0, abs=1e-3)


def test_predict_rejects_invalid_content_type(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_rejects_corrupted_image(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("broken.png", b"not really a png", "image/png")},
    )
    assert response.status_code == 400


def test_predict_requires_file(client: TestClient) -> None:
    assert client.post("/predict").status_code == 422


def test_predict_explain_returns_png_data_uri(client: TestClient) -> None:
    response = client.post(
        "/predict/explain",
        files={"file": ("leaf.png", _leaf_png(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["gradcam_image"].startswith("data:image/png;base64,")
    assert body["target_layer"] == "features.3"
    assert body["prediction"]["predicted_class"] in CLASS_NAMES


def test_predict_returns_503_when_no_model_is_loaded(empty_client: TestClient) -> None:
    response = empty_client.post(
        "/predict",
        files={"file": ("leaf.png", _leaf_png(), "image/png")},
    )
    assert response.status_code == 503
    assert "Model is not loaded" in response.json()["detail"]
