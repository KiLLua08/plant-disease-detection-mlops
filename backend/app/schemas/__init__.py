"""Pydantic request/response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClassPrediction(BaseModel):
    """One row of the top-k prediction list."""

    class_name: str = Field(..., description="Human readable PlantVillage class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Softmax probability")


class ModelInfo(BaseModel):
    """Metadata about the loaded model."""

    architecture: str = Field(..., examples=["resnet50"])
    backend: Literal["onnx", "torch"] = Field(..., description="Inference runtime")
    num_classes: int = Field(..., ge=1)
    image_size: int = Field(..., ge=1)
    device: str = Field(..., examples=["cpu", "cuda"])


class PredictionResponse(BaseModel):
    """Response of ``POST /predict``."""

    predicted_class: str
    class_index: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_predictions: list[ClassPrediction]
    model: ModelInfo
    processing_time_ms: float = Field(..., ge=0.0)


class PredictionSummary(BaseModel):
    """Prediction block embedded in the explain response."""

    predicted_class: str
    class_index: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_predictions: list[ClassPrediction]


class ExplainResponse(BaseModel):
    """Response of ``POST /predict/explain``."""

    prediction: PredictionSummary
    gradcam_image: str = Field(..., description="Grad-CAM overlay as a base64 PNG data URI")
    target_layer: str = Field(..., examples=["layer4"])
    model: ModelInfo
    processing_time_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Response of ``GET /health``."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    backend: str | None = None
    architecture: str | None = None
    num_classes: int | None = None
    version: str
    message: str | None = None


class ClassesResponse(BaseModel):
    """Response of ``GET /classes``."""

    num_classes: int
    class_names: list[str]


class MetadataResponse(BaseModel):
    """Response of ``GET /model/metadata`` (Guide §5.1)."""

    name: str = Field(..., description="Human-readable model name")
    architecture: str = Field(..., examples=["resnet50"])
    backend: str = Field(..., examples=["onnx", "torch"])
    num_classes: int = Field(..., ge=1)
    image_size: int = Field(..., ge=1)
    device: str = Field(..., examples=["cpu", "cuda"])
    class_names: list[str]
    validation_metrics: dict = Field(
        default_factory=dict,
        description="Test-set metrics loaded from the training summary JSON",
    )


class ErrorResponse(BaseModel):
    """Uniform error body returned by the API."""

    detail: str
    error_type: str = "api_error"
