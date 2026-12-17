"""HTTP API routes.

All computation is delegated to the service layer; routes only validate the
request, call the service and shape the response.
"""

from __future__ import annotations

import logging
import time

from backend.app.schemas import (
    ClassesResponse,
    ClassPrediction,
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    MetadataResponse,
    ModelInfo,
    PredictionResponse,
    PredictionSummary,
)
from backend.app.services.explainability import ExplainabilityService
from backend.app.services.prediction import ModelNotAvailableError, PredictionService
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from src.data.preprocessing import DatasetError, load_image_from_bytes

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}


def _prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def _explain_service(request: Request) -> ExplainabilityService:
    return request.app.state.explainability_service


async def _read_upload(request: Request, file: UploadFile) -> bytes:
    """Validate content type and size, then return the raw bytes."""
    settings = request.app.state.settings
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type '{file.content_type}'. Use JPEG, PNG, WEBP or BMP.",
        )
    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty."
        )
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is larger than {settings.max_upload_mb} MB.",
        )
    return payload


def _decode(payload: bytes):
    try:
        return load_image_from_bytes(payload)
    except DatasetError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not decode image: {exc}",
        ) from exc


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    """Report API status and whether a model is loaded."""
    service = _prediction_service(request)
    settings = request.app.state.settings
    loaded = service.model_loaded
    explainable = bool(request.app.state.gradcam_available)
    message = None
    if not loaded:
        message = "No model loaded: " + " ".join(service.load_errors)
    elif not explainable:
        message = "Model loaded, but Grad-CAM is unavailable (no PyTorch checkpoint)."
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        backend=service.backend,
        architecture=service.architecture if loaded else None,
        num_classes=service.num_classes or None,
        version=settings.version,
        message=message,
    )


@router.get("/model/metadata", response_model=MetadataResponse, tags=["model"])
def model_metadata(request: Request) -> MetadataResponse:
    """Return full model metadata including class names and validation metrics (Guide §5.1)."""
    service = _prediction_service(request)
    if not service.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Train and export a model first.",
        )
    return MetadataResponse(
        name=f"{service.architecture} ({service.backend})",
        architecture=service.architecture,
        backend=service.backend or "unknown",
        num_classes=service.num_classes,
        image_size=service.image_size,
        device=service.device,
        class_names=service.class_names,
        validation_metrics=service.get_validation_metrics(),
    )


@router.get("/classes", response_model=ClassesResponse, tags=["model"])
def classes(request: Request) -> ClassesResponse:
    """Return every class name the model can predict (backward-compat alias for /model/metadata)."""
    service = _prediction_service(request)
    if not service.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Train and export a model first.",
        )
    return ClassesResponse(num_classes=service.num_classes, class_names=service.class_names)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["prediction"],
)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Leaf image (JPEG/PNG/WEBP/BMP)"),
    top_k: int | None = None,
) -> PredictionResponse:
    """Classify one leaf image and return the top-k predictions."""
    service = _prediction_service(request)
    if not service.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Train and export a model first.",
        )
    payload = await _read_upload(request, file)
    image = _decode(payload)

    started = time.perf_counter()
    try:
        result = service.predict(image, top_k=top_k)
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc
    elapsed = (time.perf_counter() - started) * 1000

    return PredictionResponse(
        predicted_class=result.predicted_class,
        class_index=result.class_index,
        confidence=result.confidence,
        top_predictions=[ClassPrediction(**row) for row in result.top_predictions],
        model=ModelInfo(**service.model_info()),
        processing_time_ms=round(elapsed, 2),
    )


@router.post(
    "/predict/visualize",
    response_model=ExplainResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["prediction"],
)
@router.post(
    "/predict/explain",
    response_model=ExplainResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["prediction"],
    include_in_schema=False,  # alias kept for back-compat; primary is /predict/visualize
)
async def predict_explain(
    request: Request,
    file: UploadFile = File(..., description="Leaf image (JPEG/PNG/WEBP/BMP)"),
    top_k: int | None = None,
) -> ExplainResponse:
    """Classify an image and return a Grad-CAM overlay for the prediction."""
    service = _prediction_service(request)
    if not service.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Train and export a model first.",
        )
    payload = await _read_upload(request, file)
    image = _decode(payload)

    started = time.perf_counter()
    try:
        result = service.predict(image, top_k=top_k)
        overlay, layer_name = _explain_service(request).explain(image, result.class_index)
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Explanation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation failed: {exc}",
        ) from exc
    elapsed = (time.perf_counter() - started) * 1000

    summary = PredictionSummary(
        predicted_class=result.predicted_class,
        class_index=result.class_index,
        confidence=result.confidence,
        top_predictions=[ClassPrediction(**row) for row in result.top_predictions],
    )
    return ExplainResponse(
        prediction=summary,
        gradcam_image=overlay,
        target_layer=layer_name,
        model=ModelInfo(**service.model_info()),
        processing_time_ms=round(elapsed, 2),
    )
