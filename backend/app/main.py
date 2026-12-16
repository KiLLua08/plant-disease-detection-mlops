"""FastAPI application entrypoint.

Run locally::

    uvicorn backend.app.main:app --reload --port 8000

The model is loaded once during startup (lifespan), never per request.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from backend.app.api.routes import router
from backend.app.config import Settings, get_settings
from backend.app.services.explainability import ExplainabilityService, probe_explainability
from backend.app.services.prediction import PredictionService
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        prediction_service = PredictionService(app_settings)
        prediction_service.load()
        app.state.settings = app_settings
        app.state.prediction_service = prediction_service
        app.state.explainability_service = ExplainabilityService(prediction_service)
        app.state.gradcam_available = (
            probe_explainability(prediction_service) if app_settings.gradcam_enabled else False
        )
        logger.info(
            "Startup complete: model_loaded=%s backend=%s gradcam=%s",
            prediction_service.model_loaded,
            prediction_service.backend,
            app.state.gradcam_available,
        )
        yield

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.version,
        description=(
            "Plant disease classification from leaf images with ResNet50 transfer "
            "learning and Grad-CAM explanations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:  # noqa: ARG001
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error_type": type(exc).__name__},
        )

    return app


app = create_app()
