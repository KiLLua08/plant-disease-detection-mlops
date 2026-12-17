"""MLflow Model Registry — Guide §5.3.

Finds the best ResNet50 run in the ``plant-disease-detection`` experiment,
registers the model artifact as ``plant-disease-resnet50``, and transitions
the latest version to the **Production** stage.

Usage::

    python -m scripts.register_model
    python -m scripts.register_model --experiment "plant-disease-detection" --model-name "plant-disease-resnet50"

The script is idempotent: running it again after a new training run registers a
new version and promotes *it* to Production while the previous version moves to
Archived automatically.
"""

from __future__ import annotations

import argparse
import logging
import sys
import os

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "plant-disease-detection"
REGISTERED_MODEL_NAME = "plant-disease-resnet50"
METRIC_KEY = "test_accuracy"          # logged by scripts/evaluate.py
FALLBACK_METRIC_KEY = "val_accuracy"  # fall back to best validation accuracy


def _best_run(client, experiment_name: str):
    """Return the MLflow Run with the highest test_accuracy in *experiment_name*."""
    import mlflow

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.error(
            "Experiment '%s' not found. Run 'python -m scripts.train --arch resnet50' first.",
            experiment_name,
        )
        sys.exit(1)

    # Try the primary metric first, then the fallback
    for metric in (METRIC_KEY, FALLBACK_METRIC_KEY):
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"metrics.{metric} > 0",
            order_by=[f"metrics.{metric} DESC"],
            max_results=1,
        )
        if runs:
            run = runs[0]
            logger.info(
                "Best run: id=%s  %s=%.4f",
                run.info.run_id,
                metric,
                run.data.metrics.get(metric, float("nan")),
            )
            return run

    # Last resort: most recent run
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        logger.error("No runs found in experiment '%s'.", experiment_name)
        sys.exit(1)

    logger.warning(
        "No run with accuracy metric found; using most recent run %s", runs[0].info.run_id
    )
    return runs[0]


def register(experiment_name: str, model_name: str) -> None:
    import mlflow
    from mlflow.tracking import MlflowClient

    # Respect MLFLOW_TRACKING_URI env var; fall back to the local store
    tracking_uri = mlflow.get_tracking_uri()
    logger.info("Tracking URI: %s", tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    run = _best_run(client, experiment_name)
    run_id = run.info.run_id

    # Identify the artifact path.  Training saves the checkpoint under
    # "checkpoint/resnet50_best.pt"; we register the whole "checkpoint" folder
    # so the registry entry contains the full saved state.
    artifact_path = "checkpoint"

    # Create the registered model entry if it does not exist yet
    try:
        client.create_registered_model(
            name=model_name,
            description=(
                "ResNet50 fine-tuned on PlantVillage (15 classes — tomato, potato, pepper bell). "
                "Registered automatically by scripts/register_model.py."
            ),
        )
        logger.info("Created registered model '%s'.", model_name)
    except mlflow.exceptions.MlflowException as exc:
        if "already exists" in str(exc).lower() or "RESOURCE_ALREADY_EXISTS" in str(exc):
            logger.info("Registered model '%s' already exists — adding a new version.", model_name)
        else:
            raise

    # Register this run's artifact as a new model version
    model_uri = f"runs:/{run_id}/{artifact_path}"
    logger.info("Registering artifact '%s' as '%s'…", model_uri, model_name)
    version = mlflow.register_model(model_uri=model_uri, name=model_name)
    logger.info("Registered as version %s (current stage: %s)", version.version, version.current_stage)

    # Transition to Production
    client.transition_model_version_stage(
        name=model_name,
        version=version.version,
        stage="Production",
        archive_existing_versions=True,  # move older Production versions to Archived
    )
    logger.info(
        "Version %s of '%s' transitioned to Production.",
        version.version,
        model_name,
    )
    logger.info(
        "Done. View at: %s/#/models/%s",
        tracking_uri.rstrip("/"),
        model_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register the best ResNet50 MLflow run to the Model Registry."
    )
    parser.add_argument(
        "--experiment",
        default=EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {EXPERIMENT_NAME!r})",
    )
    parser.add_argument(
        "--model-name",
        default=REGISTERED_MODEL_NAME,
        help=f"Registered model name (default: {REGISTERED_MODEL_NAME!r})",
    )
    args = parser.parse_args()
    register(args.experiment, args.model_name)


if __name__ == "__main__":
    main()
