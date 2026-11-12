"""Composable Vertex AI Batch Inference & Windowed Drift Monitoring KFP v2 Pipeline (`batch_inference_pipeline`).

Executes `batch_predict -> dsl.If(run_monitoring == True) [monitor]` against the registered `@champion`
model in Vertex AI Model Registry, consolidating predictions into a partitioned canonical BigQuery table
and evaluating drift strictly over the active `batch_window_id` slice.
"""

import logging
import os
import pathlib

from kfp import dsl

import mdk.util.framework

logger = logging.getLogger(__name__)

SLOT_CONTRACTS: dict[str, set[str]] = {
    "batch_predict": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "batch_job_artifact",
        "serving_target",
        "run_monitoring",
    },
    "monitor": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "serving_target",
        "baseline_dataset_uri",
        "monitoring_job",
        "monitoring_schedule",
    },
}


@dsl.pipeline(
    name="mdk-batch-inference-pipeline",
    description=(
        "Agnostic 2-slot batch scoring & drift monitoring pipeline: Managed Vertex AI "
        "BatchPredictionJob + Partitioned BigQuery Consolidation -> Conditional Windowed Drift Monitor."
    ),
)
def pipeline(
    environment: str = "dev",
):
    """Compiles the scheduled/on-demand batch inference and inline drift monitoring graph."""
    active_model_env = os.environ.get(mdk.util.framework.ACTIVE_MODEL_ENV_VAR)
    if active_model_env:
        active_model_dir = pathlib.Path(active_model_env)
    else:
        models = mdk.util.framework.discover_models()
        if not models:
            raise RuntimeError(
                "MDK_ACTIVE_MODEL_DIR is unset and no models exist under models/."
            )
        active_model_dir = next(iter(models.values()))

    paths = mdk.util.framework.ModelPaths(model_dir=active_model_dir)
    gcp_config_filename = paths.get_gcp_config(environment)
    general_config_filename = paths.get_general_config()
    pipeline_config_filename = paths.get_pipeline_config()

    batch_predict_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "batch_predict"
    )
    monitor_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "monitor"
    )

    batch_predict_task = batch_predict_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
        pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
    )

    with dsl.If(
        batch_predict_task.outputs["run_monitoring"] == True,  # noqa: E712 - KFP DSL requires == True
        name="run-windowed-batch-drift-monitor",
    ):
        monitor_task = monitor_op(
            gcp_config_filename=gcp_config_filename,
            pipeline_config_filename=pipeline_config_filename,
            general_config_filename=general_config_filename,
            serving_target=batch_predict_task.outputs["serving_target"],
            baseline_dataset_uri="",
        ).after(batch_predict_task)

    for slot_name, task_obj in (
        ("batch_predict", batch_predict_task),
        ("monitor", monitor_task),
    ):
        mdk.util.framework.apply_resource_settings_to_task(
            task_object=task_obj,
            pipeline_config_filename=pipeline_config_filename,
            component_name=slot_name,
        )
