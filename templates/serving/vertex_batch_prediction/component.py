"""Composable `batch_predict` slot module: executes Vertex AI BatchPredictionJob & canonical BigQuery consolidation."""

import datetime
import logging

from kfp import dsl
from kfp.dsl import Artifact, Output, OutputPath

import mdk.model.batch
import mdk.util.central_metrics
import mdk.util.framework

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "batch_predict")
)
def batch_predict(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    batch_job_artifact: Output[Artifact],
    serving_target: Output[Artifact],
    run_monitoring: OutputPath(bool),
):
    """Runs managed Vertex AI BatchPredictionJob against `@champion` and consolidates predictions idempotently."""
    _ = pipeline_config_filename
    app_cfg = mdk.model.batch.BatchPredictionAppConfig.from_yaml_files(
        gcp_config_path=gcp_config_filename,
        general_config_path=general_config_filename,
    )

    utc_stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    job_tail = (pipeline_job_name or "").rsplit("/", maxsplit=1)[-1].strip()
    default_window_id = job_tail if job_tail and "{{" not in job_tail else f"win-{utc_stamp}"

    result = mdk.model.batch.run_batch_prediction_and_consolidate(
        config=app_cfg,
        default_window_id=default_window_id,
    )

    batch_job_artifact.uri = result.batch_job_resource_name
    batch_job_artifact.metadata["model_resource_name"] = result.model_resource_name
    batch_job_artifact.metadata["model_version_id"] = result.model_version_id
    batch_job_artifact.metadata["rows_written"] = result.rows_written
    batch_job_artifact.metadata["error_rate"] = result.error_rate
    batch_job_artifact.metadata["batch_window_id"] = result.batch_window_id

    serving_target.uri = result.canonical_output_uri
    serving_target.metadata["inference_type"] = "batch"
    serving_target.metadata["batch_window_id"] = result.batch_window_id
    serving_target.metadata["window_date"] = result.window_date
    serving_target.metadata["model_version_id"] = result.model_version_id
    if result.target_dataset_query:
        serving_target.metadata["target_dataset_query"] = result.target_dataset_query

    should_monitor = bool(app_cfg.batch_prediction.run_monitoring)
    with open(run_monitoring, "w", encoding="utf-8") as fout:
        fout.write("true" if should_monitor else "false")

    mdk.util.central_metrics.emit_central_metric(
        project_id=app_cfg.gcp.project_id,
        environment=app_cfg.gcp.deployment_environment,
        model_name=app_cfg.batch_prediction.model_reference_config.model_name,
        event="batch_prediction",
        batch_job_resource_name=result.batch_job_resource_name,
        model_resource_name=result.model_resource_name,
        model_version_id=result.model_version_id,
        batch_window_id=result.batch_window_id,
        window_date=result.window_date,
        rows_written=result.rows_written,
        error_rate=result.error_rate,
        output_uri=result.canonical_output_uri,
        inference_type="batch",
    )

    logger.info(
        "Completed batch_predict | job=%s | canonical_uri=%s | rows=%d | run_monitoring=%s",
        result.batch_job_resource_name,
        result.canonical_output_uri,
        result.rows_written,
        should_monitor,
    )
