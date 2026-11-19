"""Composable Decoupled Stage 3 Dataproc Serverless KPI KFP v2 Pipeline (`spark_kpi_pipeline`).

Executes `spark_kpi` over the Spark-compatible Parquet snapshot exported to GCS by Stage 2,
computes distributed grouped Pandas KPIs via `applyInPandas`, appends rows to a BigQuery KPI
table, logs KFP metrics, and optionally emits a central observability `kpi` event.
"""

import logging
import os
import pathlib

from kfp import dsl

import mdk.util.framework

logger = logging.getLogger(__name__)

SLOT_CONTRACTS: dict[str, set[str]] = {
    "spark_kpi": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "kpi_table_artifact",
        "kpi_metrics",
    },
}


@dsl.pipeline(
    name="mdk-spark-kpi-pipeline",
    description=(
        "Agnostic Stage 3 decoupled analytics pipeline: Dataproc Serverless `applyInPandas` "
        "KPI calculation over exported GCS Parquet -> BigQuery KPI table (Append) + Central Metrics."
    ),
)
def pipeline(
    environment: str = "dev",
):
    """Compiles the standalone Stage 3 Spark KPI calculation graph."""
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

    spark_kpi_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "spark_kpi"
    )

    spark_kpi_task = spark_kpi_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
        pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
    )

    mdk.util.framework.apply_resource_settings_to_task(
        task_object=spark_kpi_task,
        pipeline_config_filename=pipeline_config_filename,
        component_name="spark_kpi",
    )
