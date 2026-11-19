"""Composable `spark_kpi` slot: runs Dataproc Serverless `applyInPandas` KPI job and emits central KPI metrics."""

import json
import logging
import pathlib

from google.cloud import bigquery
from kfp import dsl
from kfp.dsl import Artifact, Metrics, Output

import mdk.config
import mdk.util.central_metrics
import mdk.util.framework
from mdk.spark.models import SparkBatchConfig, SparkKpiConfig
from mdk.spark.runner import run_pyspark_batch

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "spark_kpi")
)
def spark_kpi(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    kpi_table_artifact: Output[Artifact],
    kpi_metrics: Output[Metrics],
):
    """Submits Stage 3 Dataproc Serverless Pandas KPI batch, logs KFP metrics, and emits central KPI telemetry."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )

    prep_cfg = general_cfg["preprocessing"]
    model_name = str(general_cfg["general"]["model_name"])
    spark_cfg = SparkBatchConfig(**(general_cfg.get("spark") or {}))
    raw_kpi_cfg = dict(general_cfg.get("spark_kpi") or {})

    format_vars = {
        "project_id": gcp_cfg.project_id,
        "bq_dataset_id": gcp_cfg.bq_dataset_id,
        "data_bucket": gcp_cfg.data_bucket.removeprefix("gs://").strip().rstrip("/"),
        "model_name": model_name,
    }
    raw_kpi_cfg["input_gcs_uri"] = str(
        raw_kpi_cfg.get("input_gcs_uri") or prep_cfg["export_gcs_uri"]
    ).format(**format_vars)
    raw_kpi_cfg["output_kpi_bq_table"] = str(raw_kpi_cfg["output_kpi_bq_table"]).format(
        **format_vars
    )
    kpi_cfg = SparkKpiConfig(**raw_kpi_cfg)

    run_id = str(pipeline_job_name).strip() or "manual-spark-kpi"
    script_args = [
        "--input-gcs-uri",
        kpi_cfg.input_gcs_uri,
        "--output-kpi-table",
        kpi_cfg.output_kpi_bq_table,
        "--group-by-columns-json",
        json.dumps(kpi_cfg.group_by_columns),
        "--numeric-kpi-columns-json",
        json.dumps(kpi_cfg.numeric_kpi_columns),
        "--target-column",
        str(prep_cfg["target_column"]),
        "--timestamp-column",
        str(prep_cfg["timestamp_column"]),
        "--model-name",
        model_name,
        "--run-id",
        run_id,
    ]

    job_script = pathlib.Path(__file__).resolve().parent / "job.py"
    result = run_pyspark_batch(
        gcp_config=gcp_cfg,
        spark_config=spark_cfg,
        local_script_path=job_script,
        script_args=script_args,
        batch_id_prefix=kpi_cfg.batch_id_prefix,
        labels={
            "framework": "mdk",
            "stage": "spark-kpi",
            "environment": gcp_cfg.deployment_environment,
            "pipeline_job": run_id[:63],
        },
    )

    # Parameterized BigQuery summary rollup for this run_id (zero raw row data exposed)
    bq_client = bigquery.Client(project=gcp_cfg.project_id)
    summary_sql = (
        f"SELECT COUNT(*) AS group_count, "
        f"COALESCE(SUM(record_count), 0) AS total_records, "
        f"COALESCE(SUM(positive_count), 0) AS total_positives, "
        f"SAFE_DIVIDE(COALESCE(SUM(positive_count), 0), NULLIF(COALESCE(SUM(record_count), 0), 0)) "
        f"AS overall_positive_rate "
        f"FROM `{kpi_cfg.output_kpi_bq_table}` "
        f"WHERE run_id = @run_id"
    )
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("run_id", "STRING", run_id)]
    )
    rows = list(bq_client.query(summary_sql, job_config=job_config).result())
    summary = rows[0] if rows else {}
    group_count = int(summary["group_count"] or 0) if summary else 0
    total_records = int(summary["total_records"] or 0) if summary else 0
    total_positives = int(summary["total_positives"] or 0) if summary else 0
    overall_positive_rate = (
        round(float(summary["overall_positive_rate"]), 6)
        if summary and summary["overall_positive_rate"] is not None
        else 0.0
    )

    kpi_metrics.log_metric("group_count", float(group_count))
    kpi_metrics.log_metric("total_records", float(total_records))
    kpi_metrics.log_metric("total_positives", float(total_positives))
    kpi_metrics.log_metric("overall_positive_rate", overall_positive_rate)

    kpi_table_artifact.uri = f"bq://{kpi_cfg.output_kpi_bq_table}"
    if isinstance(getattr(kpi_table_artifact, "metadata", None), dict):
        kpi_table_artifact.metadata["run_id"] = run_id
        kpi_table_artifact.metadata["dataproc_batch_id"] = result.batch_id
        kpi_table_artifact.metadata["dataproc_console_url"] = result.console_url
        kpi_table_artifact.metadata["group_count"] = group_count
        kpi_table_artifact.metadata["total_records"] = total_records

    if kpi_cfg.emit_central_metrics:
        mdk.util.central_metrics.emit_central_metric(
            project_id=gcp_cfg.project_id,
            environment=gcp_cfg.deployment_environment,
            model_name=model_name,
            event="kpi",
            run_id=run_id,
            dataproc_batch_id=result.batch_id,
            kpi_table=kpi_cfg.output_kpi_bq_table,
            group_count=group_count,
            total_records=total_records,
            total_positives=total_positives,
            overall_positive_rate=overall_positive_rate,
        )

    logger.info(
        "Stage 3 Spark KPI batch complete: table=%s | groups=%d | records=%d | positive_rate=%.4f",
        kpi_cfg.output_kpi_bq_table,
        group_count,
        total_records,
        overall_positive_rate,
    )
