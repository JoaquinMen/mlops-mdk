"""Composable `spark_preprocess` slot: runs Dataproc Serverless Stage 1 curation into BigQuery."""

import json
import logging
import pathlib

from google.cloud import bigquery
from kfp import dsl
from kfp.dsl import Metrics, Output, OutputPath

import mdk.config
import mdk.util.framework
from mdk.spark.models import SparkBatchConfig, SparkPreprocessConfig
from mdk.spark.runner import run_pyspark_batch

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "spark_preprocess")
)
def spark_preprocess(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    curated_bq_table: OutputPath(str),
    curation_metrics: Output[Metrics],
):
    """Submits a Dataproc Serverless PySpark batch to curate BigQuery data before preprocessing."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )

    prep_cfg = general_cfg["preprocessing"]
    spark_cfg = SparkBatchConfig(**(general_cfg.get("spark") or {}))
    raw_sp_cfg = dict(general_cfg.get("spark_preprocessing") or {})

    format_vars = {
        "project_id": gcp_cfg.project_id,
        "bq_dataset_id": gcp_cfg.bq_dataset_id,
        "data_bucket": gcp_cfg.data_bucket,
        "model_name": str(general_cfg.get("general", {}).get("model_name") or "model"),
    }
    raw_sp_cfg["raw_source_bq_table"] = str(
        raw_sp_cfg.get("raw_source_bq_table") or prep_cfg["source_bq_table"]
    ).format(**format_vars)
    raw_sp_cfg["curated_bq_table"] = str(raw_sp_cfg["curated_bq_table"]).format(**format_vars)

    sp_cfg = SparkPreprocessConfig(**raw_sp_cfg)

    filters_payload = {
        col: bounds.model_dump(exclude_none=True)
        for col, bounds in sp_cfg.numeric_filters.items()
    }
    script_args = [
        "--source-table",
        sp_cfg.raw_source_bq_table,
        "--curated-table",
        sp_cfg.curated_bq_table,
        "--timestamp-column",
        str(prep_cfg["timestamp_column"]),
        "--target-column",
        str(prep_cfg["target_column"]),
        "--id-columns-json",
        json.dumps(list(prep_cfg.get("id_columns", []))),
        "--numeric-filters-json",
        json.dumps(filters_payload, sort_keys=True),
        "--deduplicate",
        "true" if sp_cfg.deduplicate else "false",
    ]
    if sp_cfg.lookback_days is not None:
        script_args.extend(["--lookback-days", str(sp_cfg.lookback_days)])
    if sp_cfg.max_rows_per_class is not None:
        script_args.extend(["--max-rows-per-class", str(sp_cfg.max_rows_per_class)])

    job_script = pathlib.Path(__file__).resolve().parent / "job.py"
    result = run_pyspark_batch(
        gcp_config=gcp_cfg,
        spark_config=spark_cfg,
        local_script_path=job_script,
        script_args=script_args,
        batch_id_prefix=sp_cfg.batch_id_prefix,
        labels={
            "framework": "mdk",
            "stage": "spark-preprocess",
            "environment": gcp_cfg.deployment_environment,
            "pipeline_job": str(pipeline_job_name)[:63],
        },
    )

    # Verify curated row count from BigQuery for MLMD metrics
    bq_client = bigquery.Client(project=gcp_cfg.project_id)
    count_rows = list(
        bq_client.query(
            f"SELECT COUNT(*) AS row_count FROM `{sp_cfg.curated_bq_table}`"
        ).result()
    )
    row_count = int(count_rows[0]["row_count"]) if count_rows else 0
    curation_metrics.log_metric("curated_row_count", float(row_count))
    if isinstance(getattr(curation_metrics, "metadata", None), dict):
        curation_metrics.metadata["dataproc_batch_id"] = result.batch_id
        curation_metrics.metadata["dataproc_console_url"] = result.console_url
        curation_metrics.metadata["curated_bq_table"] = sp_cfg.curated_bq_table

    out_path = pathlib.Path(curated_bq_table)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sp_cfg.curated_bq_table, encoding="utf-8")
    logger.info(
        "Stage 1 Spark curation complete: table=%s | rows=%d | batch=%s",
        sp_cfg.curated_bq_table,
        row_count,
        result.batch_id,
    )
