"""Managed Vertex AI BatchPredictionJob runner and partitioned BigQuery consolidator."""

from __future__ import annotations

import datetime
import logging
import re
from typing import Any

from google.cloud import aiplatform, aiplatform_v1, bigquery

import mdk.config
from mdk.data.db import validate_bq_table_identifier
from mdk.model.batch.models import (
    SQL_COLUMN_ID_PATTERN,
    WINDOW_ID_PATTERN,
    BatchPredictionAppConfig,
    BatchPredictionResult,
)
from mdk.model.registry import get_vertex_ai_model_object_for_inference

logger = logging.getLogger(__name__)

RESERVED_OUTPUT_COLUMNS = frozenset(
    {
        "prediction",
        "prediction_errors",
        "prediction_score",
        "prediction_timestamp",
        "batch_window_id",
        "model_version_id",
    }
)


def _format_uri(template_uri: str, gcp: mdk.config.GCPConfig) -> str:
    bq_dataset_id = getattr(gcp, "bq_dataset_id", None) or "ml_dataset"
    return template_uri.format(
        project_id=gcp.project_id,
        bq_dataset_id=bq_dataset_id,
    ).strip()


def _sanitize_window_id(raw_window_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.:-]+", "-", raw_window_id.strip()).strip("-")
    if not cleaned or not WINDOW_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Unable to derive a valid batch_window_id from '{raw_window_id}'.")
    return cleaned


def _resolve_temp_bq_table_fqn(output_info: Any, fallback_dataset_fqn: str) -> str:
    raw_table = getattr(output_info, "bigquery_output_table", None) or ""
    raw_dataset = getattr(output_info, "bigquery_output_dataset", None) or ""
    clean_table = raw_table.removeprefix("bq://").strip()
    if clean_table.count(".") == 2:
        return validate_bq_table_identifier(clean_table)
    dataset_prefix = (raw_dataset.removeprefix("bq://").strip() or fallback_dataset_fqn).rstrip(".")
    return validate_bq_table_identifier(f"{dataset_prefix}.{clean_table}")


def _build_prediction_score_sql(prediction_field: Any | None) -> str:
    if prediction_field is None:
        return "CAST(NULL AS FLOAT64)"
    ftype = (getattr(prediction_field, "field_type", "") or "").upper()
    mode = (getattr(prediction_field, "mode", "") or "").upper()
    if mode == "REPEATED":
        return "SAFE_CAST(`prediction`[SAFE_OFFSET(0)] AS FLOAT64)"
    if ftype in {"FLOAT", "FLOAT64", "INTEGER", "INT64", "NUMERIC", "BIGNUMERIC"}:
        return "CAST(`prediction` AS FLOAT64)"
    if ftype == "JSON":
        return (
            "COALESCE("
            "SAFE_CAST(JSON_VALUE(`prediction`, '$') AS FLOAT64), "
            "SAFE_CAST(JSON_VALUE(`prediction`, '$[0]') AS FLOAT64)"
            ")"
        )
    return "SAFE_CAST(CAST(`prediction` AS STRING) AS FLOAT64)"


def _build_error_predicate_sql(error_field: Any | None) -> str:
    if error_field is None:
        return "FALSE"
    mode = (getattr(error_field, "mode", "") or "").upper()
    if mode == "REPEATED":
        return "ARRAY_LENGTH(`prediction_errors`) > 0"
    return (
        "`prediction_errors` IS NOT NULL "
        "AND TRIM(CAST(`prediction_errors` AS STRING)) NOT IN ('', '[]', 'null')"
    )


def run_batch_prediction_and_consolidate(
    config: BatchPredictionAppConfig,
    default_window_id: str,
) -> BatchPredictionResult:
    """Submits a managed Vertex AI BatchPredictionJob and consolidates results idempotently."""
    gcp = config.gcp
    cfg = config.batch_prediction
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    window_date_iso = now_utc.date().isoformat()
    window_id = _sanitize_window_id(cfg.batch_window_id or default_window_id)

    staging_bucket = gcp.pipeline_staging_dir
    if not staging_bucket.startswith("gs://"):
        staging_bucket = f"gs://{staging_bucket}"

    aiplatform.init(
        project=gcp.project_id,
        location=gcp.region,
        staging_bucket=staging_bucket,
    )

    model_ref_fields = set(mdk.config.ModelReferenceConfig.model_fields.keys())
    model_ref_data = cfg.model_reference_config.model_dump(include=model_ref_fields)
    model_obj = get_vertex_ai_model_object_for_inference(
        model_reference_config_data=model_ref_data,
        gcp_project_id=gcp.project_id,
        gcp_region=gcp.region,
        expanded_model_registry_endpoint=gcp.expanded_model_registry_endpoint,
    )
    if model_obj is None:
        raise RuntimeError(
            f"No registered model found in Vertex AI Model Registry for "
            f"model_name='{cfg.model_reference_config.model_name}' "
            f"(reference='{cfg.model_reference_config.model_inference_reference}'). "
            f"Run the training pipeline first to promote a @champion version."
        )

    model_version_id = str(getattr(model_obj, "version_id", None) or "default")
    model_resource_name = str(model_obj.resource_name)
    versioned_model_name = (
        model_resource_name
        if "@" in model_resource_name
        else f"{model_resource_name}@{model_version_id}"
    )

    resolved_input_uri = _format_uri(cfg.input_uri, gcp)
    resolved_output_uri = _format_uri(cfg.output_uri, gcp)

    bigquery_source: str | None = None
    gcs_source: str | None = None
    if resolved_input_uri.startswith("bq://"):
        clean_in = validate_bq_table_identifier(resolved_input_uri)
        bigquery_source = f"bq://{clean_in}"
    else:
        gcs_source = resolved_input_uri

    bigquery_dest_prefix: str | None = None
    gcs_dest_prefix: str | None = None
    canonical_table_fqn: str | None = None
    dataset_fqn: str = ""
    if resolved_output_uri.startswith("bq://"):
        canonical_table_fqn = validate_bq_table_identifier(resolved_output_uri)
        parts = canonical_table_fqn.split(".")
        if len(parts) != 3:
            raise ValueError(
                f"BigQuery output_uri '{resolved_output_uri}' must be fully qualified as "
                "'bq://<project>.<dataset>.<table>'."
            )
        dataset_fqn = f"{parts[0]}.{parts[1]}"
        bigquery_dest_prefix = f"bq://{dataset_fqn}"
    else:
        gcs_dest_prefix = resolved_output_uri

    job_display_name = (
        f"{cfg.model_reference_config.model_name}-batch-{window_id}"[:120]
    )
    logger.info(
        "Submitting Vertex AI BatchPredictionJob '%s' | model=%s | replicas=%d | batch_size=%d",
        job_display_name,
        versioned_model_name,
        cfg.starting_replica_count,
        cfg.batch_size,
    )

    common_kwargs: dict[str, Any] = {
        "job_display_name": job_display_name,
        "instances_format": cfg.instances_format,
        "predictions_format": cfg.predictions_format,
        "gcs_source": gcs_source,
        "bigquery_source": bigquery_source,
        "gcs_destination_prefix": gcs_dest_prefix,
        "bigquery_destination_prefix": bigquery_dest_prefix,
        "machine_type": cfg.machine_type,
        "starting_replica_count": cfg.starting_replica_count,
        "max_replica_count": cfg.starting_replica_count,
        "batch_size": cfg.batch_size,
        "service_account": gcp.pipeline_service_account,
        "sync": True,
    }

    if cfg.excluded_fields:
        input_cfg = aiplatform_v1.BatchPredictionJob.InputConfig(
            instances_format=cfg.instances_format,
            bigquery_source=(
                aiplatform_v1.BigQuerySource(input_uri=bigquery_source)
                if bigquery_source
                else None
            ),
            gcs_source=(
                aiplatform_v1.GcsSource(uris=[gcs_source]) if gcs_source else None
            ),
        )
        output_cfg = aiplatform_v1.BatchPredictionJob.OutputConfig(
            predictions_format=cfg.predictions_format,
            bigquery_destination=(
                aiplatform_v1.BigQueryDestination(output_uri=bigquery_dest_prefix)
                if bigquery_dest_prefix
                else None
            ),
            gcs_destination=(
                aiplatform_v1.GcsDestination(output_uri_prefix=gcs_dest_prefix)
                if gcs_dest_prefix
                else None
            ),
        )
        v1_job_req = aiplatform_v1.BatchPredictionJob(
            display_name=job_display_name,
            model=versioned_model_name,
            input_config=input_cfg,
            instance_config=aiplatform_v1.BatchPredictionJob.InstanceConfig(
                instance_type="object",
                excluded_fields=list(cfg.excluded_fields),
            ),
            output_config=output_cfg,
            dedicated_resources=aiplatform_v1.BatchDedicatedResources(
                machine_spec=aiplatform_v1.MachineSpec(machine_type=cfg.machine_type),
                starting_replica_count=cfg.starting_replica_count,
                max_replica_count=cfg.starting_replica_count,
            ),
            manual_batch_tuning_parameters=aiplatform_v1.ManualBatchTuningParameters(
                batch_size=cfg.batch_size,
            ),
            service_account=gcp.pipeline_service_account,
        )
        job_client = aiplatform_v1.JobServiceClient(
            client_options={"api_endpoint": f"{gcp.region}-aiplatform.googleapis.com"}
        )
        created_v1 = job_client.create_batch_prediction_job(
            parent=f"projects/{gcp.project_id}/locations/{gcp.region}",
            batch_prediction_job=v1_job_req,
        )
        batch_job = aiplatform.BatchPredictionJob(
            batch_prediction_job_name=created_v1.name
        )
        batch_job.wait()
    else:
        batch_job = model_obj.batch_predict(**common_kwargs)

    output_info = getattr(batch_job, "output_info", None)

    if canonical_table_fqn is None:
        gcs_out_dir = (
            getattr(output_info, "gcs_output_directory", None) or resolved_output_uri
        )
        return BatchPredictionResult(
            batch_job_resource_name=str(batch_job.resource_name),
            model_resource_name=versioned_model_name,
            model_version_id=model_version_id,
            canonical_output_uri=str(gcs_out_dir),
            batch_window_id=window_id,
            window_date=window_date_iso,
            rows_written=0,
            error_rate=0.0,
            target_dataset_query="",
        )

    temp_table_fqn = _resolve_temp_bq_table_fqn(output_info, dataset_fqn)
    bq_client = bigquery.Client(project=gcp.project_id, location=gcp.region)
    temp_table = bq_client.get_table(temp_table_fqn)

    schema_by_name: dict[str, Any] = {}
    passthrough_cols: list[str] = []
    for field in temp_table.schema:
        fname = field.name
        if not SQL_COLUMN_ID_PATTERN.fullmatch(fname):
            raise ValueError(
                f"Unsafe column identifier '{fname}' encountered in temporary table '{temp_table_fqn}'."
            )
        schema_by_name[fname] = field
        if fname not in RESERVED_OUTPUT_COLUMNS:
            passthrough_cols.append(fname)

    err_predicate = _build_error_predicate_sql(schema_by_name.get("prediction_errors"))
    stats_sql = (
        f"SELECT COUNT(*) AS total_rows, "
        f"COUNTIF({err_predicate}) AS failed_rows "
        f"FROM `{temp_table_fqn}`"
    )
    stats_rows = list(bq_client.query(stats_sql).result())
    total_rows = int(stats_rows[0].total_rows) if stats_rows else 0
    failed_rows = int(stats_rows[0].failed_rows) if stats_rows else 0

    if total_rows == 0:
        raise RuntimeError(
            f"BatchPredictionJob '{batch_job.resource_name}' produced 0 rows in '{temp_table_fqn}'."
        )

    error_rate = failed_rows / total_rows
    if error_rate > cfg.max_error_rate:
        raise RuntimeError(
            f"BatchPredictionJob row error rate {error_rate:.4f} ({failed_rows}/{total_rows}) "
            f"exceeded max_error_rate={cfg.max_error_rate:.4f}. Canonical table "
            f"'{canonical_table_fqn}' was not modified; inspect '{temp_table_fqn}'."
        )

    quoted_passthrough = ", ".join(f"`{col}`" for col in passthrough_cols)
    select_prefix = f"{quoted_passthrough}, " if quoted_passthrough else ""
    pred_score_expr = _build_prediction_score_sql(schema_by_name.get("prediction"))

    cluster_cols = ["batch_window_id"] + [
        f"`{col}`" for col in cfg.clustering_columns if col != "batch_window_id"
    ]
    cluster_clause = ", ".join(cluster_cols)

    ddl_sql = (
        f"CREATE TABLE IF NOT EXISTS `{canonical_table_fqn}` "
        f"PARTITION BY DATE(prediction_timestamp) "
        f"CLUSTER BY {cluster_clause} "
        f"AS SELECT "
        f"{select_prefix}"
        f"{pred_score_expr} AS prediction_score, "
        f"TIMESTAMP('1970-01-01T00:00:00Z') AS prediction_timestamp, "
        f"CAST('' AS STRING) AS batch_window_id, "
        f"CAST('' AS STRING) AS model_version_id "
        f"FROM `{temp_table_fqn}` "
        f"WHERE FALSE"
    )
    bq_client.query(ddl_sql).result()

    insert_cols = (
        [f"`{col}`" for col in passthrough_cols]
        + [
            "`prediction_score`",
            "`prediction_timestamp`",
            "`batch_window_id`",
            "`model_version_id`",
        ]
    )
    insert_cols_sql = ", ".join(insert_cols)

    tx_sql = (
        f"BEGIN TRANSACTION;\n"
        f"DELETE FROM `{canonical_table_fqn}` "
        f"WHERE DATE(prediction_timestamp) = @window_date "
        f"AND batch_window_id = @batch_window_id;\n"
        f"INSERT INTO `{canonical_table_fqn}` ({insert_cols_sql}) "
        f"SELECT "
        f"{select_prefix}"
        f"{pred_score_expr} AS prediction_score, "
        f"@prediction_ts AS prediction_timestamp, "
        f"@batch_window_id AS batch_window_id, "
        f"@model_version_id AS model_version_id "
        f"FROM `{temp_table_fqn}`;\n"
        f"COMMIT TRANSACTION;"
    )
    tx_cfg = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("window_date", "DATE", now_utc.date()),
            bigquery.ScalarQueryParameter("batch_window_id", "STRING", window_id),
            bigquery.ScalarQueryParameter("prediction_ts", "TIMESTAMP", now_utc),
            bigquery.ScalarQueryParameter("model_version_id", "STRING", model_version_id),
        ]
    )
    bq_client.query(tx_sql, job_config=tx_cfg).result()

    bq_client.delete_table(temp_table_fqn, not_found_ok=True)
    logger.info(
        "Consolidated %d batch predictions into '%s' (window=%s) and dropped temp table '%s'.",
        total_rows,
        canonical_table_fqn,
        window_id,
        temp_table_fqn,
    )

    monitor_cols = (
        f"{quoted_passthrough}, `prediction_score`"
        if quoted_passthrough
        else "`prediction_score`"
    )
    target_dataset_query = (
        f"SELECT {monitor_cols} "
        f"FROM `{canonical_table_fqn}` "
        f"WHERE DATE(prediction_timestamp) = '{window_date_iso}' "
        f"AND batch_window_id = '{window_id}'"
    )

    return BatchPredictionResult(
        batch_job_resource_name=str(batch_job.resource_name),
        model_resource_name=versioned_model_name,
        model_version_id=model_version_id,
        canonical_output_uri=f"bq://{canonical_table_fqn}",
        batch_window_id=window_id,
        window_date=window_date_iso,
        rows_written=total_rows,
        error_rate=error_rate,
        target_dataset_query=target_dataset_query,
    )
