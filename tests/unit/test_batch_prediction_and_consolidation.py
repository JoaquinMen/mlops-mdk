"""Unit and security tests for domain-agnostic Vertex AI BatchPredictionJob & BigQuery consolidation."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml


def _write_batch_configs(
    tmp_path: pathlib.Path,
    *,
    batch_overrides: dict | None = None,
) -> tuple[str, str]:
    gcp_path = tmp_path / "dev.yml"
    gen_path = tmp_path / "config.yml"

    gcp_path.write_text(
        yaml.safe_dump(
            {
                "project_id": "acme-ml-prod",
                "region": "us-central1",
                "pipeline_service_account": "runner-sa@acme-ml-prod.iam.gserviceaccount.com",
                "data_bucket": "acme-ml-prod-data",
                "pipeline_staging_dir": "gs://acme-ml-prod-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/acme-ml-prod/ml-repo",
                "experiment_name": "churn-batch-exp",
                "deployment_environment": "dev",
                "bq_dataset_id": "ml_dataset",
            }
        ),
        encoding="utf-8",
    )

    batch_cfg = {
        "input_uri": "bq://{project_id}.{bq_dataset_id}.churn_candidates_unlabeled",
        "output_uri": "bq://{project_id}.{bq_dataset_id}.churn_batch_predictions",
        "instances_format": "bigquery",
        "predictions_format": "bigquery",
        "machine_type": "n1-standard-4",
        "starting_replica_count": 4,
        "batch_size": 1000,
        "excluded_fields": [],
        "clustering_columns": ["customer_id", "account_tier"],
        "batch_window_id": None,
        "max_error_rate": 0.0,
        "run_monitoring": True,
    }
    if batch_overrides:
        batch_cfg.update(batch_overrides)

    gen_path.write_text(
        yaml.safe_dump(
            {
                "general": {
                    "model_name": "customer-churn-classifier",
                    "model_inference_reference": "champion",
                },
                "batch_prediction": batch_cfg,
            }
        ),
        encoding="utf-8",
    )
    return str(gcp_path), str(gen_path)


def test_batch_prediction_config_validation_bounds_and_sql_identifier_guard(tmp_path):
    """Verifies batch_size ceiling (<=5000), URI scheme checks, and SQL-safe clustering_columns."""
    from mdk.model.batch import BatchPredictionAppConfig, BatchPredictionConfig

    gcp_cfg, gen_cfg = _write_batch_configs(tmp_path)
    app_cfg = BatchPredictionAppConfig.from_yaml_files(gcp_cfg, gen_cfg)
    assert app_cfg.batch_prediction.batch_size == 1000
    assert app_cfg.batch_prediction.starting_replica_count == 4
    assert app_cfg.batch_prediction.clustering_columns == ["customer_id", "account_tier"]
    assert app_cfg.batch_prediction.model_reference_config.model_name == "customer-churn-classifier"

    # Reject batch_size > 5000 (serving container max_length ceiling)
    with pytest.raises(ValueError):
        BatchPredictionConfig(
            input_uri="bq://proj.ds.in_tbl",
            output_uri="bq://proj.ds.out_tbl",
            batch_size=5001,
        )

    # Reject SQL injection in clustering_columns
    with pytest.raises(ValueError, match="clustering_columns"):
        BatchPredictionConfig(
            input_uri="bq://proj.ds.in_tbl",
            output_uri="bq://proj.ds.out_tbl",
            clustering_columns=["customer_id; DROP TABLE users--"],
        )

    # Reject > 3 clustering_columns (batch_window_id occupies slot 1 of BigQuery's 4 clustering slots)
    with pytest.raises(ValueError, match="clustering_columns"):
        BatchPredictionConfig(
            input_uri="bq://proj.ds.in_tbl",
            output_uri="bq://proj.ds.out_tbl",
            clustering_columns=["c1", "c2", "c3", "c4"],
        )

    # Reject invalid URI schemes
    with pytest.raises(ValueError, match="bq://"):
        BatchPredictionConfig(
            input_uri="https://evil.example.com/data.csv",
            output_uri="bq://proj.ds.out_tbl",
        )


def test_run_batch_prediction_and_consolidate_dynamic_passthrough_and_partitioned_tx(tmp_path):
    """Verifies @champion resolution, 1M-row replica/batch_size args, dynamic non-shipment key passthrough, and parameterized DELETE+INSERT."""
    from mdk.model.batch import BatchPredictionAppConfig, run_batch_prediction_and_consolidate

    gcp_cfg, gen_cfg = _write_batch_configs(tmp_path)
    app_cfg = BatchPredictionAppConfig.from_yaml_files(gcp_cfg, gen_cfg)

    fake_created_v1 = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/98765"
    )
    from google.cloud import aiplatform_v1

    running_v1 = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/98765",
        state=aiplatform_v1.JobState.JOB_STATE_RUNNING,
        error=None,
        completion_stats=None,
        output_info=None,
    )
    succeeded_v1 = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/98765",
        state=aiplatform_v1.JobState.JOB_STATE_SUCCEEDED,
        error=None,
        completion_stats=SimpleNamespace(successful_count=1_000_000, failed_count=0),
        output_info=SimpleNamespace(
            bigquery_output_table="predictions_2026_11_12T22_00_00_000Z",
            bigquery_output_dataset="bq://acme-ml-prod.ml_dataset",
            gcs_output_directory="",
        ),
    )
    fake_job_client = MagicMock()
    fake_job_client.create_batch_prediction_job.return_value = fake_created_v1
    fake_job_client.get_batch_prediction_job.side_effect = [running_v1, succeeded_v1]

    fake_model = MagicMock()
    fake_model.resource_name = "projects/123/locations/us-central1/models/444"
    fake_model.version_id = "9"

    # Dynamic schema on temporary BatchPredictionJob output table (arbitrary domain keys!)
    fake_schema = [
        SimpleNamespace(name="customer_id", field_type="STRING"),
        SimpleNamespace(name="account_tier", field_type="STRING"),
        SimpleNamespace(name="signup_ts", field_type="TIMESTAMP"),
        SimpleNamespace(name="monthly_spend", field_type="FLOAT"),
        SimpleNamespace(name="prediction", field_type="FLOAT"),
        SimpleNamespace(name="prediction_errors", field_type="STRING", mode="REPEATED"),
        SimpleNamespace(name="prediction_error", field_type="STRING"),
    ]
    fake_temp_table = SimpleNamespace(schema=fake_schema)

    stats_row = SimpleNamespace(total_rows=1_000_000, failed_rows=0)
    executed_queries: list[tuple[str, object]] = []

    def fake_query(sql: str, job_config=None):
        executed_queries.append((sql, job_config))
        job = MagicMock()
        if "COUNT(*)" in sql:
            job.result.return_value = [stats_row]
        else:
            job.result.return_value = []
        return job

    fake_bq_client = MagicMock()
    fake_bq_client.get_table.return_value = fake_temp_table
    fake_bq_client.query.side_effect = fake_query

    with (
        patch("mdk.model.batch.runner.aiplatform.init"),
        patch(
            "mdk.model.batch.runner.get_vertex_ai_model_object_for_inference",
            return_value=fake_model,
        ),
        patch(
            "mdk.model.batch.runner.aiplatform_v1.JobServiceClient",
            return_value=fake_job_client,
        ),
        patch("mdk.model.batch.runner.time.sleep"),
        patch("mdk.model.batch.runner.bigquery.Client", return_value=fake_bq_client),
    ):
        res = run_batch_prediction_and_consolidate(
            config=app_cfg,
            default_window_id="win-20261112-22",
        )

    # 1. Verify BatchPredictionJob uses GAPIC JobServiceClient with instance_type="object" + polls until terminal state
    fake_job_client.create_batch_prediction_job.assert_called_once()
    assert fake_job_client.get_batch_prediction_job.call_count == 2
    sent_job = fake_job_client.create_batch_prediction_job.call_args.kwargs["batch_prediction_job"]
    assert sent_job.instance_config.instance_type == "object"
    assert sent_job.input_config.bigquery_source.input_uri == (
        "bq://acme-ml-prod.ml_dataset.churn_candidates_unlabeled"
    )
    assert sent_job.output_config.bigquery_destination.output_uri == (
        "bq://acme-ml-prod.ml_dataset"
    )
    assert sent_job.dedicated_resources.starting_replica_count == 4
    assert sent_job.dedicated_resources.max_replica_count == 4
    assert sent_job.manual_batch_tuning_parameters.batch_size == 1000
    assert sent_job.service_account == "runner-sa@acme-ml-prod.iam.gserviceaccount.com"

    # 2. Verify DDL creates DATE(prediction_timestamp) partition + clustering on batch_window_id + YAML keys
    ddl_sql = next(sql for sql, _ in executed_queries if "CREATE TABLE IF NOT EXISTS" in sql)
    assert "PARTITION BY DATE(prediction_timestamp)" in ddl_sql
    assert "CLUSTER BY batch_window_id, `customer_id`, `account_tier`" in ddl_sql

    # 3. Verify parameterized transaction (DELETE + INSERT) with dynamic passthrough columns
    tx_sql, tx_job_cfg = next(
        (sql, cfg) for sql, cfg in executed_queries if "BEGIN TRANSACTION" in sql
    )
    assert "DELETE FROM `acme-ml-prod.ml_dataset.churn_batch_predictions`" in tx_sql
    assert "WHERE DATE(prediction_timestamp) = @window_date AND batch_window_id = @batch_window_id" in tx_sql
    assert "`customer_id`" in tx_sql
    assert "`signup_ts`" in tx_sql
    assert "`monthly_spend`" in tx_sql
    assert "prediction_errors" not in tx_sql
    assert "prediction_error" not in tx_sql
    param_names = {p.name for p in tx_job_cfg.query_parameters}
    assert {"window_date", "batch_window_id", "prediction_ts", "model_version_id"} <= param_names

    # 4. Verify temp predictions_ and companion errors_ tables dropped and result metadata populated
    deleted_tables = [c.args[0] for c in fake_bq_client.delete_table.call_args_list]
    assert "acme-ml-prod.ml_dataset.predictions_2026_11_12T22_00_00_000Z" in deleted_tables
    assert "acme-ml-prod.ml_dataset.errors_2026_11_12T22_00_00_000Z" in deleted_tables
    assert res.canonical_output_uri == "bq://acme-ml-prod.ml_dataset.churn_batch_predictions"
    assert res.rows_written == 1_000_000
    assert res.model_version_id == "9"
    assert "batch_window_id = 'win-20261112-22'" in res.target_dataset_query


def test_run_batch_prediction_aborts_on_missing_champion_or_high_error_rate(tmp_path):
    """Verifies fail-closed behavior when @champion is missing or row errors exceed max_error_rate."""
    from mdk.model.batch import BatchPredictionAppConfig, run_batch_prediction_and_consolidate

    gcp_cfg, gen_cfg = _write_batch_configs(tmp_path, batch_overrides={"max_error_rate": 0.01})
    app_cfg = BatchPredictionAppConfig.from_yaml_files(gcp_cfg, gen_cfg)

    # Missing @champion raises actionable RuntimeError
    with (
        patch("mdk.model.batch.runner.aiplatform.init"),
        patch(
            "mdk.model.batch.runner.get_vertex_ai_model_object_for_inference",
            return_value=None,
        ),
    ):
        with pytest.raises(RuntimeError, match="No registered model found"):
            run_batch_prediction_and_consolidate(app_cfg, default_window_id="w1")

    # High error rate aborts BEFORE modifying canonical table (both via completion_stats and SQL check)
    from google.cloud import aiplatform_v1

    fake_created_v1 = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/111"
    )
    fake_batch_job = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/111",
        state=aiplatform_v1.JobState.JOB_STATE_SUCCEEDED,
        error=None,
        completion_stats=SimpleNamespace(successful_count=0, failed_count=6000),
        output_info=SimpleNamespace(
            bigquery_output_table="predictions_err",
            bigquery_output_dataset="bq://acme-ml-prod.ml_dataset",
            gcs_output_directory="",
        ),
    )
    fake_job_client = MagicMock()
    fake_job_client.create_batch_prediction_job.return_value = fake_created_v1
    fake_job_client.get_batch_prediction_job.return_value = fake_batch_job

    fake_model = MagicMock()
    fake_model.resource_name = "projects/123/locations/us-central1/models/444"
    fake_model.version_id = "2"

    fake_bq = MagicMock()
    fake_bq.get_table.side_effect = AssertionError(
        "get_table must not be called when completion_stats already exceeds max_error_rate"
    )

    with (
        patch("mdk.model.batch.runner.aiplatform.init"),
        patch(
            "mdk.model.batch.runner.get_vertex_ai_model_object_for_inference",
            return_value=fake_model,
        ),
        patch(
            "mdk.model.batch.runner.aiplatform_v1.JobServiceClient",
            return_value=fake_job_client,
        ),
        patch("mdk.model.batch.runner.bigquery.Client", return_value=fake_bq),
    ):
        with pytest.raises(RuntimeError, match="exceeded max_error_rate"):
            run_batch_prediction_and_consolidate(app_cfg, default_window_id="w2")

    # Terminal JOB_STATE_FAILED raises RuntimeError cleanly
    failed_v1 = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/111",
        state=aiplatform_v1.JobState.JOB_STATE_FAILED,
        error=SimpleNamespace(message="Quota exceeded"),
        completion_stats=None,
        output_info=None,
    )
    fake_job_client.get_batch_prediction_job.return_value = failed_v1
    with (
        patch("mdk.model.batch.runner.aiplatform.init"),
        patch(
            "mdk.model.batch.runner.get_vertex_ai_model_object_for_inference",
            return_value=fake_model,
        ),
        patch(
            "mdk.model.batch.runner.aiplatform_v1.JobServiceClient",
            return_value=fake_job_client,
        ),
    ):
        with pytest.raises(RuntimeError, match="Quota exceeded"):
            run_batch_prediction_and_consolidate(app_cfg, default_window_id="w3")

    fake_bq.delete_table.assert_not_called()


def test_run_batch_prediction_supports_gcs_jsonl_and_excluded_fields(tmp_path):
    """Verifies GCS I/O path and excluded_fields GAPIC JobServiceClient InstanceConfig submission."""
    from google.cloud import aiplatform_v1

    from mdk.model.batch import BatchPredictionAppConfig, run_batch_prediction_and_consolidate

    gcp_cfg, gen_cfg = _write_batch_configs(
        tmp_path,
        batch_overrides={
            "input_uri": "gs://acme-ml-prod-data/input/unlabeled.jsonl",
            "output_uri": "gs://acme-ml-prod-data/output/predictions",
            "instances_format": "jsonl",
            "predictions_format": "jsonl",
            "excluded_fields": ["raw_notes_blob"],
            "clustering_columns": [],
        },
    )
    app_cfg = BatchPredictionAppConfig.from_yaml_files(gcp_cfg, gen_cfg)

    fake_created_v1 = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/555"
    )
    fake_job = SimpleNamespace(
        name="projects/123/locations/us-central1/batchPredictionJobs/555",
        state=aiplatform_v1.JobState.JOB_STATE_SUCCEEDED,
        error=None,
        completion_stats=SimpleNamespace(successful_count=500, failed_count=0),
        output_info=SimpleNamespace(
            bigquery_output_table=None,
            bigquery_output_dataset=None,
            gcs_output_directory="gs://acme-ml-prod-data/output/predictions/prediction-model-2026",
        ),
    )
    fake_job_client = MagicMock()
    fake_job_client.create_batch_prediction_job.return_value = fake_created_v1
    fake_job_client.get_batch_prediction_job.return_value = fake_job

    fake_model = MagicMock()
    fake_model.resource_name = "projects/123/locations/us-central1/models/444"
    fake_model.version_id = "3"

    with (
        patch("mdk.model.batch.runner.aiplatform.init"),
        patch(
            "mdk.model.batch.runner.get_vertex_ai_model_object_for_inference",
            return_value=fake_model,
        ),
        patch(
            "mdk.model.batch.runner.aiplatform_v1.JobServiceClient",
            return_value=fake_job_client,
        ),
    ):
        res = run_batch_prediction_and_consolidate(app_cfg, default_window_id="gcs-win-1")

    fake_job_client.create_batch_prediction_job.assert_called_once()
    fake_job_client.get_batch_prediction_job.assert_called_once_with(
        name="projects/123/locations/us-central1/batchPredictionJobs/555"
    )
    sent_job = fake_job_client.create_batch_prediction_job.call_args.kwargs["batch_prediction_job"]
    assert list(sent_job.instance_config.excluded_fields) == ["raw_notes_blob"]
    assert list(sent_job.input_config.gcs_source.uris) == [
        "gs://acme-ml-prod-data/input/unlabeled.jsonl"
    ]
    assert sent_job.output_config.gcs_destination.output_uri_prefix == (
        "gs://acme-ml-prod-data/output/predictions"
    )
    assert sent_job.manual_batch_tuning_parameters.batch_size == 1000
    assert res.canonical_output_uri == "gs://acme-ml-prod-data/output/predictions/prediction-model-2026"
    assert res.target_dataset_query == ""
