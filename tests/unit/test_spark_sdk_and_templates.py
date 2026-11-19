"""Unit tests for Dataproc Serverless SDK (`src/mdk/spark/`) and Spark KFP slot templates."""

from __future__ import annotations

import pathlib
import re
import signal
from unittest.mock import MagicMock, patch

import pytest
import yaml

import mdk.config


def _base_gcp_config(subnetwork_uri: str | None = None) -> mdk.config.GCPConfig:
    data = {
        "project_id": "test-proj",
        "region": "us-central1",
        "pipeline_service_account": "sa@test-proj.iam.gserviceaccount.com",
        "data_bucket": "test-proj-dev-mdk-data",
        "pipeline_staging_dir": "gs://test-proj-dev-mdk-data/staging",
        "artifact_registry_repo": "us-central1-docker.pkg.dev/test-proj/ml-pipelines-repo",
        "experiment_name": "exp-dev",
    }
    if subnetwork_uri is not None:
        data["spark_subnetwork_uri"] = subnetwork_uri
    return mdk.config.GCPConfig(**data)


def test_gcp_config_supports_optional_spark_subnetwork_uri(tmp_path: pathlib.Path) -> None:
    """GCPConfig accepts optional spark_subnetwork_uri while remaining backward-compatible."""
    base_state = {
        "project_id": "test-proj",
        "region": "us-central1",
        "pipeline_service_account": "sa@test-proj.iam.gserviceaccount.com",
        "data_bucket": "test-proj-dev-mdk-data",
        "pipeline_staging_dir": "gs://test-proj-dev-mdk-data/staging",
        "artifact_registry_repo": "us-central1-docker.pkg.dev/test-proj/ml-pipelines-repo",
        "experiment_name": "exp-dev",
    }

    legacy_path = tmp_path / "legacy_dev.yml"
    legacy_path.write_text(yaml.safe_dump(base_state), encoding="utf-8")
    legacy_cfg = mdk.config.GCPConfig.from_yaml_file(str(legacy_path))
    assert legacy_cfg.spark_subnetwork_uri is None

    spark_state = {
        **base_state,
        "spark_subnetwork_uri": "projects/test-proj/regions/us-central1/subnetworks/mdk-spark-dev-subnet",
    }
    spark_path = tmp_path / "spark_dev.yml"
    spark_path.write_text(yaml.safe_dump(spark_state), encoding="utf-8")
    spark_cfg = mdk.config.GCPConfig.from_yaml_file(str(spark_path))
    assert (
        spark_cfg.spark_subnetwork_uri
        == "projects/test-proj/regions/us-central1/subnetworks/mdk-spark-dev-subnet"
    )


def test_spark_models_validate_runtime_cores_jars_and_identifiers() -> None:
    """Spark Pydantic models enforce core floors, block BQ JAR collisions, and sanitize identifiers."""
    from mdk.spark.models import (
        NumericRangeFilter,
        SparkBatchConfig,
        SparkKpiConfig,
        SparkPreprocessConfig,
    )

    cfg = SparkBatchConfig()
    assert cfg.runtime_version == "2.3"
    assert cfg.properties["spark.driver.cores"] == "4"
    assert cfg.properties["spark.executor.cores"] == "4"

    # Rejects invalid Dataproc Serverless core counts (only 4, 8, 16 allowed)
    with pytest.raises(ValueError, match="spark.driver.cores"):
        SparkBatchConfig(properties={"spark.driver.cores": "2"})
    with pytest.raises(ValueError, match="spark.executor.cores"):
        SparkBatchConfig(properties={"spark.executor.cores": "32"})

    # Rejects spark-bigquery in spark.jars.packages (pre-installed on Dataproc Serverless)
    with pytest.raises(ValueError, match="spark-bigquery"):
        SparkBatchConfig(
            properties={"spark.jars.packages": "com.google.cloud.spark:spark-3.5-bigquery:0.42.0"}
        )

    # NumericRangeFilter enforces min <= max
    with pytest.raises(ValueError, match="min"):
        NumericRangeFilter(min=10.0, max=5.0)

    # Rejects unsafe BigQuery table and column identifiers
    with pytest.raises(ValueError):
        SparkPreprocessConfig(
            raw_source_bq_table="proj.ds.tbl; DROP TABLE x",
            curated_bq_table="proj.ds.curated",
        )
    with pytest.raises(ValueError):
        SparkPreprocessConfig(
            raw_source_bq_table="proj.ds.raw",
            curated_bq_table="proj.ds.curated",
            numeric_filters={"bad;col": NumericRangeFilter(min=0.0)},
        )

    # Rejects path traversal and non-GCS URIs in SparkKpiConfig
    with pytest.raises(ValueError, match="gs://"):
        SparkKpiConfig(
            input_gcs_uri="/tmp/local.parquet",
            output_kpi_bq_table="proj.ds.kpi",
            group_by_columns=["col_a"],
        )
    with pytest.raises(ValueError, match="traversal"):
        SparkKpiConfig(
            input_gcs_uri="gs://my-bucket/exports/../secret.parquet",
            output_kpi_bq_table="proj.ds.kpi",
            group_by_columns=["col_a"],
        )
    with pytest.raises(ValueError, match="group_by_columns"):
        SparkKpiConfig(
            input_gcs_uri="gs://my-bucket/exports/data.parquet",
            output_kpi_bq_table="proj.ds.kpi",
            group_by_columns=["col_a; DROP TABLE x"],
        )


def test_build_dataproc_batch_id_and_subnetwork_precedence(caplog: pytest.LogCaptureFixture) -> None:
    """Batch IDs satisfy Dataproc 4-63 lowercase regex; subnet precedence prefers config over state."""
    from mdk.spark.models import SparkBatchConfig
    from mdk.spark.runner import build_dataproc_batch_id, resolve_subnetwork_uri

    batch_id = build_dataproc_batch_id("MDK_Spark_Very_Long_Prefix_" + "X" * 60)
    assert 4 <= len(batch_id) <= 63
    assert re.fullmatch(r"[a-z][a-z0-9-]{2,61}[a-z0-9]", batch_id)

    gcp_with_subnet = _base_gcp_config("projects/p/regions/r/subnetworks/from-state")
    gcp_without_subnet = _base_gcp_config(None)

    # Precedence 1: config override wins over state
    override_cfg = SparkBatchConfig(subnetwork_uri="projects/p/regions/r/subnetworks/from-config")
    assert (
        resolve_subnetwork_uri(override_cfg, gcp_with_subnet)
        == "projects/p/regions/r/subnetworks/from-config"
    )

    # Precedence 2: state binding used when config override is None
    default_cfg = SparkBatchConfig()
    assert (
        resolve_subnetwork_uri(default_cfg, gcp_with_subnet)
        == "projects/p/regions/r/subnetworks/from-state"
    )

    # Precedence 3: fallback to None logs PGA warning
    with caplog.at_level("WARNING"):
        assert resolve_subnetwork_uri(default_cfg, gcp_without_subnet) is None
    assert "Private Google Access" in caplog.text


def test_stage_pyspark_script_content_addressed_and_guards(tmp_path: pathlib.Path) -> None:
    """stage_pyspark_script uploads deterministically via client.bucket() and blocks invalid paths."""
    from mdk.spark.runner import stage_pyspark_script

    script = tmp_path / "sample_job.py"
    script.write_text("print('ok')\n", encoding="utf-8")

    mock_blob = MagicMock()
    mock_blob.exists.return_value = False
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    with patch("mdk.spark.runner.storage.Client", return_value=mock_client):
        uri = stage_pyspark_script(
            local_script_path=script,
            bucket_name="gs://test-bucket/",
            project_id="test-proj",
        )

    assert uri.startswith("gs://test-bucket/spark_jobs/sample_job-")
    assert uri.endswith(".py")
    mock_client.bucket.assert_called_once_with("test-bucket")
    mock_blob.upload_from_filename.assert_called_once_with(str(script.resolve()))

    # Missing file or non-.py rejected
    with pytest.raises(FileNotFoundError):
        stage_pyspark_script(tmp_path / "missing.py", "test-bucket", "test-proj")
    bad_ext = tmp_path / "not_python.sh"
    bad_ext.write_text("echo hi\n", encoding="utf-8")
    with pytest.raises(ValueError, match=".py"):
        stage_pyspark_script(bad_ext, "test-bucket", "test-proj")


def test_run_pyspark_batch_uses_regional_client_and_cancels_on_sigterm(
    tmp_path: pathlib.Path,
) -> None:
    """run_pyspark_batch targets regional Dataproc endpoint, returns result, and cancels on SIGTERM."""
    from google.cloud import dataproc_v1

    from mdk.spark.models import SparkBatchConfig
    from mdk.spark.runner import run_pyspark_batch

    script = tmp_path / "curate_job.py"
    script.write_text("import logging\n", encoding="utf-8")

    gcp_cfg = _base_gcp_config("projects/test-proj/regions/us-central1/subnetworks/mdk-spark-dev-subnet")
    spark_cfg = SparkBatchConfig(runtime_version="2.3", ttl_seconds=900)

    mock_batch_resp = MagicMock()
    mock_batch_resp.name = "projects/test-proj/locations/us-central1/batches/mdk-spark-abc123"
    mock_batch_resp.state = dataproc_v1.Batch.State.SUCCEEDED
    mock_batch_resp.state_message = ""
    mock_batch_resp.runtime_info.output_uri = "gs://test-proj-dev-mdk-data/driveroutput"

    mock_operation = MagicMock()
    mock_operation.result.return_value = mock_batch_resp

    mock_dp_client = MagicMock()
    mock_dp_client.create_batch.return_value = mock_operation

    with (
        patch("mdk.spark.runner.stage_pyspark_script", return_value="gs://test-proj-dev-mdk-data/spark_jobs/curate_job-deadbeef.py"),
        patch("mdk.spark.runner.dataproc_v1.BatchControllerClient", return_value=mock_dp_client) as client_cls,
    ):
        result = run_pyspark_batch(
            gcp_config=gcp_cfg,
            spark_config=spark_cfg,
            local_script_path=script,
            script_args=["--source-table", "test-proj.ml_dataset.raw"],
            batch_id_prefix="mdk-curate",
            labels={"env": "dev"},
        )

    client_cls.assert_called_once_with(
        client_options={"api_endpoint": "us-central1-dataproc.googleapis.com:443"}
    )
    req = mock_dp_client.create_batch.call_args.kwargs["request"]
    assert req.parent == "projects/test-proj/locations/us-central1"
    assert req.batch.pyspark_batch.main_python_file_uri.endswith("curate_job-deadbeef.py")
    assert list(req.batch.pyspark_batch.args) == ["--source-table", "test-proj.ml_dataset.raw"]
    assert req.batch.runtime_config.version == "2.3"
    assert req.batch.environment_config.execution_config.service_account == gcp_cfg.pipeline_service_account
    assert (
        req.batch.environment_config.execution_config.subnetwork_uri
        == "projects/test-proj/regions/us-central1/subnetworks/mdk-spark-dev-subnet"
    )
    assert req.batch.environment_config.execution_config.staging_bucket == "test-proj-dev-mdk-data"
    assert result.state == "SUCCEEDED"
    assert "console.cloud.google.com/dataproc/batches/us-central1/" in result.console_url

    # Verify SIGTERM triggers operation cancel & batch delete and restores prior handler
    captured_handlers: dict[int, object] = {}
    original_handler = signal.getsignal(signal.SIGTERM)

    def _wait_and_trigger_sigterm(*_args, **_kwargs):
        handler = captured_handlers[signal.SIGTERM]
        assert callable(handler)
        handler(signal.SIGTERM, None)
        raise InterruptedError("cancelled")

    mock_op_cancel = MagicMock()
    mock_op_cancel.result.side_effect = _wait_and_trigger_sigterm
    mock_dp_cancel = MagicMock()
    mock_dp_cancel.create_batch.return_value = mock_op_cancel

    def _fake_signal(sig, handler):
        prev = captured_handlers.get(sig, original_handler)
        captured_handlers[sig] = handler
        return prev

    with (
        patch("mdk.spark.runner.stage_pyspark_script", return_value="gs://b/spark_jobs/j.py"),
        patch("mdk.spark.runner.dataproc_v1.BatchControllerClient", return_value=mock_dp_cancel),
        patch("mdk.spark.runner.signal.signal", side_effect=_fake_signal),
        pytest.raises(RuntimeError, match="cancelled"),
    ):
        run_pyspark_batch(
            gcp_config=gcp_cfg,
            spark_config=spark_cfg,
            local_script_path=script,
            script_args=[],
            batch_id_prefix="mdk-cancel",
        )

    mock_op_cancel.cancel.assert_called_once()
    mock_dp_cancel.delete_batch.assert_called_once()
    assert captured_handlers[signal.SIGTERM] is original_handler
