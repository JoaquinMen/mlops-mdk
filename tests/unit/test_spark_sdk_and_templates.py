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


def test_stage1_dataproc_spark_curate_job_hygiene_and_component(tmp_path: pathlib.Path) -> None:
    """Stage 1 PySpark job compiles cleanly without banned patterns, and KFP slot wires outputs."""
    import json
    import py_compile

    from mdk.spark.models import SparkBatchResult
    from templates.preprocessing.dataproc_spark_curate import component as curate_comp
    from templates.preprocessing.dataproc_spark_curate import job as curate_job

    # 1. Static hygiene & syntax verification on PySpark script
    job_path = pathlib.Path(curate_job.__file__)
    py_compile.compile(str(job_path), doraise=True)
    src = job_path.read_text(encoding="utf-8")
    assert '.master("local' not in src
    assert ".master('local" not in src
    assert "spark.jars.packages" not in src
    assert "print(" not in src

    # 2. Pure-Python argument & filter parsing
    parsed = curate_job.parse_args(
        [
            "--source-table",
            "proj.ds.raw_events",
            "--curated-table",
            "proj.ds.curated_events",
            "--timestamp-column",
            "event_ts",
            "--target-column",
            "label",
            "--id-columns-json",
            json.dumps(["entity_id"]),
            "--numeric-filters-json",
            json.dumps({"metric_a": {"min": 0.0, "max": 100.0}}),
            "--deduplicate",
            "true",
        ]
    )
    filters = curate_job.build_numeric_filter_specs(parsed.numeric_filters_json)
    assert filters == [("metric_a", 0.0, 100.0)]

    # 3. KFP slot execution (mocked Dataproc + BQ row count)
    gcp_path = tmp_path / "dev.yml"
    gcp_path.write_text(
        yaml.safe_dump(_base_gcp_config("projects/test-proj/regions/us-central1/subnetworks/s").model_dump(mode="json")),
        encoding="utf-8",
    )
    gen_cfg = {
        "general": {"model_name": "generic-spark-model", "model_inference_reference": "champion"},
        "spark": {"runtime_version": "2.3"},
        "spark_preprocessing": {
            "raw_source_bq_table": "{project_id}.{bq_dataset_id}.raw_events",
            "curated_bq_table": "{project_id}.{bq_dataset_id}.curated_events",
            "deduplicate": True,
            "numeric_filters": {"metric_a": {"min": 0.0, "max": 10.0}},
        },
        "preprocessing": {
            "source_bq_table": "{project_id}.{bq_dataset_id}.raw_events",
            "timestamp_column": "event_ts",
            "id_columns": ["entity_id"],
            "target_column": "label",
            "numeric_features": ["metric_a"],
            "categorical_features": ["cat_a"],
        },
    }
    gen_path = tmp_path / "config.yml"
    gen_path.write_text(yaml.safe_dump(gen_cfg), encoding="utf-8")

    curated_out = tmp_path / "curated_bq_table.txt"
    metrics_artifact = MagicMock()
    metrics_artifact.metadata = {}

    fake_result = SparkBatchResult(
        batch_id="mdk-spark-curate-1",
        batch_resource_name="projects/test-proj/locations/us-central1/batches/mdk-spark-curate-1",
        state="SUCCEEDED",
        staged_script_uri="gs://test-proj-dev-mdk-data/spark_jobs/job-abc.py",
        console_url="https://console.cloud.google.com/dataproc/batches/us-central1/mdk-spark-curate-1/monitoring?project=test-proj",
    )
    fake_bq_client = MagicMock()
    fake_row = MagicMock()
    fake_row.__getitem__.side_effect = lambda k: 4200 if k == "row_count" else None
    fake_bq_client.query.return_value.result.return_value = [fake_row]

    with (
        patch("templates.preprocessing.dataproc_spark_curate.component.run_pyspark_batch", return_value=fake_result) as mock_run,
        patch("templates.preprocessing.dataproc_spark_curate.component.bigquery.Client", return_value=fake_bq_client),
    ):
        curate_comp.spark_preprocess.python_func(
            gcp_config_filename=str(gcp_path),
            pipeline_config_filename="unused.yml",
            general_config_filename=str(gen_path),
            pipeline_job_name="pipe-job-123",
            curated_bq_table=str(curated_out),
            curation_metrics=metrics_artifact,
        )

    assert curated_out.read_text(encoding="utf-8").strip() == "test-proj.ml_dataset.curated_events"
    mock_run.assert_called_once()
    metrics_artifact.log_metric.assert_any_call("curated_row_count", 4200.0)


def test_stage2_bq_tabular_export_writes_spark35_microsecond_parquet(tmp_path: pathlib.Path) -> None:
    """bq_tabular_export reads curated_bq_table, splits chronologically, and exports timestamp[us] Parquet."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from templates.preprocessing.bq_tabular_export import component as export_comp

    gcp_path = tmp_path / "dev.yml"
    gcp_path.write_text(yaml.safe_dump(_base_gcp_config().model_dump(mode="json")), encoding="utf-8")
    gen_cfg = {
        "general": {"model_name": "generic-spark-model", "model_inference_reference": "champion"},
        "preprocessing": {
            "source_bq_table": "{project_id}.{bq_dataset_id}.raw_events",
            "timestamp_column": "event_ts",
            "id_columns": ["entity_id"],
            "target_column": "label",
            "numeric_features": ["metric_a"],
            "categorical_features": ["cat_a"],
            "train_split": 0.70,
            "val_split": 0.15,
            "test_split": 0.15,
            "export_split": "test",
            "export_gcs_uri": "gs://{data_bucket}/spark_exports/{model_name}/test/data.parquet",
        },
    }
    gen_path = tmp_path / "config.yml"
    gen_path.write_text(yaml.safe_dump(gen_cfg), encoding="utf-8")

    # Nanosecond UTC timestamps (default in pandas) MUST be coerced to microsecond precision for Spark 3.5
    n_rows = 40
    df = pd.DataFrame(
        {
            "entity_id": [f"E-{i:03d}" for i in range(n_rows)],
            "event_ts": pd.date_range("2026-09-01", periods=n_rows, freq="h", tz="UTC").astype(
                "datetime64[ns, UTC]"
            ),
            "metric_a": [float(i) for i in range(n_rows)],
            "cat_a": ["G1" if i % 2 == 0 else "G2" for i in range(n_rows)],
            "label": [i % 2 for i in range(n_rows)],
        }
    )

    fake_bq_client = MagicMock()
    fake_bq_client.query.return_value.to_dataframe.return_value = df

    train_art = MagicMock(path=str(tmp_path / "train.parquet"), metadata={})
    val_art = MagicMock(path=str(tmp_path / "val.parquet"), metadata={})
    test_art = MagicMock(path=str(tmp_path / "test.parquet"), metadata={})
    exported_uri_out = tmp_path / "exported_uri.txt"

    uploaded_parquet_copy = tmp_path / "uploaded_copy.parquet"

    def _capture_upload(local_path: str, gcs_uri: str) -> None:
        uploaded_parquet_copy.write_bytes(pathlib.Path(local_path).read_bytes())
        assert gcs_uri == "gs://test-proj-dev-mdk-data/spark_exports/generic-spark-model/test/data.parquet"

    with (
        patch("templates.preprocessing.bq_tabular_export.component.bigquery.Client", return_value=fake_bq_client),
        patch("templates.preprocessing.bq_tabular_export.component.mdk.util.storage.upload", side_effect=_capture_upload),
    ):
        export_comp.preprocess.python_func(
            gcp_config_filename=str(gcp_path),
            pipeline_config_filename="unused.yml",
            general_config_filename=str(gen_path),
            curated_bq_table="test-proj.ml_dataset.curated_events",
            train_dataset=train_art,
            val_dataset=val_art,
            test_dataset=test_art,
            exported_dataset_uri=str(exported_uri_out),
        )

    # Confirm BQ query targeted the curated table passed from Stage 1
    executed_sql = fake_bq_client.query.call_args.args[0]
    assert "test-proj.ml_dataset.curated_events" in executed_sql
    assert (
        exported_uri_out.read_text(encoding="utf-8").strip()
        == "gs://test-proj-dev-mdk-data/spark_exports/generic-spark-model/test/data.parquet"
    )

    # Critical Spark 3.5 guardrail: Parquet schema must store microsecond timestamps, NEVER nanoseconds
    schema = pq.read_schema(uploaded_parquet_copy)
    ts_field = schema.field("event_ts")
    assert pa.types.is_timestamp(ts_field.type)
    assert ts_field.type.unit == "us"
    exported_df = pd.read_parquet(uploaded_parquet_copy)
    assert len(exported_df) == 6  # 15% tail of 40 rows


def test_stage3_dataproc_spark_kpi_pandas_math_and_central_metrics(tmp_path: pathlib.Path) -> None:
    """Stage 3 Pandas UDF math computes grouped KPIs accurately, and KFP slot emits central_metrics event='kpi'."""
    import py_compile

    import pandas as pd

    from mdk.spark.models import SparkBatchResult
    from templates.evaluation.dataproc_spark_kpi import component as kpi_comp
    from templates.evaluation.dataproc_spark_kpi import job as kpi_job

    # 1. PySpark script hygiene & syntax
    job_path = pathlib.Path(kpi_job.__file__)
    py_compile.compile(str(job_path), doraise=True)
    src = job_path.read_text(encoding="utf-8")
    assert '.master("local' not in src
    assert "spark.jars.packages" not in src
    assert "print(" not in src

    # 2. Pure-Pandas grouped KPI math (runs inside applyInPandas on Dataproc Serverless workers)
    group_pdf = pd.DataFrame(
        {
            "dim_a": ["NORTH", "NORTH", "NORTH", "NORTH"],
            "dim_b": ["FAST", "FAST", "FAST", "FAST"],
            "event_ts": pd.to_datetime(
                [
                    "2026-09-25T00:00:00Z",
                    "2026-09-26T00:00:00Z",
                    "2026-09-27T00:00:00Z",
                    "2026-09-28T00:00:00Z",
                ]
            ),
            "metric_x": [10.0, 20.0, 30.0, 40.0],
            "label": [0, 1, 1, 1],
        }
    )
    out_pdf = kpi_job.compute_group_kpis(
        group_pdf,
        group_by_cols=["dim_a", "dim_b"],
        numeric_kpi_cols=["metric_x"],
        target_col="label",
        timestamp_col="event_ts",
        model_name="generic-spark-model",
        run_id="pipe-kpi-1",
        computed_at_iso="2026-11-19T15:00:00+00:00",
    )
    assert len(out_pdf) == 1
    row = out_pdf.iloc[0]
    assert row["dim_a"] == "NORTH"
    assert row["dim_b"] == "FAST"
    assert int(row["record_count"]) == 4
    assert int(row["positive_count"]) == 3
    assert pytest.approx(float(row["positive_rate"]), rel=1e-6) == 0.75
    assert pytest.approx(float(row["metric_x_mean"]), rel=1e-6) == 25.0
    assert pytest.approx(float(row["metric_x_p50"]), rel=1e-6) == 25.0
    assert float(row["metric_x_p95"]) >= 38.0
    assert row["run_id"] == "pipe-kpi-1"

    # 3. KFP slot execution: submits batch, runs parameterized BQ summary query, emits central_metrics(event='kpi')
    gcp_path = tmp_path / "dev.yml"
    gcp_path.write_text(
        yaml.safe_dump(_base_gcp_config("projects/test-proj/regions/us-central1/subnetworks/s").model_dump(mode="json")),
        encoding="utf-8",
    )
    gen_cfg = {
        "general": {"model_name": "generic-spark-model", "model_inference_reference": "champion"},
        "spark": {"runtime_version": "2.3"},
        "preprocessing": {
            "timestamp_column": "event_ts",
            "target_column": "label",
            "numeric_features": ["metric_x"],
            "categorical_features": ["dim_a", "dim_b"],
        },
        "spark_kpi": {
            "input_gcs_uri": "gs://{data_bucket}/spark_exports/{model_name}/test/data.parquet",
            "output_kpi_bq_table": "{project_id}.{bq_dataset_id}.generic_kpi_metrics",
            "group_by_columns": ["dim_a", "dim_b"],
            "numeric_kpi_columns": ["metric_x"],
            "emit_central_metrics": True,
        },
    }
    gen_path = tmp_path / "config.yml"
    gen_path.write_text(yaml.safe_dump(gen_cfg), encoding="utf-8")

    kpi_art = MagicMock(metadata={})
    kpi_metrics = MagicMock(metadata={})

    fake_result = SparkBatchResult(
        batch_id="mdk-spark-kpi-1",
        batch_resource_name="projects/test-proj/locations/us-central1/batches/mdk-spark-kpi-1",
        state="SUCCEEDED",
        staged_script_uri="gs://test-proj-dev-mdk-data/spark_jobs/job-kpi.py",
        console_url="https://console.cloud.google.com/dataproc/batches/us-central1/mdk-spark-kpi-1/monitoring?project=test-proj",
    )
    fake_bq_client = MagicMock()
    summary_row = {
        "group_count": 6,
        "total_records": 900,
        "total_positives": 270,
        "overall_positive_rate": 0.30,
    }
    fake_bq_client.query.return_value.result.return_value = [summary_row]

    with (
        patch("templates.evaluation.dataproc_spark_kpi.component.run_pyspark_batch", return_value=fake_result),
        patch("templates.evaluation.dataproc_spark_kpi.component.bigquery.Client", return_value=fake_bq_client),
        patch("templates.evaluation.dataproc_spark_kpi.component.mdk.util.central_metrics.emit_central_metric") as mock_emit,
    ):
        kpi_comp.spark_kpi.python_func(
            gcp_config_filename=str(gcp_path),
            pipeline_config_filename="unused.yml",
            general_config_filename=str(gen_path),
            pipeline_job_name="pipe-kpi-1",
            kpi_table_artifact=kpi_art,
            kpi_metrics=kpi_metrics,
        )

    assert kpi_art.uri == "bq://test-proj.ml_dataset.generic_kpi_metrics"
    kpi_metrics.log_metric.assert_any_call("group_count", 6.0)
    kpi_metrics.log_metric.assert_any_call("total_records", 900.0)
    # Parameterized query check
    q_cfg = fake_bq_client.query.call_args.kwargs["job_config"]
    assert any(p.name == "run_id" and p.value == "pipe-kpi-1" for p in q_cfg.query_parameters)
    mock_emit.assert_called_once()
    assert mock_emit.call_args.kwargs["event"] == "kpi"
    assert mock_emit.call_args.kwargs["model_name"] == "generic-spark-model"


def test_stage1_and_stage3_pyspark_job_entrypoints_with_mocked_pyspark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises run_curation_job and run_kpi_job end-to-end against mocked pyspark.sql modules."""
    import datetime as dt
    import json
    import sys
    import types

    from templates.evaluation.dataproc_spark_kpi import job as kpi_job
    from templates.preprocessing.dataproc_spark_curate import job as curate_job

    # Build lightweight fake pyspark.sql modules to verify Spark read/transform/write wiring offline
    class _FakeColumn:
        def isNotNull(self):
            return self

        def desc(self):
            return self

        def alias(self, _name: str):
            return self

        def __and__(self, _other):
            return self

        def __ge__(self, _other):
            return self

        def __le__(self, _other):
            return self

        def __eq__(self, _other):  # type: ignore[override]
            return self

    fake_writer = MagicMock()
    fake_writer.format.return_value = fake_writer
    fake_writer.option.return_value = fake_writer
    fake_writer.mode.return_value = fake_writer

    fake_df = MagicMock()
    fake_df.count.return_value = 100
    fake_df.filter.return_value = fake_df
    fake_df.withColumn.return_value = fake_df
    fake_df.drop.return_value = fake_df
    fake_df.select.return_value = fake_df
    fake_df.agg.return_value.first.return_value = {"max_ts": dt.datetime(2026, 10, 1, tzinfo=dt.timezone.utc)}
    fake_df.groupBy.return_value.applyInPandas.return_value = fake_df
    fake_df.write = fake_writer

    fake_reader = MagicMock()
    fake_reader.format.return_value = fake_reader
    fake_reader.option.return_value = fake_reader
    fake_reader.load.return_value = fake_df
    fake_reader.parquet.return_value = fake_df

    fake_spark = MagicMock()
    fake_spark.read = fake_reader

    fake_builder = MagicMock()
    fake_builder.appName.return_value = fake_builder
    fake_builder.getOrCreate.return_value = fake_spark

    fake_spark_session = MagicMock()
    fake_spark_session.builder = fake_builder

    fake_window = MagicMock()
    fake_window.partitionBy.return_value.orderBy.return_value = MagicMock()

    fake_functions = types.ModuleType("pyspark.sql.functions")
    fake_functions.col = lambda _name: _FakeColumn()  # type: ignore[attr-defined]
    fake_functions.lit = lambda _val: _FakeColumn()  # type: ignore[attr-defined]
    fake_functions.row_number = lambda: MagicMock(over=lambda _w: _FakeColumn())  # type: ignore[attr-defined]
    fake_functions.max = lambda _c: _FakeColumn()  # type: ignore[attr-defined]

    fake_types = types.ModuleType("pyspark.sql.types")
    fake_types.StringType = lambda: "string"  # type: ignore[attr-defined]
    fake_types.TimestampType = lambda: "timestamp"  # type: ignore[attr-defined]
    fake_types.LongType = lambda: "long"  # type: ignore[attr-defined]
    fake_types.DoubleType = lambda: "double"  # type: ignore[attr-defined]
    fake_types.StructField = lambda name, dtype, nullable=True: (name, dtype, nullable)  # type: ignore[attr-defined]
    fake_types.StructType = lambda fields: list(fields)  # type: ignore[attr-defined]

    fake_sql = types.ModuleType("pyspark.sql")
    fake_sql.SparkSession = fake_spark_session  # type: ignore[attr-defined]
    fake_sql.Window = fake_window  # type: ignore[attr-defined]
    fake_sql.functions = fake_functions  # type: ignore[attr-defined]
    fake_sql.types = fake_types  # type: ignore[attr-defined]

    fake_pyspark = types.ModuleType("pyspark")
    fake_pyspark.sql = fake_sql  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "pyspark", fake_pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", fake_sql)
    monkeypatch.setitem(sys.modules, "pyspark.sql.functions", fake_functions)
    monkeypatch.setitem(sys.modules, "pyspark.sql.types", fake_types)

    assert (
        curate_job.main(
            [
                "--source-table",
                "proj.ds.raw",
                "--curated-table",
                "proj.ds.curated",
                "--timestamp-column",
                "event_ts",
                "--target-column",
                "label",
                "--id-columns-json",
                json.dumps(["entity_id"]),
                "--numeric-filters-json",
                json.dumps({"metric_a": {"min": 0.0, "max": 50.0}}),
                "--deduplicate",
                "true",
                "--lookback-days",
                "14",
                "--max-rows-per-class",
                "500",
            ]
        )
        == 0
    )
    fake_writer.option.assert_any_call("writeMethod", "direct")
    fake_writer.mode.assert_any_call("overwrite")
    fake_spark.stop.assert_called()

    fake_writer.reset_mock()
    fake_spark.stop.reset_mock()

    assert (
        kpi_job.main(
            [
                "--input-gcs-uri",
                "gs://bucket/exports/test.parquet",
                "--output-kpi-table",
                "proj.ds.kpi_metrics",
                "--group-by-columns-json",
                json.dumps(["dim_a", "dim_b"]),
                "--numeric-kpi-columns-json",
                json.dumps(["metric_x"]),
                "--target-column",
                "label",
                "--timestamp-column",
                "event_ts",
                "--model-name",
                "generic-model",
                "--run-id",
                "run-99",
            ]
        )
        == 0
    )
    fake_reader.parquet.assert_called_once_with("gs://bucket/exports/test.parquet")
    fake_df.groupBy.assert_called_once_with("dim_a", "dim_b")
    fake_writer.option.assert_any_call("writeMethod", "direct")
    fake_writer.mode.assert_any_call("append")
    fake_spark.stop.assert_called_once()


def test_spark_pipelines_scaffold_validate_clone_and_domain_purity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark_online_pipeline` scaffold initializes, validates, compiles both pipelines, and clones cleanly."""
    import shutil

    repo_root = pathlib.Path(__file__).resolve().parents[2]

    # 1. Zero domain column hardcoding in Spark SDK or new Spark/export templates
    forbidden_domain_tokens = (
        "shipment_id",
        "dispatch_timestamp",
        "origin_region",
        "destination_region",
        "carrier_tier",
        "is_delayed",
        "shipment_delay_spark",
    )
    for rel_dir in (
        "src/mdk/spark",
        "templates/preprocessing/dataproc_spark_curate",
        "templates/preprocessing/bq_tabular_export",
        "templates/evaluation/dataproc_spark_kpi",
        "templates/pipelines/spark_online_pipeline",
        "templates/pipelines/spark_kpi_pipeline",
    ):
        target_dir = repo_root / rel_dir
        assert target_dir.is_dir(), f"Expected template/SDK directory: {target_dir}"
        for py_file in target_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden_domain_tokens:
                assert token not in content, f"Forbidden domain token '{token}' found in {py_file}"

    # 2. Initialize from scaffold in isolated workspace, validate both pipelines, and test `--from` re-rooting
    shutil.copytree(repo_root / "templates", tmp_path / "templates")
    (tmp_path / "models").mkdir()
    monkeypatch.chdir(tmp_path)

    from mdk.cli.init import init as cli_init
    from mdk.cli.validate import validate_model

    model_dir = cli_init(model_name="pricing_spark", pipeline="spark_online_pipeline")
    report = validate_model("pricing_spark")
    assert report["valid"] is True
    assert set(report["pipelines"]) == {"pricing_spark_train", "pricing_spark_kpi"}

    # Add a dev.yml with spark_subnetwork_uri and clone with `--from`
    (model_dir / "state" / "dev.yml").write_text(
        yaml.safe_dump(
            _base_gcp_config("projects/p/regions/us-central1/subnetworks/mdk-spark-dev-subnet").model_dump(
                mode="json"
            )
        ),
        encoding="utf-8",
    )
    cloned_dir = cli_init(model_name="pricing_spark_v2", from_model="pricing_spark")
    cloned_cfg = yaml.safe_load((cloned_dir / "config" / "config.yml").read_text(encoding="utf-8"))
    cloned_state = yaml.safe_load((cloned_dir / "state" / "dev.yml").read_text(encoding="utf-8"))

    assert cloned_cfg["spark_preprocessing"]["curated_bq_table"].endswith("pricing_spark_v2_curated")
    assert "pricing_spark_v2" in cloned_cfg["preprocessing"]["export_gcs_uri"]
    assert "pricing_spark_v2" in cloned_cfg["spark_kpi"]["input_gcs_uri"]
    assert cloned_cfg["spark_kpi"]["output_kpi_bq_table"].endswith("pricing_spark_v2_kpi_metrics")
    assert (
        cloned_state["spark_subnetwork_uri"]
        == "projects/p/regions/us-central1/subnetworks/mdk-spark-dev-subnet"
    )
    cloned_report = validate_model("pricing_spark_v2")
    assert cloned_report["valid"] is True


def test_shipment_delay_spark_showcase_model_validates_and_disables_ct() -> None:
    """models/shipment_delay_spark passes mdk validate, ships state/dev.yml, and disables CT/monitoring."""
    from mdk.cli.validate import validate_model

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    model_dir = repo_root / "models" / "shipment_delay_spark"
    assert model_dir.is_dir()

    report = validate_model("shipment_delay_spark")
    assert report["valid"] is True
    assert set(report["pipelines"]) == {"shipment_delay_spark_train", "shipment_delay_spark_kpi"}

    cfg = yaml.safe_load((model_dir / "config" / "config.yml").read_text(encoding="utf-8"))
    assert "model_monitoring" not in cfg
    assert cfg["schedules"]["shipment_delay_spark_train"] is None
    assert cfg["schedules"]["shipment_delay_spark_kpi"] is None

    state_cfg = mdk.config.GCPConfig.from_yaml_file(str(model_dir / "state" / "dev.yml"))
    assert state_cfg.spark_subnetwork_uri is not None
    assert "mdk-spark-dev-subnet" in state_cfg.spark_subnetwork_uri
    assert (repo_root / "docs" / "demo" / "README_SPARK_PIPELINE_DEMO.md").is_file()




