"""Unit tests for Dataproc Serverless SDK (`src/mdk/spark/`) and Spark KFP slot templates."""

from __future__ import annotations

import pathlib

import yaml

import mdk.config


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
