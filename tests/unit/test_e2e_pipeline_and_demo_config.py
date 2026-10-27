"""Unit and architectural tests for Phase 2 Task 2: serve, monitor, single e2e_ct_pipeline, and shipment_delay_demo."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml


def _fake_artifact(uri: str = "", metadata: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        uri=uri,
        path=uri,
        metadata=dict(metadata or {}),
    )


def test_vertex_online_endpoint_and_drift_monitor_slots(tmp_path):
    """serve must resolve relative serving image, register champion & deploy; monitor must adapt to endpoint vs bq."""
    gcp_cfg = tmp_path / "dev.yml"
    pipe_cfg = tmp_path / "pipeline_config.yml"
    gen_cfg = tmp_path / "config.yml"

    gcp_cfg.write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-data",
                "pipeline_staging_dir": "gs://fedex-mlops-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "shipment-delay-exp",
                "deployment_environment": "dev",
                "retrain_notification_channel": "projects/fedex-mlops/notificationChannels/999",
            }
        )
    )
    pipe_cfg.write_text(yaml.safe_dump({"lite": True, "components": {}}))
    gen_cfg.write_text(
        yaml.safe_dump(
            {
                "general": {
                    "model_name": "shipment-delay-predictor",
                    "model_inference_reference": "champion",
                },
                "model_registry": {
                    "serving_container_image_uri": "tabular-serving:latest",
                    "serving_container_ports": [8080],
                    "model_version_aliases": ["champion"],
                    "model_labels": {"domain": "logistics"},
                },
                "deployment": {
                    "endpoint_name": "shipment-delay-endpoint",
                    "machine_type": "n1-standard-2",
                    "min_replica_count": 1,
                    "max_replica_count": 1,
                    "is_primary_deployment": True,
                },
                "model_monitoring": {
                    "model_monitor_display_name": "shipment-delay-monitor",
                    "model_monitor_job_display_name": "shipment-delay-drift-job",
                    "cron_schedule": "0 */6 * * *",
                    "window": "24h",
                    "feature_fields_schema_map": {
                        "distance_miles": "float",
                        "carrier_tier": "categorical",
                    },
                    "retraining": {
                        "set_up_retraining": True,
                        "training_pipeline_name": "shipment_delay_e2e",
                    },
                },
            }
        )
    )

    from templates.monitoring.vertex_drift_monitor.component import monitor
    from templates.serving.vertex_online_endpoint.component import serve

    trained_model = _fake_artifact(uri="gs://fedex-mlops-data/staging/model_dir")
    scalar_metrics = _fake_artifact(metadata={"roc_auc": 0.89, "f1": 0.81})
    reg_model = _fake_artifact()
    serving_target = _fake_artifact()

    captured_reg_cfg = {}

    def fake_upload_model(config, artifact_folder_uri, **kwargs):
        captured_reg_cfg["serving_uri"] = config.metadata.vertex_mr.serving_container_image_uri
        captured_reg_cfg["aliases"] = config.metadata.vertex_mr.model_version_aliases
        return "projects/123/locations/us-central1/models/777"

    with (
        patch("mdk.model.registry.upload_model", side_effect=fake_upload_model),
        patch(
            "mdk.model.deployment.deploy_model",
            return_value="projects/123/locations/us-central1/endpoints/888",
        ),
    ):
        serve.python_func(
            gcp_config_filename=str(gcp_cfg),
            pipeline_config_filename=str(pipe_cfg),
            general_config_filename=str(gen_cfg),
            pipeline_job_name="shipment-delay-job-1",
            trained_model=trained_model,
            scalar_metrics=scalar_metrics,
            registered_model=reg_model,
            serving_target=serving_target,
        )

    assert (
        captured_reg_cfg["serving_uri"]
        == "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo/tabular-serving:latest"
    )
    assert "champion" in captured_reg_cfg["aliases"]
    assert reg_model.uri == "projects/123/locations/us-central1/models/777"
    assert serving_target.uri == "projects/123/locations/us-central1/endpoints/888"

    # Now test monitor slot with real-time endpoint target
    mon_job_art = _fake_artifact()
    mon_sched_art = _fake_artifact()
    fake_mon_provider = MagicMock()
    fake_mon_provider.set_up_monitoring.return_value = (
        None,
        "https://console.cloud.google.com/schedules/s1",
    )

    with patch(
        "templates.monitoring.vertex_drift_monitor.component.VertexAIMonitoringProvider",
        return_value=fake_mon_provider,
    ) as mock_prov_cls:
        monitor.python_func(
            gcp_config_filename=str(gcp_cfg),
            pipeline_config_filename=str(pipe_cfg),
            general_config_filename=str(gen_cfg),
            serving_target=serving_target,
            baseline_dataset_uri="bq://fedex-mlops.ml_dataset.shipment_delays_baseline",
            monitoring_job=mon_job_art,
            monitoring_schedule=mon_sched_art,
        )

    mon_app_cfg = mock_prov_cls.call_args.kwargs["config"]
    assert mon_app_cfg.monitoring.target_endpoint == "projects/123/locations/us-central1/endpoints/888"
    fake_mon_provider.set_up_monitoring.assert_called_once_with(
        baseline_dataset_uri="bq://fedex-mlops.ml_dataset.shipment_delays_baseline",
        notification_channels=["projects/fedex-mlops/notificationChannels/999"],
    )
    assert mon_sched_art.uri == "https://console.cloud.google.com/schedules/s1"

    # Also verify batch/streaming BigQuery sink target (`bq://...`) switches automatically with zero code edits!
    bq_target = _fake_artifact(uri="bq://fedex-mlops.ml_dataset.batch_predictions")
    fake_mon_provider.reset_mock()
    fake_mon_provider.set_up_monitoring.return_value = ("https://console.cloud.google.com/jobs/j1", None)
    with patch(
        "templates.monitoring.vertex_drift_monitor.component.VertexAIMonitoringProvider",
        return_value=fake_mon_provider,
    ) as mock_prov_cls_batch:
        monitor.python_func(
            gcp_config_filename=str(gcp_cfg),
            pipeline_config_filename=str(pipe_cfg),
            general_config_filename=str(gen_cfg),
            serving_target=bq_target,
            baseline_dataset_uri="bq://fedex-mlops.ml_dataset.shipment_delays_baseline",
            monitoring_job=mon_job_art,
            monitoring_schedule=mon_sched_art,
        )
    batch_mon_cfg = mock_prov_cls_batch.call_args.kwargs["config"]
    assert batch_mon_cfg.monitoring.target_dataset_uri == "bq://fedex-mlops.ml_dataset.batch_predictions"
    assert batch_mon_cfg.monitoring.target_endpoint is None


def test_single_kfp_pipeline_invariant_and_shipment_delay_demo_validation():
    """Asserts strictly ONE KFP pipeline in templates/pipelines/, config-only model dir, and valid KFP v2 IR."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    # Invariant 1: Strictly ONE KFP pipeline in templates/pipelines/
    pipeline_files = sorted(
        p.relative_to(repo_root).as_posix()
        for p in (repo_root / "templates" / "pipelines").glob("*/pipeline.py")
    )
    assert pipeline_files == ["templates/pipelines/e2e_ct_pipeline/pipeline.py"]

    # Invariant 2: Zero Python files inside models/shipment_delay_demo/
    demo_dir = repo_root / "models" / "shipment_delay_demo"
    demo_py_files = [
        p for p in demo_dir.rglob("*.py") if ".build" not in p.parts
    ]
    assert demo_py_files == []

    # Invariant 3: mdk validate --model shipment_delay_demo passes and compiles KFP v2 IR into .build/
    from mdk.cli.validate import validate_model
    from mdk.util.framework import ModelPaths

    report = validate_model("shipment_delay_demo")
    assert report["valid"] is True
    assert report["pipelines"] == ["shipment_delay_e2e"]

    compiled_ir_path = ModelPaths(demo_dir).get_compiled_pipeline_path("shipment_delay_e2e")
    assert compiled_ir_path.is_file()

    # Invariant 4: Zero .yml files polluted into templates/
    template_ymls = list((repo_root / "templates").rglob("*.yml"))
    assert template_ymls == []

    ir_doc = yaml.safe_load(compiled_ir_path.read_text())
    ir_text = compiled_ir_path.read_text()
    assert "deploymentSpec" in ir_doc
    assert "promote-blessed-challenger" in ir_text
