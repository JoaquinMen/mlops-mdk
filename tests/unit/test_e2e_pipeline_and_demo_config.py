"""Unit and architectural tests for Phase 2 Task 2: serve, monitor, single e2e_ct_pipeline, and shipment_delay_demo."""

from __future__ import annotations

import pathlib
import shutil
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


def test_vertex_model_registry_and_vertex_batch_prediction_and_windowed_monitor_slots(tmp_path):
    """Verifies endpoint-free register slot, batch_predict slot outputs, and windowed target_dataset_query monitor handoff."""
    from mdk.model.batch import BatchPredictionResult
    from templates.monitoring.vertex_drift_monitor.component import monitor
    from templates.registration.vertex_model_registry.component import register
    from templates.serving.vertex_batch_prediction.component import batch_predict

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
                "experiment_name": "batch-exp",
                "deployment_environment": "dev",
                "bq_dataset_id": "ml_dataset",
                "retrain_notification_channel": "projects/fedex-mlops/notificationChannels/999",
            }
        ),
        encoding="utf-8",
    )
    pipe_cfg.write_text(yaml.safe_dump({"lite": True, "components": {}}), encoding="utf-8")
    gen_cfg.write_text(
        yaml.safe_dump(
            {
                "general": {
                    "model_name": "batch-predictor",
                    "model_inference_reference": "champion",
                },
                "model_registry": {
                    "serving_container_image_uri": "tabular-serving:latest",
                    "serving_container_ports": [8080],
                    "model_version_aliases": ["champion"],
                },
                "batch_prediction": {
                    "input_uri": "bq://{project_id}.{bq_dataset_id}.unlabeled_rows",
                    "output_uri": "bq://{project_id}.{bq_dataset_id}.batch_predictions",
                    "batch_size": 1000,
                    "starting_replica_count": 2,
                    "run_monitoring": True,
                },
                "model_monitoring": {
                    "baseline_dataset_uri": "bq://{project_id}.{bq_dataset_id}.baseline_rows",
                    "model_monitor_display_name": "batch-monitor",
                    "model_monitor_job_display_name": "batch-drift-job",
                    "feature_fields_schema_map": {"f1": "float"},
                    "retraining": {
                        "set_up_retraining": True,
                        "training_pipeline_name": "batch_training",
                        "inference_pipeline_name": "batch_inference",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Endpoint-free register slot uploads @champion + ModelEvaluation + model_card.json (never calls deploy_model)
    trained_model = _fake_artifact(uri="gs://fedex-mlops-data/staging/model_dir")
    scalar_metrics = _fake_artifact(
        metadata={"roc_auc": 0.91, "f1": 0.84, "feature_group_id": "fg_x"}
    )
    reg_model = _fake_artifact()

    with (
        patch(
            "mdk.model.registry.upload_model",
            return_value="projects/123/locations/us-central1/models/777@1",
        ) as mock_upload,
        patch(
            "mdk.model.registry.import_model_evaluation_to_vertex",
            return_value="projects/123/locations/us-central1/models/777/evaluations/1",
        ) as mock_eval,
        patch(
            "mdk.model.registry.upload_model_card",
            return_value="gs://fedex-mlops-data/staging/model_dir/model_card.json",
        ) as mock_card,
        patch("mdk.model.deployment.deploy_model") as mock_deploy,
    ):
        register.python_func(
            gcp_config_filename=str(gcp_cfg),
            pipeline_config_filename=str(pipe_cfg),
            general_config_filename=str(gen_cfg),
            pipeline_job_name="train-job-1",
            trained_model=trained_model,
            scalar_metrics=scalar_metrics,
            registered_model=reg_model,
        )

    mock_upload.assert_called_once()
    mock_eval.assert_called_once()
    mock_card.assert_called_once()
    mock_deploy.assert_not_called()
    assert reg_model.uri == "projects/123/locations/us-central1/models/777@1"

    # 2. batch_predict slot emits serving_target (canonical BQ URI + windowed target_dataset_query) and lowercase 'true'
    batch_job_art = _fake_artifact()
    serving_target_art = _fake_artifact()
    run_mon_file = tmp_path / "run_monitoring.txt"

    fake_result = BatchPredictionResult(
        batch_job_resource_name="projects/123/locations/us-central1/batchPredictionJobs/888",
        model_resource_name="projects/123/locations/us-central1/models/777@1",
        model_version_id="1",
        canonical_output_uri="bq://fedex-mlops.ml_dataset.batch_predictions",
        batch_window_id="win-20261112",
        window_date="2026-11-12",
        rows_written=6000,
        error_rate=0.0,
        target_dataset_query=(
            "SELECT `f1`, `prediction_score` FROM `fedex-mlops.ml_dataset.batch_predictions` "
            "WHERE DATE(prediction_timestamp) = '2026-11-12' AND batch_window_id = 'win-20261112'"
        ),
    )

    with patch(
        "mdk.model.batch.run_batch_prediction_and_consolidate",
        return_value=fake_result,
    ):
        batch_predict.python_func(
            gcp_config_filename=str(gcp_cfg),
            pipeline_config_filename=str(pipe_cfg),
            general_config_filename=str(gen_cfg),
            pipeline_job_name="batch-infer-job-1",
            batch_job_artifact=batch_job_art,
            serving_target=serving_target_art,
            run_monitoring=str(run_mon_file),
        )

    assert run_mon_file.read_text(encoding="utf-8") == "true"
    assert serving_target_art.uri == "bq://fedex-mlops.ml_dataset.batch_predictions"
    assert "batch_window_id = 'win-20261112'" in serving_target_art.metadata["target_dataset_query"]

    # 3. monitor slot with empty baseline_dataset_uri='' resolves config baseline_dataset_uri and prioritizes target_dataset_query
    mon_job_art = _fake_artifact()
    mon_sched_art = _fake_artifact()
    fake_mon_provider = MagicMock()
    fake_mon_provider.set_up_monitoring.return_value = ("https://console.cloud.google.com/jobs/j9", None)

    with patch(
        "templates.monitoring.vertex_drift_monitor.component.VertexAIMonitoringProvider",
        return_value=fake_mon_provider,
    ) as mock_mon_cls:
        monitor.python_func(
            gcp_config_filename=str(gcp_cfg),
            pipeline_config_filename=str(pipe_cfg),
            general_config_filename=str(gen_cfg),
            serving_target=serving_target_art,
            baseline_dataset_uri="",
            monitoring_job=mon_job_art,
            monitoring_schedule=mon_sched_art,
        )

    mon_app_cfg = mock_mon_cls.call_args.kwargs["config"]
    assert mon_app_cfg.monitoring.target_dataset_query == fake_result.target_dataset_query
    assert mon_app_cfg.monitoring.target_dataset_uri is None
    assert mon_app_cfg.monitoring.target_endpoint is None
    fake_mon_provider.set_up_monitoring.assert_called_once_with(
        baseline_dataset_uri="bq://fedex-mlops.ml_dataset.baseline_rows",
        notification_channels=["projects/fedex-mlops/notificationChannels/999"],
    )


def test_pipeline_templates_own_contracts_and_shipment_delay_demo_validation():
    """Every pipeline template owns its slot contract + scaffold; config-only models validate into isolated KFP v2 IR."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    from mdk.util.framework import discover_pipeline_scaffolds, read_pipeline_slot_contracts

    # Invariant 1: At least one pipeline template; each declares SLOT_CONTRACTS and ships a scaffold/.
    pipeline_files = sorted((repo_root / "templates" / "pipelines").glob("*/pipeline.py"))
    assert pipeline_files, "templates/pipelines/ must contain at least one pipeline template"
    with_scaffold = discover_pipeline_scaffolds(repo_root / "templates" / "pipelines")
    for pipeline_file in pipeline_files:
        contracts = read_pipeline_slot_contracts(pipeline_file)
        assert contracts, f"{pipeline_file} must declare a literal SLOT_CONTRACTS dict"
        assert pipeline_file.parent.name in with_scaffold, f"{pipeline_file.parent} must ship scaffold/"
    assert set(read_pipeline_slot_contracts(repo_root / "templates/pipelines/e2e_ct_pipeline/pipeline.py")) == {
        "preprocess",
        "train",
        "evaluate",
        "serve",
        "monitor",
    }
    assert set(read_pipeline_slot_contracts(repo_root / "templates/pipelines/ct_training_pipeline/pipeline.py")) == {
        "preprocess",
        "train",
        "evaluate",
        "register",
    }
    assert set(read_pipeline_slot_contracts(repo_root / "templates/pipelines/batch_inference_pipeline/pipeline.py")) == {
        "batch_predict",
        "monitor",
    }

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

    # Invariant 4: Zero generated .yml files polluted into templates/ (hand-authored scaffold/ excluded)
    template_ymls = [
        p for p in (repo_root / "templates").rglob("*.yml") if "scaffold" not in p.parts
    ]
    assert template_ymls == []

    ir_doc = yaml.safe_load(compiled_ir_path.read_text())
    ir_text = compiled_ir_path.read_text()
    assert "deploymentSpec" in ir_doc
    assert "promote-blessed-challenger" in ir_text


def test_every_pipeline_scaffold_initializes_a_valid_model(tmp_path, monkeypatch):
    """`mdk init --pipeline <template>` on each real scaffold must pass `mdk validate` (catches stale scaffolds in CI)."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    shutil.copytree(
        repo_root / "templates",
        tmp_path / "templates",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    monkeypatch.chdir(tmp_path)

    from mdk.cli.init import init
    from mdk.cli.validate import validate_model
    from mdk.util.framework import discover_pipeline_scaffolds

    scaffolds = discover_pipeline_scaffolds()
    assert "e2e_ct_pipeline" in scaffolds
    for template_name in scaffolds:
        model_name = f"scaffold_{template_name}"
        init(model_name=model_name, pipeline=template_name)
        model_dir = tmp_path / "models" / model_name
        assert "${" not in (model_dir / "config" / "pipeline_config.yml").read_text()
        assert "${" not in (model_dir / "config" / "config.yml").read_text()
        assert validate_model(model_name)["valid"] is True


def test_core_mdk_package_never_references_concrete_templates_or_demo_names():
    """src/mdk/ must stay template- and domain-agnostic: no catalog module, demo model, pipeline key, or image names."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    forbidden: set[str] = set()
    for category in (repo_root / "templates").iterdir():
        if not category.is_dir() or category.name == "images" or category.name.startswith(("_", ".")):
            continue
        forbidden.update(
            p.name for p in category.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))
        )
    for model_dir in (repo_root / "models").iterdir():
        cfg_path = model_dir / "config" / "pipeline_config.yml"
        if not cfg_path.is_file():
            continue
        forbidden.update({model_dir.name, model_dir.name.replace("_", "-")})
        cfg = yaml.safe_load(cfg_path.read_text())
        forbidden.update(cfg.get("pipelines", {}))
        forbidden.update(img["artifact"] for img in cfg.get("images", {}).values())
    assert {"e2e_ct_pipeline", "xgboost_sklearn", "shipment_delay_demo", "standard:latest"} <= forbidden

    offenders = sorted(
        f"{py_file.relative_to(repo_root)}: {token}"
        for py_file in (repo_root / "src" / "mdk").rglob("*.py")
        for token in forbidden
        if token in py_file.read_text(encoding="utf-8")
    )
    assert offenders == []

    # Domain column names must NEVER be hardcoded in src/mdk/ OR templates/ (including serving container!)
    domain_columns = {
        "shipment_id",
        "dispatch_timestamp",
        "distance_miles",
        "package_weight_lbs",
        "weather_severity_index",
        "hub_utilization_pct",
        "carrier_tier",
        "origin_region",
        "destination_region",
        "is_delayed",
    }
    domain_offenders = sorted(
        f"{py_file.relative_to(repo_root)}: {col}"
        for root_dir in (repo_root / "src" / "mdk", repo_root / "templates")
        for py_file in root_dir.rglob("*.py")
        for col in domain_columns
        if col in py_file.read_text(encoding="utf-8")
    )
    assert domain_offenders == []
