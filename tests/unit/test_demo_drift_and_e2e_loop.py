"""Unit and offline end-to-end closed-loop tests for Phase 4: shipment_generator, seed-data, simulate-drift, CI/CD & README."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import yaml
from fastapi.testclient import TestClient


def _fake_artifact(path: str, metadata: dict | None = None) -> SimpleNamespace:
    metrics_logged: dict[str, float] = dict(metadata or {})

    def log_metric(k: str, v: float) -> None:
        metrics_logged[k] = float(v)

    def log_confusion_matrix(categories, matrix) -> None:
        metrics_logged["cm_logged"] = 1.0

    return SimpleNamespace(
        path=path,
        uri=path,
        metadata=metrics_logged,
        log_metric=log_metric,
        log_confusion_matrix=log_confusion_matrix,
    )


def test_shipment_generator_shift_and_closed_loop_challenger_promotion(tmp_path, monkeypatch):
    """Proves baseline Run #1 -> FastAPI serving -> winter-storm drift -> Challenger v2 beats Champion v1 on drifted holdout."""
    from scripts.shipment_generator import (
        generate_baseline_shipments,
        generate_drifted_shipments,
    )

    baseline_df = generate_baseline_shipments(n_rows=1200, seed=42)
    drifted_df = generate_drifted_shipments(n_rows=900, seed=99)

    expected_cols = {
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
    assert expected_cols.issubset(set(baseline_df.columns))
    assert expected_cols.issubset(set(drifted_df.columns))

    # Winter storm must create substantial feature drift (> 0.30 absolute shift on 0..1 weather index & >15 pct hub utilization)
    weather_shift = drifted_df["weather_severity_index"].mean() - baseline_df["weather_severity_index"].mean()
    hub_shift = drifted_df["hub_utilization_pct"].mean() - baseline_df["hub_utilization_pct"].mean()
    assert weather_shift > 0.30
    assert hub_shift > 15.0

    # Run #1: Train Champion v1 on baseline shipments using real `models/shipment_delay_demo/config/config.yml`
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    demo_cfg_path = repo_root / "models" / "shipment_delay_demo" / "config" / "config.yml"
    demo_pipe_cfg_path = repo_root / "models" / "shipment_delay_demo" / "config" / "pipeline_config.yml"
    gcp_cfg_path = tmp_path / "dev.yml"
    gcp_cfg_path.write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-dev-mdk-data",
                "pipeline_staging_dir": "gs://fedex-mlops-dev-mdk-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "shipment-delay-dev",
                "deployment_environment": "dev",
                "bq_dataset_id": "ml_dataset",
            }
        )
    )

    from templates.evaluation.champion_challenger.component import evaluate
    from templates.images.serving.app.main import create_app
    from templates.preprocessing.bq_tabular.component import preprocess
    from templates.training.xgboost_sklearn.component import train

    run1_dir = tmp_path / "run1"
    run1_dir.mkdir()
    train1 = _fake_artifact(str(run1_dir / "train.parquet"))
    val1 = _fake_artifact(str(run1_dir / "val.parquet"))
    test1 = _fake_artifact(str(run1_dir / "test.parquet"))
    baseline_uri1 = run1_dir / "baseline_uri.txt"
    model1_dir = run1_dir / "model_v1"
    model1_dir.mkdir()
    model1 = _fake_artifact(str(model1_dir))
    train_metrics1 = _fake_artifact(str(run1_dir / "tm1.json"))
    metrics1 = _fake_artifact(str(run1_dir / "metrics1.json"))
    cls_metrics1 = _fake_artifact(str(run1_dir / "cls1.json"))
    blessed1_file = run1_dir / "blessed1.txt"

    mock_bq1 = MagicMock()
    mock_bq1.query.return_value.to_dataframe.return_value = baseline_df
    with patch("google.cloud.bigquery.Client", return_value=mock_bq1):
        preprocess.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(demo_pipe_cfg_path),
            general_config_filename=str(demo_cfg_path),
            train_dataset=train1,
            val_dataset=val1,
            test_dataset=test1,
            baseline_dataset_uri=str(baseline_uri1),
        )
    assert baseline_uri1.read_text().strip() == "bq://fedex-mlops.ml_dataset.shipment_delays_baseline"

    train.python_func(
        gcp_config_filename=str(gcp_cfg_path),
        pipeline_config_filename=str(demo_pipe_cfg_path),
        general_config_filename=str(demo_cfg_path),
        train_dataset=train1,
        val_dataset=val1,
        trained_model=model1,
        train_metrics=train_metrics1,
    )

    # Cold start (no existing champion in Vertex Model Registry) -> Champion v1 blessed
    with patch("mdk.model.registry.get_model_uri_for_inference", side_effect=ValueError("No champion yet")):
        evaluate.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(demo_pipe_cfg_path),
            general_config_filename=str(demo_cfg_path),
            trained_model=model1,
            test_dataset=test1,
            scalar_metrics=metrics1,
            classification_metrics=cls_metrics1,
            is_blessed=str(blessed1_file),
        )
    assert blessed1_file.read_text().strip() == "true"

    # Serve Champion v1 in FastAPI container and score live shipment instances
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(model1_dir / "model.joblib"))
    with TestClient(create_app()) as serving_client:
        sample_records = drifted_df[
            [
                "distance_miles",
                "package_weight_lbs",
                "weather_severity_index",
                "hub_utilization_pct",
                "carrier_tier",
                "origin_region",
                "destination_region",
            ]
        ].head(3).to_dict(orient="records")
        pred_resp = serving_client.post("/predict", json={"instances": sample_records})
        assert pred_resp.status_code == 200
        preds = pred_resp.json()["predictions"]
        assert len(preds) == 3
        assert all(0.0 <= float(p) <= 1.0 for p in preds)
    monkeypatch.delenv("LOCAL_MODEL_PATH", raising=False)

    # Run #2 (Post-Drift Retraining): Combine baseline + drifted feedback chronologically so test split is winter-storm regime
    combined_df = pd.concat([baseline_df, drifted_df], ignore_index=True)
    run2_dir = tmp_path / "run2"
    run2_dir.mkdir()
    train2 = _fake_artifact(str(run2_dir / "train.parquet"))
    val2 = _fake_artifact(str(run2_dir / "val.parquet"))
    test2 = _fake_artifact(str(run2_dir / "test.parquet"))
    baseline_uri2 = run2_dir / "baseline_uri2.txt"
    model2_dir = run2_dir / "model_v2"
    model2_dir.mkdir()
    model2 = _fake_artifact(str(model2_dir))
    train_metrics2 = _fake_artifact(str(run2_dir / "tm2.json"))
    metrics2 = _fake_artifact(str(run2_dir / "metrics2.json"))
    cls_metrics2 = _fake_artifact(str(run2_dir / "cls2.json"))
    blessed2_file = run2_dir / "blessed2.txt"

    mock_bq2 = MagicMock()
    mock_bq2.query.return_value.to_dataframe.return_value = combined_df
    with patch("google.cloud.bigquery.Client", return_value=mock_bq2):
        preprocess.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(demo_pipe_cfg_path),
            general_config_filename=str(demo_cfg_path),
            train_dataset=train2,
            val_dataset=val2,
            test_dataset=test2,
            baseline_dataset_uri=str(baseline_uri2),
        )

    train.python_func(
        gcp_config_filename=str(gcp_cfg_path),
        pipeline_config_filename=str(demo_pipe_cfg_path),
        general_config_filename=str(demo_cfg_path),
        train_dataset=train2,
        val_dataset=val2,
        trained_model=model2,
        train_metrics=train_metrics2,
    )

    def _download_champion_v1(gcs_uri: str, dest: str):
        pathlib.Path(dest).write_bytes((model1_dir / "model.joblib").read_bytes())

    with (
        patch("mdk.model.registry.get_model_uri_for_inference", return_value="gs://fedex-mlops-dev-mdk-data/champion/v1"),
        patch("mdk.util.storage.download", side_effect=_download_champion_v1),
    ):
        evaluate.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(demo_pipe_cfg_path),
            general_config_filename=str(demo_cfg_path),
            trained_model=model2,
            test_dataset=test2,
            scalar_metrics=metrics2,
            classification_metrics=cls_metrics2,
            is_blessed=str(blessed2_file),
        )

    assert blessed2_file.read_text().strip() == "true"
    assert metrics2.metadata["roc_auc"] > metrics2.metadata["champion_roc_auc"]


def test_seed_data_and_simulate_drift_cli_commands(tmp_path, monkeypatch):
    """Verifies mdk seed-data and mdk simulate-drift load BigQuery tables, send endpoint traffic, and trigger monitoring."""
    repo_root = tmp_path
    model_dir = repo_root / "models" / "shipment_delay_demo"
    (model_dir / "config").mkdir(parents=True)
    (model_dir / "state").mkdir(parents=True)

    real_repo = pathlib.Path(__file__).resolve().parents[2]
    (model_dir / "config" / "config.yml").write_text(
        (real_repo / "models" / "shipment_delay_demo" / "config" / "config.yml").read_text()
    )
    (model_dir / "config" / "pipeline_config.yml").write_text(
        (real_repo / "models" / "shipment_delay_demo" / "config" / "pipeline_config.yml").read_text()
    )
    (model_dir / "state" / "dev.yml").write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-dev-mdk-data",
                "pipeline_staging_dir": "gs://fedex-mlops-dev-mdk-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "shipment-delay-dev",
                "deployment_environment": "dev",
            }
        )
    )
    monkeypatch.chdir(repo_root)

    from scripts.seed_data import main as seed_main
    from scripts.seed_data import seed_data
    from scripts.simulate_drift import _trigger_on_demand_drift_job, simulate_drift
    from scripts.simulate_drift import main as drift_main

    fake_bq_client = MagicMock()
    fake_load_job = MagicMock()
    fake_bq_client.load_table_from_dataframe.return_value = fake_load_job

    with patch("scripts.seed_data.bigquery.Client", return_value=fake_bq_client):
        seeded_info = seed_data(model="shipment_delay_demo", environment="dev", rows=250)
        rc_seed = seed_main(["--model", "shipment_delay_demo", "--env", "dev", "--rows", "100"])

    assert seeded_info["rows"] == 250
    assert rc_seed == 0
    assert fake_bq_client.load_table_from_dataframe.call_count == 4
    fake_load_job.result.assert_called()

    fake_endpoint = MagicMock()
    fake_endpoint.predict.return_value = SimpleNamespace(predictions=[0.82])
    fake_monitor = MagicMock()
    fake_monitor.display_name = "shipment-delay-monitor"
    fake_mon_job = SimpleNamespace(name="projects/111/locations/us-central1/modelMonitors/m1/modelMonitoringJobs/j1")
    fake_monitor.run.return_value = fake_mon_job

    fake_bq_drift = MagicMock()
    fake_bq_drift.load_table_from_dataframe.return_value = fake_load_job

    with (
        patch("scripts.simulate_drift.bigquery.Client", return_value=fake_bq_drift),
        patch("scripts.simulate_drift.aiplatform.init"),
        patch("scripts.simulate_drift.aiplatform.Endpoint.list", return_value=[fake_endpoint]),
        patch("scripts.simulate_drift._trigger_on_demand_drift_job", return_value=fake_mon_job.name),
    ):
        drift_summary = simulate_drift(
            model="shipment_delay_demo",
            environment="dev",
            rows=120,
            online_requests=10,
        )
        rc_drift = drift_main(
            ["--model", "shipment_delay_demo", "--env", "dev", "--rows", "50", "--online-requests", "5"]
        )

    assert drift_summary["drifted_rows_appended"] == 120
    assert drift_summary["online_predictions_sent"] == 10
    assert drift_summary["monitoring_job_name"] == fake_mon_job.name
    assert rc_drift == 0
    fake_endpoint.predict.assert_called()

    # Also test `_trigger_on_demand_drift_job` directly with mocked `vertexai.resources.preview.ml_monitoring`
    fake_ml_mon = MagicMock()
    fake_ml_mon.ModelMonitor.list.return_value = [fake_monitor]
    with (
        patch("vertexai.init"),
        patch.dict("sys.modules", {"vertexai.resources.preview": SimpleNamespace(ml_monitoring=fake_ml_mon)}),
    ):
        ran_name = _trigger_on_demand_drift_job(
            project_id="fedex-mlops",
            region="us-central1",
            data_bucket="fedex-mlops-dev-mdk-data",
            monitor_display_name="shipment-delay-monitor",
            serving_window_bq_uri="bq://fedex-mlops.ml_dataset.shipment_serving_window",
            baseline_bq_uri="bq://fedex-mlops.ml_dataset.shipment_delays_baseline",
            notification_channels=["projects/fedex-mlops/notificationChannels/123"],
            feature_thresholds={"weather_severity_index": 0.12},
        )
    assert ran_name == fake_mon_job.name


    # Also test `scripts/predict_endpoint.py`
    from scripts.predict_endpoint import main as predict_main

    fake_deployed_model = SimpleNamespace(
        id="dm-123",
        model="projects/111/locations/us-central1/models/shipment-delay-predictor",
        model_version_id="3",
    )
    fake_ep_demo = MagicMock()
    fake_ep_demo.resource_name = "projects/111/locations/us-central1/endpoints/3327822024801255424"
    fake_ep_demo.list_models.return_value = [fake_deployed_model]
    fake_ep_demo.traffic_split = {"dm-123": 100}
    fake_ep_demo.predict.side_effect = [
        SimpleNamespace(predictions=[0.11], deployed_model_id="dm-123"),
        SimpleNamespace(predictions=[0.88], deployed_model_id="dm-123"),
        SimpleNamespace(predictions=[0.42], deployed_model_id="dm-123"),
    ]
    with (
        patch("scripts.predict_endpoint.aiplatform.init"),
        patch("scripts.predict_endpoint.aiplatform.Endpoint.list", return_value=[fake_ep_demo]),
    ):
        rc_pred = predict_main(["--project", "fedex-mlops", "--region", "us-central1", "--scenario", "all"])
    assert rc_pred == 0
    assert fake_ep_demo.predict.call_count == 3


def test_cicd_workflows_and_readme_extension_contracts():
    """Verifies GitHub Actions workflows and README documentation for Batch, Streaming Dataflow, and BYOC templates."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    wf_validate = repo_root / ".github" / "workflows" / "validate_templates.yml"
    wf_deploy = repo_root / ".github" / "workflows" / "build_and_deploy_pipelines.yml"
    wf_retrain = repo_root / ".github" / "workflows" / "retrain_and_challenge.yml"
    readme = repo_root / "README.md"

    assert wf_validate.is_file()
    assert wf_deploy.is_file()
    assert wf_retrain.is_file()
    assert readme.is_file()

    val_doc = yaml.safe_load(wf_validate.read_text(encoding="utf-8"))
    dep_doc = yaml.safe_load(wf_deploy.read_text(encoding="utf-8"))
    ret_doc = yaml.safe_load(wf_retrain.read_text(encoding="utf-8"))
    assert "jobs" in val_doc
    assert "jobs" in dep_doc
    assert "jobs" in ret_doc
    assert "mdk validate" in wf_validate.read_text(encoding="utf-8")
    assert "google-github-actions/auth" in wf_deploy.read_text(encoding="utf-8")
    retrain_text = wf_retrain.read_text(encoding="utf-8")
    assert "workflow_dispatch" in retrain_text
    assert "--skip-image-build" in retrain_text
    assert "mdk run" in retrain_text

    readme_text = readme.read_text(encoding="utf-8")
    for required_topic in (
        "mdk infra up",
        "scripts/seed_data.py",
        "mdk run",
        "scripts/predict_endpoint.py",
        "scripts/simulate_drift.py",
        "mdk init",
        "vertex_batch_predict",
        "RunInference",
        "BYOC",
        "docs/demo/README_BATCH_JOB_DEMO.md",
        "docs/demo/README_BATCH_JOB.md",
    ):
        assert required_topic in readme_text, f"Missing '{required_topic}' in README.md"


def test_shipment_delay_batch_model_scripts_and_readme_batch_job(tmp_path, monkeypatch):
    """Verifies shipment_delay_batch validates offline, seed_data & simulate_drift handle batch input_uri, and docs/demo/ guides exist."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo_root)

    batch_model_dir = repo_root / "models" / "shipment_delay_batch"
    assert batch_model_dir.is_dir()
    assert [p for p in batch_model_dir.rglob("*.py") if ".build" not in p.parts] == []

    from mdk.cli.validate import validate_model

    val_report = validate_model("shipment_delay_batch")
    assert val_report["valid"] is True
    assert val_report["pipelines"] == [
        "shipment_delay_batch_training",
        "shipment_delay_batch_inference",
    ]

    # Verify seed_data & simulate_drift populate unlabeled batch_prediction.input_uri for batch models
    state_dir = batch_model_dir / "state"
    state_file = state_dir / "dev.yml"
    had_state = state_file.is_file()
    original_state = state_file.read_text(encoding="utf-8") if had_state else None
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            yaml.safe_dump(
                {
                    "project_id": "fedex-mlops",
                    "region": "us-central1",
                    "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                    "data_bucket": "fedex-mlops-dev-mdk-data",
                    "pipeline_staging_dir": "gs://fedex-mlops-dev-mdk-data/staging",
                    "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                    "experiment_name": "shipment-delay-batch-dev",
                    "deployment_environment": "dev",
                    "bq_dataset_id": "ml_dataset",
                }
            ),
            encoding="utf-8",
        )

        from scripts.seed_data import seed_data
        from scripts.simulate_drift import simulate_drift

        fake_bq = MagicMock()
        fake_bq.load_table_from_dataframe.return_value = MagicMock()

        with patch("scripts.seed_data.bigquery.Client", return_value=fake_bq):
            seeded = seed_data(model="shipment_delay_batch", environment="dev", rows=120)
        assert seeded["unlabeled_batch_table"] == "fedex-mlops.ml_dataset.shipment_delays_unlabeled"
        loaded_dfs = [c.args[0] for c in fake_bq.load_table_from_dataframe.call_args_list]
        # 3rd loaded DataFrame is unlabeled batch input: retains shipment_id & dispatch_timestamp, drops is_delayed
        assert len(loaded_dfs) == 3
        assert "shipment_id" in loaded_dfs[2].columns
        assert "dispatch_timestamp" in loaded_dfs[2].columns
        assert "is_delayed" not in loaded_dfs[2].columns

        fake_bq_drift = MagicMock()
        fake_bq_drift.load_table_from_dataframe.return_value = MagicMock()
        with (
            patch("scripts.simulate_drift.bigquery.Client", return_value=fake_bq_drift),
            patch("scripts.simulate_drift.aiplatform.init"),
            patch("scripts.simulate_drift._trigger_on_demand_drift_job", return_value=None),
        ):
            drift_res = simulate_drift(
                model="shipment_delay_batch",
                environment="dev",
                rows=80,
                online_requests=0,
            )
        assert drift_res["batch_input_table"] == "fedex-mlops.ml_dataset.shipment_delays_unlabeled"
        assert drift_res["online_predictions_sent"] == 0
    finally:
        if had_state and original_state is not None:
            state_file.write_text(original_state, encoding="utf-8")
        elif state_file.is_file():
            state_file.unlink()

    # Verify all demo walkthroughs live under docs/demo/ and zero README_*.md files remain at repo root
    assert list(repo_root.glob("README_*.md")) == []
    demo_dir = repo_root / "docs" / "demo"
    for expected_doc in (
        "README_RANDOM_FOREST_DEMO.md",
        "README_FEATURE_STORE_GOVERNANCE_DEMO.md",
        "README_KNN_FEATURE_STORE_DEMO.md",
        "README_BATCH_JOB.md",
        "README_BATCH_JOB_DEMO.md",
    ):
        assert (demo_dir / expected_doc).is_file(), f"Missing docs/demo/{expected_doc}"

    readme_batch = demo_dir / "README_BATCH_JOB.md"
    rb_text = readme_batch.read_text(encoding="utf-8")
    for required in (
        "shipment_delay_batch_training",
        "shipment_delay_batch_inference",
        "vertex_model_registry",
        "vertex_batch_prediction",
        "BatchPredictionJob",
        "starting_replica_count",
        "batch_size",
        "batch_window_id",
        "mdk infra up",
        "simulate_drift.py",
        "ct-submission-service",
    ):
        assert required in rb_text, f"Missing '{required}' in docs/demo/README_BATCH_JOB.md"

    readme_batch_demo = demo_dir / "README_BATCH_JOB_DEMO.md"
    rbd_text = readme_batch_demo.read_text(encoding="utf-8")
    for required in (
        "Client Demo Guide",
        "GCP Console Checkpoint #1",
        "GCP Console Checkpoint #5",
        "shipment_delay_batch_training",
        "shipment_delay_batch_inference",
        "batch_window_id",
        "README_BATCH_JOB.md",
    ):
        assert required in rbd_text, f"Missing '{required}' in docs/demo/README_BATCH_JOB_DEMO.md"

