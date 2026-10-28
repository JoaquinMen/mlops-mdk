"""Unit, security, and IaC tests for Phase 3: Cloud Run ct_submission_service, Terraform Lite + CT, and mdk infra."""

from __future__ import annotations

import base64
import json
import pathlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml
from fastapi.testclient import TestClient


def _encode_pubsub(payload: dict) -> dict:
    raw = json.dumps(payload).encode("utf-8")
    return {
        "message": {
            "messageId": "msg-1001",
            "data": base64.b64encode(raw).decode("ascii"),
            "attributes": {"source": "vertex-model-monitoring"},
        },
        "subscription": "projects/fedex-mlops/subscriptions/mdk-ct-push-sub",
    }


def test_ct_submission_service_pubsub_drift_submission_cooldown_and_security(monkeypatch):
    """Verifies Pub/Sub decoding, retraining_config lookup, PipelineJob submission, job_error & cooldown guards, and security headers."""
    monkeypatch.setenv("DATA_BUCKET", "fedex-mlops-data")
    monkeypatch.setenv("COOLDOWN_MINUTES", "30")

    from services.ct_submission_service.main import create_app

    app = create_app()
    client = TestClient(app)

    # 1. Health endpoint + mandatory OWASP security headers
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Frame-Options"] == "DENY"
    assert health.headers["Content-Security-Policy"] == "default-src 'none'"
    assert health.headers["Cache-Control"] == "no-store"

    # 2. Strict Pydantic validation (`extra="forbid"`) rejects malformed envelopes
    bad_resp = client.post(
        "/pubsub/push",
        json={"message": {"data": "e30="}, "unexpected_field": "malicious"},
    )
    assert bad_resp.status_code == 422

    # 3. Non-empty `job_error` payload must be ACKed (HTTP 200) and NOT submit a PipelineJob
    error_envelope = _encode_pubsub(
        {
            "model_monitoring_job_name": (
                "projects/111/locations/us-central1/modelMonitors/mon789/modelMonitoringJobs/job-err"
            ),
            "job_error": {"code": 13, "message": "Internal monitoring error"},
        }
    )
    with patch("services.ct_submission_service.main.aiplatform.PipelineJob") as mock_pj_err:
        err_resp = client.post("/pubsub/push", json=error_envelope)
    assert err_resp.status_code == 200
    assert err_resp.json()["status"] == "ignored_job_error"
    assert err_resp.json()["monitor_id"] == "mon789"
    mock_pj_err.assert_not_called()

    # 4. Valid drift alert loads gs://fedex-mlops-data/retraining-configs/monitor-mon789/retraining_config.yml & submits PipelineJob
    retraining_cfg_yaml = yaml.safe_dump(
        {
            "project_id": "fedex-mlops",
            "region": "us-central1",
            "gcs_bucket_root": "gs://fedex-mlops-data",
            "pipeline_root": "gs://fedex-mlops-data/staging",
            "pipeline_runner_sa": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
            "experiment_name": "shipment-delay-exp",
            "pipeline_name": "shipment_delay_e2e",
            "training_pipeline_spec_uri": (
                "gs://fedex-mlops-data/pipelines/shipment_delay_demo/shipment_delay_e2e.yml"
            ),
            "parameters": {"environment": "dev"},
        }
    )

    drift_envelope = _encode_pubsub(
        {
            "model_monitoring_job_name": (
                "projects/111/locations/us-central1/modelMonitors/mon789/modelMonitoringJobs/job-drift-1"
            ),
            "anomaly_count": 4,
        }
    )

    fake_job_instance = MagicMock()
    fake_job_instance.resource_name = "projects/111/locations/us-central1/pipelineJobs/retrain-001"

    with (
        patch(
            "services.ct_submission_service.main.load_retraining_config_from_gcs",
            return_value=yaml.safe_load(retraining_cfg_yaml),
        ) as mock_load_cfg,
        patch("services.ct_submission_service.main.aiplatform.init") as mock_ai_init,
        patch("services.ct_submission_service.main.aiplatform.PipelineJob") as mock_pj_cls,
    ):
        mock_pj_cls.list.return_value = []
        mock_pj_cls.return_value = fake_job_instance
        ok_resp = client.post("/pubsub/push", json=drift_envelope)

    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["status"] == "submitted"
    assert body["monitor_id"] == "mon789"
    assert body["pipeline_job"] == "projects/111/locations/us-central1/pipelineJobs/retrain-001"
    mock_load_cfg.assert_called_once_with(
        bucket_name="fedex-mlops-data", monitor_id="mon789"
    )
    mock_ai_init.assert_called_once_with(project="fedex-mlops", location="us-central1")
    _, pj_kwargs = mock_pj_cls.call_args
    assert (
        pj_kwargs["template_path"]
        == "gs://fedex-mlops-data/pipelines/shipment_delay_demo/shipment_delay_e2e.yml"
    )
    assert pj_kwargs["parameter_values"] == {"environment": "dev"}
    assert pj_kwargs["labels"]["pipeline_trigger_source"] == "drift_alert"
    assert pj_kwargs["labels"]["monitor_id"] == "mon789"
    fake_job_instance.submit.assert_called_once_with(
        service_account="pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
        experiment="shipment-delay-exp",
    )

    # 5. Cooldown / active-job deduplication prevents infinite retraining loops
    recent_job = SimpleNamespace(
        state=SimpleNamespace(name="PIPELINE_STATE_SUCCEEDED"),
        update_time=datetime.now(timezone.utc) - timedelta(minutes=5),
        resource_name="projects/111/locations/us-central1/pipelineJobs/recent-000",
    )
    with (
        patch(
            "services.ct_submission_service.main.load_retraining_config_from_gcs",
            return_value=yaml.safe_load(retraining_cfg_yaml),
        ),
        patch("services.ct_submission_service.main.aiplatform.init"),
        patch("services.ct_submission_service.main.aiplatform.PipelineJob") as mock_pj_cool,
    ):
        mock_pj_cool.list.return_value = [recent_job]
        cool_resp = client.post("/pubsub/push", json=drift_envelope)

    assert cool_resp.status_code == 200
    assert cool_resp.json()["status"] == "skipped_cooldown"
    mock_pj_cool.assert_not_called()

    # 6. Cloud Monitoring incident fallback format extracts `model_monitor_id`
    incident_envelope = _encode_pubsub(
        {
            "incident": {
                "incident_id": "inc-42",
                "state": "open",
                "resource": {"labels": {"model_monitor_id": "mon999"}},
            }
        }
    )
    with (
        patch(
            "services.ct_submission_service.main.load_retraining_config_from_gcs",
            return_value=yaml.safe_load(retraining_cfg_yaml),
        ) as mock_load_inc,
        patch("services.ct_submission_service.main.aiplatform.init"),
        patch("services.ct_submission_service.main.aiplatform.PipelineJob") as mock_pj_inc,
    ):
        mock_pj_inc.list.return_value = []
        mock_pj_inc.return_value = fake_job_instance
        inc_resp = client.post("/pubsub/push", json=incident_envelope)

    assert inc_resp.status_code == 200
    assert inc_resp.json()["status"] == "submitted"
    assert inc_resp.json()["monitor_id"] == "mon999"
    mock_load_inc.assert_called_once_with(
        bucket_name="fedex-mlops-data", monitor_id="mon999"
    )

    # 6b. Cloud Logging `ModelMonitoringJobAnomaliesLogEntry` sink format extracts `model_monitor_id`
    cloud_logging_envelope = _encode_pubsub(
        {
            "insertId": "anom-001",
            "jsonPayload": {
                "@type": "type.googleapis.com/google.cloud.aiplatform.logging.ModelMonitoringJobAnomaliesLogEntry",
                "anomalyObjective": "FEATURE_DRIFT",
                "modelMonitoringJob": (
                    "projects/721087920797/locations/us-central1/modelMonitors/mon555/modelMonitoringJobs/job999"
                ),
                "totalAnomaliesCount": 3,
            },
            "logName": "projects/fedex-mlops/logs/aiplatform.googleapis.com%2Fmodel_monitoring_job_anomaly",
            "resource": {
                "type": "aiplatform.googleapis.com/ModelMonitor",
                "labels": {"model_monitor_id": "mon555", "location": "us-central1"},
            },
            "severity": "WARNING",
        }
    )
    with (
        patch(
            "services.ct_submission_service.main.load_retraining_config_from_gcs",
            return_value=yaml.safe_load(retraining_cfg_yaml),
        ) as mock_load_log,
        patch("services.ct_submission_service.main.aiplatform.init"),
        patch("services.ct_submission_service.main.aiplatform.PipelineJob") as mock_pj_log,
    ):
        mock_pj_log.list.return_value = []
        mock_pj_log.return_value = fake_job_instance
        log_resp = client.post("/pubsub/push", json=cloud_logging_envelope)

    assert log_resp.status_code == 200
    assert log_resp.json()["status"] == "submitted"
    assert log_resp.json()["monitor_id"] == "mon555"
    mock_load_log.assert_called_once_with(
        bucket_name="fedex-mlops-data", monitor_id="mon555"
    )

    # 7. Direct GCS loader test (`load_retraining_config_from_gcs`) + unrecognized payload graceful ACK
    from services.ct_submission_service.main import load_retraining_config_from_gcs

    fake_blob = MagicMock()
    fake_blob.exists.return_value = True
    fake_blob.download_as_text.return_value = retraining_cfg_yaml
    fake_bucket = MagicMock()
    fake_bucket.blob.return_value = fake_blob
    fake_storage_client = MagicMock()
    fake_storage_client.bucket.return_value = fake_bucket

    with patch("services.ct_submission_service.main.storage.Client", return_value=fake_storage_client):
        loaded_gcs = load_retraining_config_from_gcs("gs://fedex-mlops-data", "mon789")
    assert loaded_gcs["project_id"] == "fedex-mlops"
    fake_bucket.blob.assert_called_once_with("retraining-configs/monitor-mon789/retraining_config.yml")

    unrec_resp = client.post("/pubsub/push", json=_encode_pubsub({"unrelated": "ping"}))
    assert unrec_resp.status_code == 200
    assert unrec_resp.json()["status"] == "ignored_unrecognized_payload"


def test_mdk_infra_up_populates_model_state_and_docker_terraform_fallback(tmp_path, monkeypatch):
    """mdk infra up must support Docker terraform fallback, build ct-submission-service, and write state/<env>.yml."""
    repo_root = tmp_path
    tf_dir = repo_root / "infra" / "terraform-lite"
    tf_dir.mkdir(parents=True)
    (tf_dir / "main.tf").write_text("# stub tf\n")

    svc_dir = repo_root / "services" / "ct_submission_service"
    svc_dir.mkdir(parents=True)
    (svc_dir / "Dockerfile").write_text("FROM python:3.11-slim\n")

    model_dir = repo_root / "models" / "shipment_delay_demo" / "config"
    model_dir.mkdir(parents=True)
    (model_dir / "pipeline_config.yml").write_text("lite: true\n")

    monkeypatch.chdir(repo_root)

    from mdk.cli.infra import build_terraform_command, infra
    from mdk.config import GCPConfig

    # Verify Docker fallback when local `terraform` is absent
    with patch(
        "mdk.cli.infra.shutil.which",
        side_effect=lambda b, *a, **kw: "/usr/bin/docker" if b == "docker" else None,
    ):
        cmd = build_terraform_command(tf_dir=tf_dir, args=["init"])
    assert cmd[:3] == ["/usr/bin/docker", "run", "--rm"]
    assert "hashicorp/terraform:1.9.8" in cmd
    assert cmd[-1] == "init"

    fake_tf_outputs = {
        "project_id": {"value": "fedex-mlops"},
        "region": {"value": "us-central1"},
        "pipeline_service_account": {"value": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com"},
        "data_bucket": {"value": "fedex-mlops-dev-data"},
        "pipeline_staging_dir": {"value": "gs://fedex-mlops-dev-data/staging"},
        "artifact_registry_repo": {
            "value": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo"
        },
        "kfp_artifact_registry_repo": {
            "value": "https://us-central1-kfp.pkg.dev/fedex-mlops/kfp-pipelines-repo"
        },
        "retrain_notification_channel": {
            "value": "projects/fedex-mlops/notificationChannels/777888"
        },
    }

    executed_cmds: list[list[str]] = []

    def fake_run(cmd_list, **kwargs):
        assert kwargs.get("shell", False) is False
        executed_cmds.append(cmd_list)
        if "output" in cmd_list and "-json" in cmd_list:
            return SimpleNamespace(returncode=0, stdout=json.dumps(fake_tf_outputs), stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with (
        patch("mdk.cli.infra.shutil.which", return_value="/usr/local/bin/terraform"),
        patch("mdk.cli.infra.subprocess.run", side_effect=fake_run),
        patch(
            "mdk.cli.infra.build_and_push_image",
            return_value="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo/ct-submission-service:latest",
        ) as mock_build_ct,
    ):
        state_path = infra(
            action="up",
            model="shipment_delay_demo",
            environment="dev",
            project="fedex-mlops",
            region="us-central1",
            auto_approve=True,
        )

    assert state_path.is_file()
    mock_build_ct.assert_called_once()
    loaded = GCPConfig(**yaml.safe_load(state_path.read_text()))
    assert loaded.project_id == "fedex-mlops"
    assert loaded.data_bucket == "fedex-mlops-dev-data"
    assert (
        loaded.retrain_notification_channel
        == "projects/fedex-mlops/notificationChannels/777888"
    )
    assert any("init" in c for c in executed_cmds)
    assert any("apply" in c for c in executed_cmds)

    with (
        patch("mdk.cli.infra.shutil.which", return_value="/usr/local/bin/terraform"),
        patch("mdk.cli.infra.subprocess.run", side_effect=fake_run),
    ):
        destroy_res = infra(
            action="destroy",
            model="shipment_delay_demo",
            environment="dev",
            project="fedex-mlops",
            region="us-central1",
            auto_approve=True,
        )
    assert destroy_res is None
    assert any("destroy" in c for c in executed_cmds)


def test_terraform_lite_and_ct_hcl_security_and_completeness():
    """Asserts all Terraform Lite + CT HCL files exist, avoid external git modules, and enforce least-privilege IAM."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    tf_dir = repo_root / "infra" / "terraform-lite"

    expected_files = [
        "providers.tf",
        "backend.tf",
        "variables.tf",
        "locals.tf",
        "main.tf",
        "continuous_training.tf",
        "outputs.tf",
        "environments/dev.tfvars.example",
    ]
    for rel in expected_files:
        assert (tf_dir / rel).is_file(), f"Missing Terraform file: {rel}"

    combined_hcl = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(tf_dir.glob("*.tf"))
    )

    # Zero external Git module dependencies for deterministic offline/CI init
    assert "git::https://" not in combined_hcl

    # Required resources & least-privilege security invariants
    assert 'resource "google_artifact_registry_repository"' in combined_hcl
    assert '"KFP"' in combined_hcl
    assert '"DOCKER"' in combined_hcl
    assert 'resource "google_pubsub_topic"' in combined_hcl
    assert 'resource "google_monitoring_notification_channel"' in combined_hcl
    assert 'resource "google_monitoring_alert_policy"' in combined_hcl
    assert 'resource "google_cloud_run_v2_service"' in combined_hcl
    assert 'resource "google_project_iam_member" "ct_push_invoker"' in combined_hcl
    assert "roles/run.invoker" in combined_hcl
    assert "allUsers" not in combined_hcl
    assert "allAuthenticatedUsers" not in combined_hcl

    # All 3 Google-managed service agents must be granted Pub/Sub publisher on mdk-ct-triggers
    assert "gcp-sa-monitoring-notification.iam.gserviceaccount.com" in combined_hcl
    assert "gcp-sa-aiplatform.iam.gserviceaccount.com" in combined_hcl
    assert "gcp-sa-aiplatform-mm.iam.gserviceaccount.com" in combined_hcl
    assert "cloud-resources.yaml" in combined_hcl
