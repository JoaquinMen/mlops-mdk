"""Tests for the one-line central metrics emitter and its pipeline call sites."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import requests
import yaml

import mdk.util.central_metrics as cm


def _patched_session() -> tuple[MagicMock, tuple[object, object]]:
    session = MagicMock()
    session.post.return_value.raise_for_status.return_value = None
    creds_patch = patch(
        "mdk.util.central_metrics.google.auth.default", return_value=(object(), "p")
    )
    session_patch = patch(
        "mdk.util.central_metrics.google.auth.transport.requests.AuthorizedSession",
        return_value=session,
    )
    return session, (creds_patch, session_patch)


def test_emit_central_metric_writes_one_entry_with_stable_keys():
    session, (creds_patch, session_patch) = _patched_session()
    with creds_patch, session_patch:
        payload = cm.emit_central_metric(
            project_id="spoke-proj",
            environment="live",
            model_name="shipment-delay-knn-predictor",
            event="evaluation",
            is_blessed=True,
            roc_auc=0.873,
        )

    assert payload["schema_version"] == 1
    assert payload["aif.source_project_id"] == "spoke-proj"
    assert payload["event"] == "evaluation"
    assert payload["roc_auc"] == 0.873
    assert "event_ts" in payload

    body = session.post.call_args.kwargs["json"]
    assert session.post.call_args.args[0] == cm._WRITE_URL
    assert body["logName"] == "projects/spoke-proj/logs/aif.mlops.metrics"
    assert body["labels"] == {
        "model_name": "shipment-delay-knn-predictor",
        "environment": "live",
        "event": "evaluation",
    }
    assert body["entries"] == [
        {
            "insertId": cm._insert_id(payload),
            "timestamp": payload["event_ts"],
            "jsonPayload": payload,
        }
    ]


def test_emit_central_metric_never_raises(caplog):
    with patch(
        "mdk.util.central_metrics.google.auth.default", side_effect=RuntimeError("no credentials")
    ):
        payload = cm.emit_central_metric(
            project_id="p", environment="dev", model_name="m", event="deployment", endpoint_id="1"
        )
    assert payload["endpoint_id"] == "1"
    assert "Central metric not written" in caplog.text


def test_deployment_provider_emits_one_entry_per_deployed_model():
    from mdk.model.deployment.providers.vertex import VertexAIDeploymentProvider

    provider = VertexAIDeploymentProvider.__new__(VertexAIDeploymentProvider)
    provider.config = MagicMock()
    provider.config.gcp.project_id = "spoke-proj"
    provider.config.gcp.deployment_environment = "dev"
    provider.config.deployment.model_reference_config.model_name = "shipment-delay-knn-predictor"

    endpoint = MagicMock()
    endpoint.resource_name = "projects/p/locations/us-central1/endpoints/987"
    endpoint.name = "987"
    model = MagicMock()
    model.resource_name = "projects/p/locations/us-central1/models/5"
    model.version_id = "3"
    refreshed = MagicMock()
    refreshed.traffic_split = {"111": 80, "222": 20}

    with (
        patch("mdk.model.deployment.providers.vertex.aiplatform.Endpoint", return_value=refreshed),
        patch(
            "mdk.model.deployment.providers.vertex.mdk.util.central_metrics.emit_central_metric"
        ) as emit,
    ):
        provider._emit_deployment_metrics(endpoint, model)

    assert emit.call_count == 2
    first = emit.call_args_list[0].kwargs
    assert first["event"] == "deployment"
    assert first["project_id"] == "spoke-proj"
    assert first["model_name"] == "shipment-delay-knn-predictor"
    assert first["endpoint_id"] == "987"
    assert first["model_resource_name"] == "projects/p/locations/us-central1/models/5"
    assert first["model_version_id"] == "3"
    assert {
        (c.kwargs["deployed_model_id"], c.kwargs["traffic_pct"]) for c in emit.call_args_list
    } == {
        ("111", 80),
        ("222", 20),
    }


def test_deployment_metrics_are_skipped_when_traffic_split_cannot_be_read(caplog):
    from mdk.model.deployment.providers.vertex import VertexAIDeploymentProvider

    provider = VertexAIDeploymentProvider.__new__(VertexAIDeploymentProvider)
    provider.config = MagicMock()
    with (
        patch(
            "mdk.model.deployment.providers.vertex.aiplatform.Endpoint",
            side_effect=RuntimeError("no creds"),
        ),
        patch(
            "mdk.model.deployment.providers.vertex.mdk.util.central_metrics.emit_central_metric"
        ) as emit,
    ):
        provider._emit_deployment_metrics(
            MagicMock(resource_name="projects/p/locations/r/endpoints/1"), MagicMock()
        )
    assert emit.call_count == 0
    assert "Could not read the endpoint traffic split" in caplog.text


def test_emit_central_metric_insert_id_is_deterministic():
    session, (creds_patch, session_patch) = _patched_session()

    def emit(**fields):
        cm.emit_central_metric(
            project_id="p", environment="dev", model_name="m", event="evaluation", **fields
        )
        return session.post.call_args.kwargs["json"]["entries"][0]

    with creds_patch, session_patch:
        first = emit(roc_auc=0.873, is_blessed=True)
        retry = emit(is_blessed=True, roc_auc=0.873)
        other = emit(roc_auc=0.5, is_blessed=True)

    assert len(first["insertId"]) == 32
    assert int(first["insertId"], 16) >= 0
    assert first["insertId"] == retry["insertId"]
    assert first["insertId"] != other["insertId"]
    assert first["timestamp"] == first["jsonPayload"]["event_ts"]


def test_emit_central_metric_drops_raw_prompt_and_nested_fields(caplog):
    session, (creds_patch, session_patch) = _patched_session()
    with creds_patch, session_patch:
        payload = cm.emit_central_metric(
            project_id="p",
            environment="dev",
            model_name="m",
            event="kpi",
            prompt="secret question",
            Response="secret answer",
            messages="[]",
            raw_payload="{}",
            nested={"a": 1},
            items=[1, 2],
            pair=(1, 2),
            unique={1},
            latency_ms=12.5,
            endpoint_id="987",
            champion_score=None,
        )

    dropped = {"prompt", "Response", "messages", "raw_payload", "nested", "items", "pair", "unique"}
    assert dropped.isdisjoint(payload)
    assert payload["latency_ms"] == 12.5
    assert payload["endpoint_id"] == "987"
    assert payload["champion_score"] is None
    assert session.post.call_args.kwargs["json"]["entries"][0]["jsonPayload"] == payload
    for key in dropped:
        assert f"'{key}' dropped" in caplog.text
    assert "secret" not in caplog.text


def test_emit_central_metric_warns_with_http_status_and_falls_back_to_stdout(caplog, capsys):
    session, (creds_patch, session_patch) = _patched_session()
    session.post.return_value.raise_for_status.side_effect = requests.HTTPError(
        "403 Client Error: Forbidden", response=MagicMock(status_code=403)
    )
    with creds_patch, session_patch:
        payload = cm.emit_central_metric(
            project_id="spoke-proj",
            environment="dev",
            model_name="m",
            event="evaluation",
            roc_auc=0.873,
        )

    assert "Central metric not written" in caplog.text
    assert "HTTP status: 403" in caplog.text

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "severity": "INFO",
        "aif_metric_log_id": cm.LOG_ID,
        "logging.googleapis.com/insertId": cm._insert_id(payload),
        **payload,
    }


def test_emit_central_metric_falls_back_to_stdout_when_write_raises(capsys):
    with patch(
        "mdk.util.central_metrics.google.auth.default", side_effect=RuntimeError("no credentials")
    ):
        payload = cm.emit_central_metric(
            project_id="p", environment="dev", model_name="m", event="deployment", endpoint_id="1"
        )

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["aif_metric_log_id"] == cm.LOG_ID
    assert parsed["logging.googleapis.com/insertId"] == cm._insert_id(payload)
    assert parsed["endpoint_id"] == payload["endpoint_id"] == "1"


def test_emit_central_metric_keeps_stdout_silent_when_write_succeeds(capsys):
    _session, (creds_patch, session_patch) = _patched_session()
    with creds_patch, session_patch:
        cm.emit_central_metric(project_id="p", environment="dev", model_name="m", event="kpi")

    assert capsys.readouterr().out == ""


class _FakeNpScalar:
    __module__ = "numpy"

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _FakeNpArray:
    __module__ = "numpy"

    def item(self):
        raise ValueError("can only convert an array of size 1 to a Python scalar")


def test_emit_central_metric_sanitizes_non_finite_and_numpy_scalars(capsys, caplog):
    session, (creds_patch, session_patch) = _patched_session()
    session.post.side_effect = RuntimeError("403 forbidden")
    with creds_patch, session_patch:
        payload = cm.emit_central_metric(
            project_id="p",
            environment="eval",
            model_name="m",
            event="evaluation",
            roc_auc=float("nan"),
            loss=float("inf"),
            np_int=_FakeNpScalar(42),
            np_nan=_FakeNpScalar(float("nan")),
            np_bool=_FakeNpScalar(True),
            np_arr=_FakeNpArray(),
            ignored_mock=MagicMock(),
        )

    assert payload["roc_auc"] is None
    assert payload["loss"] is None
    assert isinstance(payload["np_int"], int) and not isinstance(payload["np_int"], bool)
    assert payload["np_int"] == 42
    assert payload["np_nan"] is None
    assert isinstance(payload["np_bool"], bool) and payload["np_bool"] is True
    assert "np_arr" not in payload
    assert "ignored_mock" not in payload
    assert "'np_arr' dropped" in caplog.text
    raw_line = capsys.readouterr().out.strip()

    def _reject(c):
        raise ValueError(c)

    line = json.loads(raw_line, parse_constant=_reject)
    json.dumps(line, allow_nan=False)
    assert line["logging.googleapis.com/insertId"] == cm._insert_id(payload)
    assert line["roc_auc"] is None


def test_vertex_model_registry_emits_central_metric(tmp_path):
    from templates.registration.vertex_model_registry.component import register
    from tests.unit.test_templates_and_serving import _make_fake_kfp_artifact, _write_demo_configs

    gcp_cfg, pipe_cfg, gen_cfg = _write_demo_configs(tmp_path)
    cfg_data = yaml.safe_load((tmp_path / "config.yml").read_text(encoding="utf-8"))
    cfg_data["model_registry"] = {
        "serving_container_image_uri": "tabular-serving:latest",
        "serving_container_ports": [8080],
        "model_version_aliases": ["champion", "stable"],
    }
    (tmp_path / "config.yml").write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    trained_art = _make_fake_kfp_artifact(tmp_path / "trained_model")
    metrics_art = _make_fake_kfp_artifact(tmp_path / "scalar_metrics.json")
    metrics_art.metadata["roc_auc"] = 0.89
    reg_art = _make_fake_kfp_artifact(tmp_path / "registered_model")

    with (
        patch(
            "templates.registration.vertex_model_registry.component.mdk.model.registry.upload_model",
            return_value="projects/111/locations/us-central1/models/777@4",
        ),
        patch(
            "templates.registration.vertex_model_registry.component.mdk.model.registry.import_model_evaluation_to_vertex",
            return_value="projects/111/locations/us-central1/models/777@4/evaluations/e1",
        ),
        patch(
            "templates.registration.vertex_model_registry.component.mdk.model.registry.upload_model_card",
            return_value="gs://demo-proj/cards/777",
        ),
        patch(
            "templates.registration.vertex_model_registry.component.mdk.util.central_metrics.emit_central_metric"
        ) as emit,
    ):
        register.python_func(
            gcp_config_filename=gcp_cfg,
            pipeline_config_filename=pipe_cfg,
            general_config_filename=gen_cfg,
            pipeline_job_name="projects/111/locations/us-central1/pipelineJobs/pj-1",
            trained_model=trained_art,
            scalar_metrics=metrics_art,
            registered_model=reg_art,
        )

    assert emit.call_count == 1
    kwargs = emit.call_args.kwargs
    assert kwargs["project_id"] == "fedex-mlops"
    assert kwargs["environment"] == "dev"
    assert kwargs["model_name"] == "shipment-delay-predictor"
    assert kwargs["event"] == "model_registration"
    assert kwargs["model_resource_name"] == "projects/111/locations/us-central1/models/777@4"
    assert kwargs["model_version_id"] == "4"
    assert kwargs["aliases"] == "champion,stable"
    assert cm._scalar_fields({"aliases": kwargs["aliases"]}) == {"aliases": "champion,stable"}
    assert kwargs["serving_mode"] == "batch"
    assert kwargs["is_blessed"] is True
    assert kwargs["event"] in cm.CENTRAL_METRIC_EVENTS


def test_vertex_batch_prediction_emits_central_metric(tmp_path):
    from mdk.model.batch.models import BatchPredictionResult
    from templates.serving.vertex_batch_prediction.component import batch_predict
    from tests.unit.test_templates_and_serving import _make_fake_kfp_artifact, _write_demo_configs

    gcp_cfg, pipe_cfg, gen_cfg = _write_demo_configs(tmp_path)
    cfg_data = yaml.safe_load((tmp_path / "config.yml").read_text(encoding="utf-8"))
    cfg_data["batch_prediction"] = {
        "input_uri": "bq://{project_id}.{bq_dataset_id}.unlabeled",
        "output_uri": "bq://{project_id}.{bq_dataset_id}.predictions",
    }
    (tmp_path / "config.yml").write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    batch_job_art = _make_fake_kfp_artifact(tmp_path / "batch_job.json")
    serving_art = _make_fake_kfp_artifact(tmp_path / "serving_target.json")
    run_mon_file = tmp_path / "run_monitoring.txt"
    fake_res = BatchPredictionResult(
        batch_job_resource_name="projects/111/locations/us-central1/batchPredictionJobs/bp-9",
        model_resource_name="projects/111/locations/us-central1/models/777@4",
        model_version_id="4",
        canonical_output_uri="bq://demo-proj.ml_dataset.predictions",
        batch_window_id="win-20261118T120000Z",
        window_date="2026-11-18",
        rows_written=6000,
        error_rate=0.0,
    )

    with (
        patch(
            "templates.serving.vertex_batch_prediction.component.mdk.model.batch.run_batch_prediction_and_consolidate",
            return_value=fake_res,
        ),
        patch(
            "templates.serving.vertex_batch_prediction.component.mdk.util.central_metrics.emit_central_metric"
        ) as emit,
    ):
        batch_predict.python_func(
            gcp_config_filename=gcp_cfg,
            pipeline_config_filename=pipe_cfg,
            general_config_filename=gen_cfg,
            pipeline_job_name="projects/111/locations/us-central1/pipelineJobs/pj-2",
            batch_job_artifact=batch_job_art,
            serving_target=serving_art,
            run_monitoring=str(run_mon_file),
        )

    assert emit.call_count == 1
    kwargs = emit.call_args.kwargs
    assert kwargs["project_id"] == "fedex-mlops"
    assert kwargs["environment"] == "dev"
    assert kwargs["model_name"] == "shipment-delay-predictor"
    assert kwargs["event"] == "batch_prediction"
    assert kwargs["batch_job_resource_name"] == fake_res.batch_job_resource_name
    assert kwargs["model_resource_name"] == fake_res.model_resource_name
    assert kwargs["model_version_id"] == "4"
    assert kwargs["batch_window_id"] == "win-20261118T120000Z"
    assert kwargs["window_date"] == "2026-11-18"
    assert kwargs["rows_written"] == 6000
    assert kwargs["error_rate"] == 0.0
    assert kwargs["output_uri"] == "bq://demo-proj.ml_dataset.predictions"
    assert kwargs["inference_type"] == "batch"
    assert kwargs["event"] in cm.CENTRAL_METRIC_EVENTS
