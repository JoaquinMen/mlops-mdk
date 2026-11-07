"""Tests for the one-line central metrics emitter and its two pipeline call sites."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import mdk.util.central_metrics as cm


def _patched_session() -> tuple[MagicMock, object]:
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
    assert body["entries"] == [{"jsonPayload": payload}]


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
