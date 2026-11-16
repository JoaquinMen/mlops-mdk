"""One structured log entry per model event, for the central observability hub.

Every call writes a single entry to ``projects/<project>/logs/aif.mlops.metrics``.
A folder-level log sink in the hub project routes these entries into BigQuery, so a
spoke project needs no agent, no call to a central service, and no IAM on the hub.

The payload holds aggregates only (metric values, model and endpoint IDs). Never pass
row-level data such as shipment IDs or feature values.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Any

import google.auth
import google.auth.transport.requests

logger = logging.getLogger(__name__)

LOG_ID = "aif.mlops.metrics"
_WRITE_URL = "https://logging.googleapis.com/v2/entries:write"


def emit_central_metric(
    project_id: str,
    environment: str,
    model_name: str,
    event: str,
    **fields: Any,
) -> dict[str, Any]:
    """Writes one ``aif.mlops.metrics`` entry. Never raises: a logging problem must not fail a pipeline step.

    Args:
        project_id: Spoke project that owns the model (becomes ``aif.source_project_id``).
        environment: Deployment environment, for example ``dev``, ``eval`` or ``live``.
        model_name: Stable model name shared across environments and projects.
        event: ``evaluation``, ``deployment`` or ``kpi``.
        **fields: Flat metric values and IDs (``roc_auc=0.87``, ``endpoint_id="123"``).

    Returns:
        The payload that was written (or printed when the Logging API was unreachable).
    """
    payload: dict[str, Any] = {
        "aif.source_project_id": project_id,
        "environment": environment,
        "model_name": model_name,
        "event": event,
        "event_ts": dt.datetime.now(dt.timezone.utc).isoformat(),
        **fields,
    }
    body = {
        "logName": f"projects/{project_id}/logs/{LOG_ID}",
        "resource": {"type": "global", "labels": {"project_id": project_id}},
        "labels": {"model_name": model_name, "environment": environment, "event": event},
        "entries": [{"jsonPayload": payload}],
    }
    try:
        credentials, _ = google.auth.default()
        session = google.auth.transport.requests.AuthorizedSession(credentials)
        response = session.post(_WRITE_URL, json=body, timeout=10)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - best effort by design
        logger.warning(
            "Central metric not written to Cloud Logging (%s). Payload: %s",
            exc,
            json.dumps(payload),
        )
    return payload
