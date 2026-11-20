"""One structured log entry per model event, for the central observability hub.

Every call writes a single entry to ``projects/<project>/logs/aif.mlops.metrics`` in the
spoke project. A folder-level log sink above the spoke projects routes those entries into
the central log bucket, which is queried through its linked BigQuery dataset and an
authorized view. Nothing is written to, and no sink is created in, the central project, so
a spoke needs no agent, no call to a central service, and no IAM on the hub.

When the write fails (for example HTTP 403 because the pipeline service account lacks
``roles/logging.logWriter``), the same payload is printed once to stdout as a single JSON
line tagged ``aif_metric_log_id``. The Vertex AI custom job (``workerpool0-0``) and Cloud
Run log collectors ingest that line as ``jsonPayload`` in the spoke project without
``logWriter``, and the same folder sink routes it. Stdout stays silent when the write
succeeds, so an event is never recorded twice.

The payload holds aggregates only (metric values, model and endpoint IDs). Never pass
row-level data such as shipment IDs or feature values, and never pass prompts, responses,
or nested structures: those fields are dropped. Non-finite floats become JSON ``null``
and NumPy scalars are unboxed to standard Python scalars.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import math
from typing import Any

import google.auth
import google.auth.transport.requests

logger = logging.getLogger(__name__)

LOG_ID = "aif.mlops.metrics"
CENTRAL_METRIC_EVENTS = frozenset(
    {"evaluation", "deployment", "kpi", "batch_prediction", "model_registration"}
)
_SCHEMA_VERSION = 1
_WRITE_URL = "https://logging.googleapis.com/v2/entries:write"
_BLOCKED_FIELD_KEYS = frozenset(
    {
        "prompt",
        "prompts",
        "response",
        "responses",
        "completion",
        "completions",
        "messages",
        "contents",
        "raw_payload",
        "input_text",
        "output_text",
    }
)
_NON_SCALAR_TYPES = (dict, list, tuple, set, frozenset)


def _scalar_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Drops prompt/non-scalar keys and normalizes NumPy and non-finite scalars."""
    kept: dict[str, Any] = {}
    for key, value in fields.items():
        if key.lower() in _BLOCKED_FIELD_KEYS:
            logger.warning("Central metric field '%s' dropped: raw prompt/response content.", key)
            continue
        if type(value).__module__.split(".")[0] == "numpy":
            try:
                value = value.item()
            except Exception:  # noqa: BLE001 - multi-element ndarray fails .item()
                logger.warning(
                    "Central metric field '%s' dropped: %s is not a scalar value.",
                    key,
                    type(value).__name__,
                )
                continue
        if isinstance(value, _NON_SCALAR_TYPES) or (
            value is not None and not isinstance(value, (bool, int, float, str))
        ):
            logger.warning(
                "Central metric field '%s' dropped: %s is not a scalar value.",
                key,
                type(value).__name__,
            )
        elif isinstance(value, float) and not math.isfinite(value):
            kept[key] = None
        else:
            kept[key] = value
    return kept


def _insert_id(payload: dict[str, Any]) -> str:
    """Hashes the payload without ``event_ts``, so the same event always gets the same ID."""
    stable = {key: value for key, value in payload.items() if key != "event_ts"}
    canonical = json.dumps(stable, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def emit_central_metric(
    project_id: str,
    environment: str,
    model_name: str,
    event: str,
    **fields: Any,
) -> dict[str, Any]:
    """Writes one ``aif.mlops.metrics`` entry. Never raises on logging failures.

    The entry carries a deterministic ``insertId`` and ``timestamp``. Logs Explorer
    deduplicates retries sharing ``(logName, timestamp, insertId)``, while Log Analytics
    keeps raw rows with ``insert_id`` for SQL deduplication. On write failure, a warning
    and one strict JSON line (carrying ``logging.googleapis.com/insertId``) go to stdout.
    """
    payload: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "aif.source_project_id": project_id,
        "environment": environment,
        "model_name": model_name,
        "event": event,
        "event_ts": dt.datetime.now(dt.timezone.utc).isoformat(),
        **_scalar_fields(fields),
    }
    insert_id = _insert_id(payload)
    body = {
        "logName": f"projects/{project_id}/logs/{LOG_ID}",
        "resource": {"type": "global", "labels": {"project_id": project_id}},
        "labels": {"model_name": model_name, "environment": environment, "event": event},
        "entries": [
            {
                "insertId": insert_id,
                "timestamp": payload["event_ts"],
                "jsonPayload": payload,
            }
        ],
    }
    try:
        credentials, _ = google.auth.default()
        session = google.auth.transport.requests.AuthorizedSession(credentials)
        response = session.post(_WRITE_URL, json=body, timeout=10)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - best effort by design
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning(
            "Central metric not written to Cloud Logging (HTTP status: %s; %s). "
            "Falling back to one JSON line on stdout.",
            "n/a" if status is None else status,
            exc,
        )
        print(
            json.dumps(
                {
                    "severity": "INFO",
                    "aif_metric_log_id": LOG_ID,
                    "logging.googleapis.com/insertId": insert_id,
                    **payload,
                },
                default=str,
                allow_nan=False,
            ),
            flush=True,
        )
    return payload
