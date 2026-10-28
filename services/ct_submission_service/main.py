"""Authenticated Cloud Run webhook translating Model Monitoring v2 drift alerts into Vertex AI PipelineJobs."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from google.cloud import aiplatform, storage
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

_MONITOR_ID_PATTERN = re.compile(r"modelMonitors/([A-Za-z0-9._-]{1,128})")
_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_LABEL_SANITIZE_PATTERN = re.compile(r"[^a-z0-9_-]")
_ACTIVE_PIPELINE_STATES = frozenset(
    {
        "PIPELINE_STATE_PENDING",
        "PIPELINE_STATE_QUEUED",
        "PIPELINE_STATE_RUNNING",
        "PIPELINE_STATE_CANCELLING",
    }
)


class PubSubMessage(BaseModel):
    """Strict schema for Google Cloud Pub/Sub push message wrapper."""

    model_config = ConfigDict(extra="forbid")

    data: str = Field(..., min_length=1, max_length=1_048_576)
    messageId: str | None = None
    message_id: str | None = None
    publishTime: str | None = None
    publish_time: str | None = None
    attributes: dict[str, str] | None = None
    orderingKey: str | None = None
    ordering_key: str | None = None


class PubSubEnvelope(BaseModel):
    """Strict outer envelope posted by authenticated Cloud Pub/Sub push subscriptions."""

    model_config = ConfigDict(extra="forbid")

    message: PubSubMessage
    subscription: str | None = Field(default=None, max_length=512)
    deliveryAttempt: int | None = Field(default=None, ge=1, le=1000)
    delivery_attempt: int | None = Field(default=None, ge=1, le=1000)


def _sanitize_label(raw: str) -> str:
    cleaned = _LABEL_SANITIZE_PATTERN.sub("-", raw.lower()).strip("-")
    return (cleaned or "unknown")[:63]


def _find_monitor_id_in_obj(obj: Any, depth: int = 0) -> str | None:
    if depth > 5:
        return None
    if isinstance(obj, str):
        match = _MONITOR_ID_PATTERN.search(obj)
        if match:
            return match.group(1)
    elif isinstance(obj, dict):
        for v in obj.values():
            found = _find_monitor_id_in_obj(v, depth + 1)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj[:20]:
            found = _find_monitor_id_in_obj(item, depth + 1)
            if found:
                return found
    return None


def extract_monitor_id(payload: dict[str, Any]) -> str:
    """Extracts and validates `<MONITOR_ID>` from Vertex AI Model Monitoring v2, Cloud Logging, or Cloud Monitoring JSON."""
    for field_name in (
        "model_monitoring_job_name",
        "modelMonitoringJobName",
        "modelMonitoringJob",
        "model_monitor_name",
        "modelMonitorName",
        "name",
    ):
        raw_val = payload.get(field_name)
        if isinstance(raw_val, str):
            match = _MONITOR_ID_PATTERN.search(raw_val)
            if match:
                return match.group(1)

    json_payload = payload.get("jsonPayload")
    if isinstance(json_payload, dict):
        for jp_field in ("modelMonitoringJob", "model_monitoring_job_name", "modelMonitorName"):
            jp_val = json_payload.get(jp_field)
            if isinstance(jp_val, str):
                match = _MONITOR_ID_PATTERN.search(jp_val)
                if match:
                    return match.group(1)

    resource_labels = payload.get("resource", {}).get("labels", {})
    if isinstance(resource_labels, dict):
        for lbl_key in ("model_monitor_id", "monitor_id"):
            candidate = resource_labels.get(lbl_key)
            if isinstance(candidate, str) and _SAFE_ID_PATTERN.fullmatch(candidate):
                return candidate

    incident = payload.get("incident")
    if isinstance(incident, dict):
        labels = incident.get("resource", {}).get("labels", {})
        if isinstance(labels, dict):
            for lbl_key in ("model_monitor_id", "monitor_id"):
                candidate = labels.get(lbl_key)
                if isinstance(candidate, str) and _SAFE_ID_PATTERN.fullmatch(candidate):
                    return candidate

    nested_match = _find_monitor_id_in_obj(payload)
    if nested_match:
        return nested_match

    raise ValueError("Unable to extract a valid Vertex AI ModelMonitor ID from notification payload.")


def load_retraining_config_from_gcs(bucket_name: str, monitor_id: str) -> dict[str, Any]:
    """Loads `gs://<bucket>/retraining-configs/monitor-<MONITOR_ID>/retraining_config.yml`."""
    if not _SAFE_ID_PATTERN.fullmatch(monitor_id):
        raise ValueError(f"Invalid monitor_id format: {monitor_id!r}")

    clean_bucket = bucket_name.removeprefix("gs://").strip("/")
    blob_path = f"retraining-configs/monitor-{monitor_id}/retraining_config.yml"
    client = storage.Client()
    bucket = client.bucket(clean_bucket)
    blob = bucket.blob(blob_path)
    if not blob.exists():
        raise FileNotFoundError(f"Retraining config not found at gs://{clean_bucket}/{blob_path}")

    parsed = yaml.safe_load(blob.download_as_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Malformed retraining_config.yml payload.")
    return parsed


def _has_active_or_recent_retraining_job(
    monitor_label: str,
    cooldown_minutes: int,
) -> bool:
    """Checks Vertex AI Pipelines for active or recently completed drift-triggered jobs."""
    filter_expr = (
        f'labels.pipeline_trigger_source="drift_alert" AND labels.monitor_id="{monitor_label}"'
    )
    existing_jobs = aiplatform.PipelineJob.list(filter=filter_expr)
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=cooldown_minutes)

    for job in existing_jobs:
        state_obj = getattr(job, "state", None)
        state_name = getattr(state_obj, "name", str(state_obj or ""))
        if state_name in _ACTIVE_PIPELINE_STATES:
            return True
        update_time = getattr(job, "update_time", None)
        if isinstance(update_time, datetime):
            normalized = (
                update_time
                if update_time.tzinfo is not None
                else update_time.replace(tzinfo=timezone.utc)
            )
            if normalized >= cutoff:
                return True
    return False


def create_app() -> FastAPI:
    """Creates the hardened FastAPI application for Cloud Run Continuous Training submission."""
    app = FastAPI(
        title="MDK Continuous Training Submission Service",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def attach_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "healthy"}

    @app.post("/pubsub/push")
    def handle_pubsub_push(envelope: PubSubEnvelope) -> dict[str, Any]:
        try:
            decoded_bytes = base64.b64decode(envelope.message.data, validate=True)
            payload = json.loads(decoded_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail="Invalid base64/JSON Pub/Sub message data."
            ) from exc

        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Decoded Pub/Sub payload must be a JSON object.")

        try:
            monitor_id = extract_monitor_id(payload)
        except ValueError as exc:
            logger.warning("Ignoring unparseable monitoring notification: %s", exc)
            return {"status": "ignored_unrecognized_payload"}

        # Ignore monitoring infrastructure errors so Pub/Sub ACKs without triggering spurious retraining
        job_error = payload.get("job_error") or payload.get("jobError")
        if job_error:
            logger.warning("Ignoring Model Monitoring job_error for monitor %s: %s", monitor_id, job_error)
            print(f"[ct-submission] Ignored job_error for monitor={monitor_id}: {job_error}", flush=True)
            return {"status": "ignored_job_error", "monitor_id": monitor_id}

        bucket_name = os.environ.get("DATA_BUCKET", "").strip()
        if not bucket_name:
            raise HTTPException(status_code=500, detail="DATA_BUCKET environment variable is not configured.")

        cooldown_minutes = max(0, int(os.environ.get("COOLDOWN_MINUTES", "30")))

        try:
            retrain_cfg = load_retraining_config_from_gcs(
                bucket_name=bucket_name, monitor_id=monitor_id
            )
        except FileNotFoundError as exc:
            logger.warning("No retraining config registered for monitor %s: %s", monitor_id, exc)
            return {"status": "ignored_missing_config", "monitor_id": monitor_id}

        project_id = str(retrain_cfg["project_id"])
        region = str(retrain_cfg["region"])
        monitor_label = _sanitize_label(monitor_id)

        aiplatform.init(project=project_id, location=region)

        if _has_active_or_recent_retraining_job(
            monitor_label=monitor_label, cooldown_minutes=cooldown_minutes
        ):
            logger.info(
                "Skipping retraining for monitor %s due to active/recent job within %d min cooldown.",
                monitor_id,
                cooldown_minutes,
            )
            return {"status": "skipped_cooldown", "monitor_id": monitor_id}

        pipeline_name = str(retrain_cfg.get("pipeline_name", "e2e-ct-retrain")).replace("_", "-")
        ts_suffix = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        job_display_name = f"{pipeline_name}-drift-{ts_suffix}"

        job = aiplatform.PipelineJob(
            display_name=job_display_name,
            template_path=str(retrain_cfg["training_pipeline_spec_uri"]),
            pipeline_root=str(retrain_cfg["pipeline_root"]),
            parameter_values=dict(retrain_cfg.get("parameters", {"environment": "dev"})),
            enable_caching=False,
            labels={
                "pipeline_trigger_source": "drift_alert",
                "monitor_id": monitor_label,
            },
        )
        job.submit(
            service_account=str(retrain_cfg["pipeline_runner_sa"]),
            experiment=retrain_cfg.get("experiment_name"),
        )
        resource_name = str(getattr(job, "resource_name", job_display_name))
        logger.info("Submitted drift retraining PipelineJob: %s", resource_name)
        print(
            f"[ct-submission] Submitted drift retraining PipelineJob={resource_name} for monitor={monitor_id}",
            flush=True,
        )
        return {
            "status": "submitted",
            "monitor_id": monitor_id,
            "pipeline_job": resource_name,
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    bind_host = os.environ.get("BIND_HOST", "127.0.0.1")
    bind_port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host=bind_host, port=bind_port)
