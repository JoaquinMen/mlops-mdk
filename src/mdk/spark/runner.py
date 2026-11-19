# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dataproc Serverless PySpark batch staging, submission, polling, and SIGTERM cancellation."""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import pathlib
import re
import secrets
import signal
from typing import Any, Mapping, Sequence

from google.cloud import dataproc_v1, storage
from google.protobuf import duration_pb2

from mdk.config import GCPConfig
from mdk.spark.models import SparkBatchConfig, SparkBatchResult

logger = logging.getLogger(__name__)

_LABEL_SANITIZE_RE = re.compile(r"[^a-z0-9_-]+")
_BATCH_PREFIX_SANITIZE_RE = re.compile(r"[^a-z0-9-]+")


def build_dataproc_batch_id(prefix: str = "mdk-spark") -> str:
    """Builds a unique Dataproc Serverless `batch_id` (4-63 chars, `[a-z][a-z0-9-]*[a-z0-9]`)."""
    cleaned = _BATCH_PREFIX_SANITIZE_RE.sub("-", str(prefix).lower().replace("_", "-")).strip("-")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"mdk-{cleaned}" if cleaned else "mdk-spark"
    ts_part = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
    rand_part = secrets.token_hex(3)
    suffix = f"-{ts_part}-{rand_part}"
    max_prefix_len = 63 - len(suffix)
    truncated = cleaned[:max_prefix_len].rstrip("-") or "mdk"
    return f"{truncated}{suffix}"


def resolve_subnetwork_uri(
    spark_config: SparkBatchConfig,
    gcp_config: GCPConfig,
) -> str | None:
    """Resolves VPC subnetwork URI with precedence: config.yml -> state/<env>.yml -> None."""
    if spark_config.subnetwork_uri and spark_config.subnetwork_uri.strip():
        return spark_config.subnetwork_uri.strip()
    if gcp_config.spark_subnetwork_uri and gcp_config.spark_subnetwork_uri.strip():
        return gcp_config.spark_subnetwork_uri.strip()
    logger.warning(
        "No spark_subnetwork_uri configured in config.yml or state/<env>.yml; falling back to "
        "Dataproc's regional default subnetwork (Private Google Access MUST be enabled on it)."
    )
    return None


def _sanitize_gcp_labels(labels: Mapping[str, str] | None) -> dict[str, str]:
    sanitized: dict[str, str] = {}
    for raw_k, raw_v in (labels or {}).items():
        k = _LABEL_SANITIZE_RE.sub("-", str(raw_k).lower()).strip("-_")[:63]
        v = _LABEL_SANITIZE_RE.sub("-", str(raw_v).lower()).strip("-_")[:63]
        if k and k[0].isalpha():
            sanitized[k] = v
    return sanitized


def stage_pyspark_script(
    local_script_path: str | pathlib.Path,
    bucket_name: str,
    project_id: str,
    *,
    prefix: str = "spark_jobs",
) -> str:
    """Content-addresses and uploads a local PySpark `.py` script to GCS."""
    raw_path = pathlib.Path(local_script_path)
    if ".." in raw_path.parts:
        raise ValueError(f"Unsafe path traversal in local_script_path: '{local_script_path}'")
    resolved = raw_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"PySpark script not found: '{resolved}'")
    if resolved.suffix != ".py":
        raise ValueError(f"PySpark script must have '.py' suffix; got '{resolved.name}'")

    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()[:12]
    clean_bucket = bucket_name.removeprefix("gs://").strip().rstrip("/").split("/", maxsplit=1)[0]
    clean_prefix = prefix.strip("/")
    blob_name = f"{clean_prefix}/{resolved.stem}-{digest}.py"

    client = storage.Client(project=project_id)
    bucket = client.bucket(clean_bucket)
    blob = bucket.blob(blob_name)
    if not blob.exists():
        blob.upload_from_filename(str(resolved))
        logger.info("Staged PySpark script to gs://%s/%s", clean_bucket, blob_name)
    else:
        logger.info("Reusing content-addressed PySpark script gs://%s/%s", clean_bucket, blob_name)
    return f"gs://{clean_bucket}/{blob_name}"


def run_pyspark_batch(
    *,
    gcp_config: GCPConfig,
    spark_config: SparkBatchConfig,
    local_script_path: str | pathlib.Path,
    script_args: Sequence[str],
    batch_id_prefix: str = "mdk-spark",
    labels: Mapping[str, str] | None = None,
) -> SparkBatchResult:
    """Stages a PySpark script, submits a Dataproc Serverless batch, and waits with SIGTERM safety."""
    clean_bucket = (
        gcp_config.data_bucket.removeprefix("gs://").strip().rstrip("/").split("/", maxsplit=1)[0]
    )
    staged_script_uri = stage_pyspark_script(
        local_script_path=local_script_path,
        bucket_name=clean_bucket,
        project_id=gcp_config.project_id,
    )

    batch_id = build_dataproc_batch_id(batch_id_prefix)
    parent = f"projects/{gcp_config.project_id}/locations/{gcp_config.region}"
    batch_resource_name = f"{parent}/batches/{batch_id}"
    console_url = (
        f"https://console.cloud.google.com/dataproc/batches/"
        f"{gcp_config.region}/{batch_id}/monitoring?project={gcp_config.project_id}"
    )

    subnetwork_uri = resolve_subnetwork_uri(spark_config, gcp_config)
    execution_kwargs: dict[str, Any] = {
        "service_account": gcp_config.pipeline_service_account,
        "staging_bucket": clean_bucket,
        "ttl": duration_pb2.Duration(seconds=spark_config.ttl_seconds),
    }
    if subnetwork_uri:
        execution_kwargs["subnetwork_uri"] = subnetwork_uri

    batch = dataproc_v1.Batch(
        pyspark_batch=dataproc_v1.PySparkBatch(
            main_python_file_uri=staged_script_uri,
            args=list(script_args),
        ),
        runtime_config=dataproc_v1.RuntimeConfig(
            version=spark_config.runtime_version,
            properties=dict(spark_config.properties),
        ),
        environment_config=dataproc_v1.EnvironmentConfig(
            execution_config=dataproc_v1.ExecutionConfig(**execution_kwargs)
        ),
        labels=_sanitize_gcp_labels(labels),
    )

    regional_endpoint = f"{gcp_config.region}-dataproc.googleapis.com:443"
    client = dataproc_v1.BatchControllerClient(
        client_options={"api_endpoint": regional_endpoint}
    )

    logger.info(
        "Submitting Dataproc Serverless batch '%s' (runtime=%s, subnet=%s) | Console: %s",
        batch_id,
        spark_config.runtime_version,
        subnetwork_uri or "default",
        console_url,
    )
    request = dataproc_v1.CreateBatchRequest(
        parent=parent,
        batch=batch,
        batch_id=batch_id,
    )
    operation = client.create_batch(request=request)

    cancelled_by_signal = False
    previous_sigterm: Any = None
    sigterm_installed = False

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal cancelled_by_signal
        cancelled_by_signal = True
        logger.warning(
            "Received signal %d while waiting for Dataproc batch '%s'; cancelling to prevent orphan DCUs.",
            signum,
            batch_id,
        )
        try:
            operation.cancel()
        except Exception as cancel_err:  # noqa: BLE001
            logger.warning("Best-effort operation.cancel() failed: %s", cancel_err)
        try:
            client.delete_batch(name=batch_resource_name)
        except Exception as delete_err:  # noqa: BLE001
            logger.warning("Best-effort delete_batch() failed: %s", delete_err)

    try:
        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        sigterm_installed = True
    except ValueError:
        logger.debug("Running outside main thread; skipping SIGTERM handler registration.")

    try:
        completed_batch = operation.result(timeout=spark_config.ttl_seconds + 120)
    except Exception as exc:
        if cancelled_by_signal:
            raise RuntimeError(
                f"Dataproc Serverless batch '{batch_id}' was cancelled on SIGTERM. Console: {console_url}"
            ) from exc
        raise RuntimeError(
            f"Dataproc Serverless batch '{batch_id}' failed ({exc}). Console: {console_url}"
        ) from exc
    finally:
        if sigterm_installed:
            signal.signal(signal.SIGTERM, previous_sigterm)

    raw_state = getattr(completed_batch, "state", None)
    state_name = (
        str(getattr(raw_state, "name"))
        if raw_state is not None and hasattr(raw_state, "name")
        else str(raw_state)
    )
    if raw_state != dataproc_v1.Batch.State.SUCCEEDED and state_name != "SUCCEEDED":
        state_msg = getattr(completed_batch, "state_message", "")
        raise RuntimeError(
            f"Dataproc Serverless batch '{batch_id}' ended with state={state_name} "
            f"({state_msg}). Console: {console_url}"
        )

    runtime_info = getattr(completed_batch, "runtime_info", None)
    driver_output_uri = getattr(runtime_info, "output_uri", None) if runtime_info else None
    resolved_name = str(getattr(completed_batch, "name", "") or batch_resource_name)

    logger.info(
        "Dataproc Serverless batch '%s' SUCCEEDED | resource=%s | Console: %s",
        batch_id,
        resolved_name,
        console_url,
    )
    return SparkBatchResult(
        batch_id=batch_id,
        batch_resource_name=resolved_name,
        state=state_name,
        staged_script_uri=staged_script_uri,
        console_url=console_url,
        driver_output_uri=driver_output_uri,
    )
