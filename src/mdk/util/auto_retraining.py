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

"""Utilities for registering event-driven Continuous Training configs keyed by ModelMonitor ID."""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional

import yaml

import mdk.pipeline_tools.compile_pipeline
import mdk.util.framework
import mdk.util.storage

logger = logging.getLogger(__name__)

RETRAINING_CONFIG_FILENAME = "retraining_config.yml"


def write_monitor_retraining_config(
    monitor_id: str,
    gcs_bucket_root: str,
    pipeline_root: str,
    pipeline_runner_sa: str,
    training_pipeline_spec_uri: str,
    experiment_name: str,
    project_id: str,
    region: str,
    environment: str,
    model_dir: str,
    pipeline_name: str = "shipment_delay_e2e",
) -> str:
    """Uploads `retraining_config.yml` keyed directly by `monitor-<MONITOR_ID>` on GCS.

    Vertex AI Model Monitoring v2 Pub/Sub notifications carry
    `projects/<NUM>/locations/<REG>/modelMonitors/<MONITOR_ID>/modelMonitoringJobs/<JOB_ID>`.
    Keying by `monitor-<MONITOR_ID>` lets the Cloud Run CT Submission Service resolve
    the exact immutable pipeline spec URI without fragile job/schedule subfolder guesses.
    """
    bucket_uri = gcs_bucket_root
    if not bucket_uri.startswith("gs://"):
        bucket_uri = f"gs://{bucket_uri}"
    bucket_uri = bucket_uri.rstrip("/")

    staging_root = pipeline_root
    if not staging_root.startswith("gs://"):
        staging_root = f"gs://{staging_root}"

    gcs_retraining_config_uri = (
        f"{bucket_uri}/retraining-configs/monitor-{monitor_id}/{RETRAINING_CONFIG_FILENAME}"
    )

    retraining_config = {
        "project_id": project_id,
        "region": region,
        "gcs_bucket_root": bucket_uri,
        "pipeline_root": staging_root,
        "pipeline_runner_sa": pipeline_runner_sa,
        "experiment_name": experiment_name,
        "pipeline_name": pipeline_name,
        "training_pipeline_spec_uri": training_pipeline_spec_uri,
        "model_dir": model_dir,
        "parameters": {
            "environment": environment,
        },
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_retraining_config.yml", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.safe_dump(retraining_config, tmp, sort_keys=False)
        tmp_path = tmp.name

    try:
        mdk.util.storage.upload(tmp_path, gcs_retraining_config_uri)
        logger.info("Uploaded retraining trigger config to %s", gcs_retraining_config_uri)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return gcs_retraining_config_uri


def set_up_retraining_via_model_monitoring(
    monitor_id: str,
    gcs_bucket_root: str,
    pipeline_root: str,
    pipeline_runner_sa: str,
    training_pipeline_name: str,
    inference_pipeline_name: Optional[str],
    experiment_name: str,
    region: str,
    ar_repo: str,
    environment: str,
    app_root: str = "/app",
    job_id: Optional[str] = None,
    schedule_id: Optional[str] = None,
    project_id: Optional[str] = None,
) -> str:
    """Backward-compatible helper invoked by `VertexAIMonitoringProvider`."""
    model_dir, resolved_pipeline = mdk.util.framework.resolve_model_and_pipeline(
        training_pipeline_name
    )
    bucket_clean = gcs_bucket_root.removeprefix("gs://").rstrip("/")
    spec_uri = f"gs://{bucket_clean}/pipelines/{model_dir.name}/{resolved_pipeline}.yml"

    resolved_project = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    if not resolved_project and "/" in ar_repo:
        parts = ar_repo.split("/")
        if len(parts) >= 2:
            resolved_project = parts[1]

    return write_monitor_retraining_config(
        monitor_id=monitor_id,
        gcs_bucket_root=gcs_bucket_root,
        pipeline_root=pipeline_root,
        pipeline_runner_sa=pipeline_runner_sa,
        training_pipeline_spec_uri=spec_uri,
        experiment_name=experiment_name,
        project_id=resolved_project,
        region=region,
        environment=environment,
        model_dir=model_dir.as_posix(),
        pipeline_name=resolved_pipeline,
    )
