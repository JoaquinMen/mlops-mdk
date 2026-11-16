#!/usr/bin/env python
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

"""Upload compiled KFP v2 pipeline spec, sync Cron schedule, and submit Vertex AI PipelineJob."""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import shutil
import sys

import google.api_core.exceptions
import google.cloud.aiplatform
import kfp
import kfp.local
from docker.types import Mount
from kfp.registry import RegistryClient

import mdk.config
import mdk.util.framework
import mdk.util.storage

logger = logging.getLogger(__name__)


def execute_model_pipeline(
    model_dir: pathlib.Path,
    pipeline_name: str,
    environment: str,
    is_local: bool = False,
    is_lite: bool = True,
    wait: bool = False,
) -> str:
    """Executes a compiled model pipeline locally or submits it to Vertex AI Pipelines."""
    paths = mdk.util.framework.ModelPaths(model_dir=model_dir)
    compiled_spec = paths.get_compiled_pipeline_path(pipeline_name)
    if not compiled_spec.is_file():
        raise FileNotFoundError(
            f"Compiled pipeline spec not found at '{compiled_spec}'. Run compilation first."
        )

    if is_local:
        runPipelineLocally(compiled_spec, environment, model_dir.as_posix(), is_lite)
        return "local-run"

    display_name = f"{pipeline_name.replace('_', '-')}-{os.urandom(3).hex()}"
    labels = _get_labels(paths, pipeline_name, environment)
    return submit_model_pipeline(
        paths=paths,
        pipeline_name=pipeline_name,
        compiled_spec=compiled_spec,
        environment=environment,
        display_name=display_name,
        labels=labels,
        wait=wait,
    )


def executePipeline(
    pipeline_dir: pathlib.Path,
    environment: str,
    is_local: bool = False,
    is_lite: bool = True,
) -> str:
    """Backward-compatible wrapper around `execute_model_pipeline`."""
    model_dir, pipeline_name = mdk.util.framework.resolve_model_and_pipeline(
        pipeline_dir.name if isinstance(pipeline_dir, pathlib.Path) else str(pipeline_dir)
    )
    return execute_model_pipeline(
        model_dir=model_dir,
        pipeline_name=pipeline_name,
        environment=environment,
        is_local=is_local,
        is_lite=is_lite,
    )


def upload_immutable_pipeline_spec(
    paths: mdk.util.framework.ModelPaths,
    pipeline_name: str,
    compiled_spec: pathlib.Path,
    gcp_config: mdk.config.GCPConfig,
) -> str:
    """Uploads compiled KFP YAML spec to GCS (and optionally Artifact Registry KFP repo)."""
    bucket = gcp_config.data_bucket.removeprefix("gs://").rstrip("/")
    gcs_spec_uri = f"gs://{bucket}/pipelines/{paths.model_dir.name}/{pipeline_name}.yml"
    mdk.util.storage.upload(str(compiled_spec), gcs_spec_uri)
    logger.info("Uploaded immutable KFP pipeline spec to %s", gcs_spec_uri)

    if gcp_config.kfp_artifact_registry_repo:
        try:
            client = RegistryClient(host=gcp_config.kfp_artifact_registry_repo)
            template_name, version_sha = client.upload_pipeline(
                file_name=str(compiled_spec),
                tags=["latest", gcp_config.deployment_environment],
                extra_headers={"description": f"MDK pipeline {pipeline_name}"},
            )
            logger.info(
                "Published KFP template to Artifact Registry: %s (%s)",
                template_name,
                version_sha,
            )
        except Exception as exc:
            logger.warning(
                "Artifact Registry KFP template upload skipped/failed (falling back to GCS URI): %s",
                exc,
            )

    return gcs_spec_uri


def _sync_pipeline_schedule(
    job: google.cloud.aiplatform.PipelineJob,
    schedule_display_name: str,
    cron_schedule: str,
    service_account: str,
) -> None:
    """Creates or updates the scheduled Continuous Training `PipelineJobSchedule` idempotently."""
    existing = google.cloud.aiplatform.PipelineJobSchedule.list(
        filter=f'display_name="{schedule_display_name}"'
    )
    if existing:
        sched = existing[0]
        logger.info(
            "Updating existing PipelineJobSchedule '%s' (%s) with cron '%s'.",
            schedule_display_name,
            sched.resource_name,
            cron_schedule,
        )
        sched.update(cron=cron_schedule)
        return

    logger.info(
        "Creating PipelineJobSchedule '%s' with cron '%s'.",
        schedule_display_name,
        cron_schedule,
    )
    job.create_schedule(
        display_name=schedule_display_name,
        cron=cron_schedule,
        service_account=service_account,
        max_concurrent_run_count=1,
    )


def _delete_pipeline_schedule_if_exists(schedule_display_name: str) -> None:
    """Removes any stale PipelineJobSchedule when a pipeline's schedule is explicitly set to null."""
    existing = google.cloud.aiplatform.PipelineJobSchedule.list(
        filter=f'display_name="{schedule_display_name}"'
    )
    for sched in existing:
        logger.info(
            "Deleting disabled PipelineJobSchedule '%s' (%s).",
            schedule_display_name,
            sched.resource_name,
        )
        sched.delete()


def _resolve_pipeline_cron_schedule(
    general_config: dict,
    pipeline_cfg: dict,
    pipeline_name: str,
) -> tuple[str | None, bool]:
    """Resolves per-pipeline cron from `schedules.<pipeline_name>`, falling back to `training.cron_schedule` for single-pipeline models."""
    schedules_map = general_config.get("schedules")
    if isinstance(schedules_map, dict) and pipeline_name in schedules_map:
        raw_val = schedules_map[pipeline_name]
        cleaned = str(raw_val).strip() if raw_val is not None else ""
        return (cleaned or None), True

    declared_pipelines = pipeline_cfg.get("pipelines") or {}
    if len(declared_pipelines) <= 1:
        legacy_cron = general_config.get("training", {}).get("cron_schedule")
        cleaned_legacy = str(legacy_cron).strip() if legacy_cron is not None else ""
        return (cleaned_legacy or None), False

    return None, False


def submit_model_pipeline(
    paths: mdk.util.framework.ModelPaths,
    pipeline_name: str,
    compiled_spec: pathlib.Path,
    environment: str,
    display_name: str,
    labels: dict[str, str],
    wait: bool = False,
) -> str:
    """Submits `PipelineJob` to Vertex AI Pipelines and registers Cron CT schedule if configured."""
    gcp_config = mdk.config.GCPConfig.from_yaml_file(paths.get_gcp_config(environment))
    general_config = mdk.config.readAndMergeYAMLConfig(
        config_filename=pathlib.Path(paths.get_general_config()),
        environment=environment,
    )

    staging_dir = gcp_config.pipeline_staging_dir
    if not staging_dir.startswith("gs://"):
        staging_dir = f"gs://{staging_dir}"

    google.cloud.aiplatform.init(
        project=gcp_config.project_id,
        location=gcp_config.region,
        staging_bucket=staging_dir,
        service_account=gcp_config.pipeline_service_account,
    )

    gcs_spec_uri = upload_immutable_pipeline_spec(
        paths=paths,
        pipeline_name=pipeline_name,
        compiled_spec=compiled_spec,
        gcp_config=gcp_config,
    )

    pipeline_cfg = mdk.config.readYAMLConfig(paths.get_pipeline_config())
    for sibling_name in pipeline_cfg.get("pipelines") or {}:
        if sibling_name == pipeline_name:
            continue
        sibling_spec = paths.get_compiled_pipeline_path(sibling_name)
        if sibling_spec.is_file():
            upload_immutable_pipeline_spec(
                paths=paths,
                pipeline_name=sibling_name,
                compiled_spec=sibling_spec,
                gcp_config=gcp_config,
            )

    experiment = None
    try:
        experiment = google.cloud.aiplatform.Experiment.get_or_create(
            experiment_name=gcp_config.experiment_name
        )
    except google.api_core.exceptions.PermissionDenied as exc:
        logger.warning("Proceeding without Vertex AI Experiment attachment: %s", exc)

    parameter_values = {
        "environment": environment,
    }

    job = google.cloud.aiplatform.PipelineJob(
        display_name=display_name,
        template_path=gcs_spec_uri,
        pipeline_root=staging_dir,
        parameter_values=parameter_values,
        enable_caching=False,
        labels=labels,
    )

    schedule_display_name = f"{paths.model_dir.name}-{pipeline_name}-{environment}-cron".replace(
        "_", "-"
    )
    cron_schedule, explicitly_configured = _resolve_pipeline_cron_schedule(
        general_config=general_config,
        pipeline_cfg=pipeline_cfg,
        pipeline_name=pipeline_name,
    )
    if cron_schedule:
        _sync_pipeline_schedule(
            job=job,
            schedule_display_name=schedule_display_name,
            cron_schedule=cron_schedule,
            service_account=gcp_config.pipeline_service_account,
        )
    elif explicitly_configured:
        _delete_pipeline_schedule_if_exists(schedule_display_name)

    logger.info("Submitting Vertex AI PipelineJob: %s", display_name)
    job.submit(
        service_account=gcp_config.pipeline_service_account,
        experiment=experiment,
    )
    if wait:
        logger.info("Waiting for PipelineJob '%s' to complete...", job.resource_name)
        job.wait()

    logger.info("Submitted PipelineJob: %s", job.resource_name)
    return job.resource_name


def runPipelineLocally(
    compiledPipelineFilename: pathlib.Path | str,
    environment: str,
    model_dir: str = "",
    is_lite: bool = True,
) -> None:
    """Runs a compiled Kubeflow pipeline locally via `kfp.local.DockerRunner`."""
    cred_dir_host = pathlib.Path("local_outputs")
    cred_dir_host.mkdir(exist_ok=True)
    cred_file_name = "application_default_credentials.json"
    cred_file_host_path = cred_dir_host / cred_file_name

    source_cred_path = pathlib.Path(
        os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
    )
    if not source_cred_path.exists():
        raise FileNotFoundError(
            f"ADC file not found at {source_cred_path}. Run 'gcloud auth application-default login'."
        )
    shutil.copy(source_cred_path, cred_file_host_path)
    cred_file_container_path = pathlib.Path("/etc/gcp_secrets") / cred_file_name

    credentials_mount = Mount(
        target=str(cred_file_container_path),
        source=str(cred_file_host_path.absolute()),
        type="bind",
        read_only=True,
    )

    local_env = {
        "GOOGLE_APPLICATION_CREDENTIALS": str(cred_file_container_path),
    }
    if is_lite:
        local_env["MDK_LITE_MODE"] = "True"
    if model_dir:
        local_env[mdk.util.framework.ACTIVE_MODEL_ENV_VAR] = model_dir

    docker_runner_config = kfp.local.DockerRunner(
        mounts=[credentials_mount],
        environment=local_env,
    )
    kfp.local.init(runner=docker_runner_config)
    pipeline = kfp.components.load_component_from_file(str(compiledPipelineFilename))
    pipeline(environment=environment)


def _get_labels(
    paths: mdk.util.framework.ModelPaths,
    pipeline_name: str,
    environment: str,
) -> dict[str, str]:
    general_config = mdk.config.readAndMergeYAMLConfig(
        config_filename=pathlib.Path(paths.get_general_config()),
        environment=environment,
    )
    gcp_config = mdk.config.GCPConfig.from_yaml_file(paths.get_gcp_config(environment))

    finops_labels: dict[str, str] = {}
    try:
        cr_cfg = mdk.config.readCloudResourcesConfig(gcp_config.data_bucket)
        finops_labels = dict(cr_cfg.get("tags", {}))
        finops_labels.pop("creation_source", None)
    except Exception as exc:
        logger.debug("Skipping cloud-resources.yaml label lookup: %s", exc)

    extra_labels = dict(
        general_config.get("additional_pipeline_labels", {}).get(pipeline_name, {})
    )
    return finops_labels | extra_labels | {"pipeline_trigger_source": "mdk_run"}


def main() -> None:
    logging.basicConfig(format="", level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_or_pipeline")
    parser.add_argument("--environment", "-e", default="dev")
    parser.add_argument("--local", "-l", action="store_true", default=False)
    parser.add_argument("--lite", action="store_true", default=True)
    parser.add_argument("--wait", action="store_true", default=False)
    args = parser.parse_args(sys.argv[1:])

    model_dir, pipeline_name = mdk.util.framework.resolve_model_and_pipeline(
        args.model_or_pipeline
    )
    execute_model_pipeline(
        model_dir=model_dir,
        pipeline_name=pipeline_name,
        environment=args.environment,
        is_local=args.local,
        is_lite=args.lite,
        wait=args.wait,
    )


if __name__ == "__main__":
    main()
