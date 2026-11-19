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

"""`mdk infra` CLI orchestration for single-project MDK Lite + Continuous Training Terraform."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import shutil
import subprocess

import yaml

from mdk.config import GCPConfig, readAndMergeYAMLConfig
from mdk.data.feature_store import FeatureContract
from mdk.pipeline_tools.build_images import build_and_push_image
from mdk.util.framework import ModelPaths, discover_models, get_repo_root

logger = logging.getLogger(__name__)

TERRAFORM_DOCKER_IMAGE = "hashicorp/terraform:1.9.8"


def _resolve_project_id(explicit_project: str | None) -> str:
    if explicit_project:
        return explicit_project.strip()
    env_proj = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if env_proj:
        return env_proj
    gcloud_bin = shutil.which("gcloud")
    if gcloud_bin:
        res = subprocess.run(
            [gcloud_bin, "config", "get-value", "project"],
            check=False,
            shell=False,
            capture_output=True,
            text=True,
        )
        candidate = res.stdout.strip()
        if res.returncode == 0 and candidate and candidate != "(unset)":
            return candidate
    raise RuntimeError(
        "Unable to determine Google Cloud project ID. Pass --project <PROJECT_ID> or set GOOGLE_CLOUD_PROJECT."
    )


def build_terraform_command(tf_dir: pathlib.Path, args: list[str]) -> list[str]:
    """Builds a `shell=False` command array using local `terraform` or Docker `hashicorp/terraform` fallback."""
    resolved_tf_dir = tf_dir.resolve()
    search_path = os.environ.get("PATH", "")
    local_bin = str(pathlib.Path.home() / ".local" / "bin")
    if local_bin not in search_path.split(os.pathsep):
        search_path = f"{search_path}{os.pathsep}{local_bin}" if search_path else local_bin
    tf_bin = shutil.which("terraform", path=search_path)
    if tf_bin:
        return [tf_bin, f"-chdir={resolved_tf_dir}", *args]

    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError(
            "Neither `terraform` nor `docker` was found on PATH. Install Terraform >= 1.6 or Docker."
        )

    repo_root = get_repo_root().resolve()
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{repo_root}:{repo_root}",
        "-w",
        str(resolved_tf_dir),
    ]

    gcloud_cfg_dir = pathlib.Path.home() / ".config" / "gcloud"
    if gcloud_cfg_dir.is_dir():
        adc_file = gcloud_cfg_dir / "application_default_credentials.json"
        cmd.extend(["-v", f"{gcloud_cfg_dir}:/tmp/.gcloud:ro"])
        if adc_file.is_file():
            cmd.extend(["-e", "GOOGLE_APPLICATION_CREDENTIALS=/tmp/.gcloud/application_default_credentials.json"])

    if "GOOGLE_CLOUD_PROJECT" in os.environ:
        cmd.extend(["-e", f"GOOGLE_CLOUD_PROJECT={os.environ['GOOGLE_CLOUD_PROJECT']}"])

    cmd.append(TERRAFORM_DOCKER_IMAGE)
    cmd.extend(args)
    return cmd


def _terraform_env() -> dict[str, str]:
    """Prepares Terraform environment variables, injecting fresh gcloud OAuth token when available."""
    env = os.environ.copy()
    if "GOOGLE_OAUTH_ACCESS_TOKEN" not in env:
        gcloud_bin = shutil.which("gcloud")
        if gcloud_bin:
            tok_proc = subprocess.run(
                [gcloud_bin, "auth", "print-access-token", "--quiet"],
                check=False,
                shell=False,
                capture_output=True,
                text=True,
            )
            token = (tok_proc.stdout or "").strip()
            if tok_proc.returncode == 0 and token:
                env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
                env["GOOGLE_OAUTH_ACCESS_TOKEN"] = token
    return env


def _run_tf(tf_dir: pathlib.Path, args: list[str], capture_json: bool = False) -> str:
    cmd = build_terraform_command(tf_dir=tf_dir, args=args)
    logger.info("Executing Terraform: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        env=_terraform_env(),
        check=False,
        shell=False,
        capture_output=capture_json,
        text=True,
    )
    if result.returncode != 0:
        stderr_msg = (result.stderr or "").strip()
        raise RuntimeError(f"Terraform command failed ({' '.join(args)}): {stderr_msg}")
    return result.stdout or ""


def resolve_infra_model(model: str | None, models_root: pathlib.Path | None = None) -> str:
    """Returns the model whose state `mdk infra up` writes: explicit `--model`, or the only configured model."""
    if model:
        return model
    models = discover_models(models_root)
    if len(models) == 1:
        return next(iter(models))
    raise ValueError(
        "Specify --model <model_name> for `mdk infra up` "
        f"(found {len(models)} configured models under models/: {sorted(models)})."
    )


def build_feature_store_tf_var(
    model_dir: pathlib.Path,
    project_id: str,
    dataset_id: str = "ml_dataset",
    environment: str = "dev",
) -> str | None:
    """Builds `-var=feature_store_config=<json>` when `feature_store.enabled` is true."""
    gen_path = model_dir / "config" / "config.yml"
    if not gen_path.is_file():
        return None
    general_cfg = readAndMergeYAMLConfig(config_filename=str(gen_path), environment=environment)
    fs_cfg = general_cfg.get("feature_store")
    if not isinstance(fs_cfg, dict) or not bool(fs_cfg.get("enabled", False)):
        return None

    contract = FeatureContract.from_general_config(
        general_cfg,
        default_project_id=project_id,
        default_dataset_id=dataset_id,
    )
    if not contract.entity_id_columns:
        raise ValueError(
            f"`feature_store.enabled: true` in {gen_path.as_posix()} requires non-empty "
            "`preprocessing.id_columns` or `feature_store.entity_id_columns`."
        )

    source_table_id = contract.normalized_bq_table_id.split(".")[-1]
    enable_online = bool(fs_cfg.get("enable_online_store", False))
    online_store_name = str(
        contract.online_store_name or f"{contract.feature_group_id}_online"
    )
    feature_view_id = str(
        contract.feature_view_id or f"{contract.feature_group_id}_view"
    )
    payload = {
        "enabled": True,
        "create_seed_bq_table": bool(fs_cfg.get("create_seed_bq_table", False)),
        "source_table_id": source_table_id,
        "feature_group_id": contract.feature_group_id,
        "entity_id_columns": list(contract.entity_id_columns),
        "feature_timestamp_col": contract.feature_timestamp_column,
        "features": [
            {
                "name": spec.name,
                "bq_type": "STRING" if spec.role == "categorical" else "FLOAT",
            }
            for spec in contract.features
        ],
        "target_column": {
            "name": contract.target_column,
            "bq_type": str(fs_cfg.get("target_bq_type", "INTEGER")),
        },
        "enable_online_store": enable_online,
        "online_store_name": online_store_name,
        "feature_view_id": feature_view_id,
        "online_sync_cron": str(fs_cfg.get("online_sync_cron", "0 * * * *")),
    }
    return f"-var=feature_store_config={json.dumps(payload, sort_keys=True)}"


def infra(
    action: str,
    model: str | None = None,
    environment: str = "dev",
    project: str | None = None,
    region: str = "us-central1",
    auto_approve: bool = True,
    local_docker: bool = False,
) -> pathlib.Path | None:
    """Provisions (`up`) or tears down (`destroy`) MDK Lite + Continuous Training infrastructure."""
    repo_root = get_repo_root()
    tf_dir = repo_root / "infra" / "terraform-lite"
    if not tf_dir.is_dir():
        raise FileNotFoundError(f"Terraform directory not found: {tf_dir}")
    # Fail fast (before any Terraform call) when the target model is ambiguous.
    target_model = resolve_infra_model(model, repo_root / "models") if action != "destroy" else ""

    project_id = _resolve_project_id(project)
    approve_flags = ["-auto-approve"] if auto_approve else []

    _run_tf(tf_dir, ["init", "-input=false"])

    base_vars = [
        f"-var=project_id={project_id}",
        f"-var=region={region}",
        f"-var=environment={environment}",
    ]

    if action == "destroy":
        _run_tf(tf_dir, ["destroy", "-input=false", *approve_flags, *base_vars])
        logger.info("✓ Destroyed MDK Lite + Continuous Training infrastructure in %s.", project_id)
        return None

    # Stage 1: Ensure Google Cloud APIs & Artifact Registries exist before Cloud Build pushes ct-submission-service
    bootstrap_targets = [
        "-target=google_project_service.apis",
        "-target=google_artifact_registry_repository.docker_repo",
        "-target=google_artifact_registry_repository.kfp_repo",
    ]
    _run_tf(
        tf_dir,
        ["apply", "-input=false", *approve_flags, *base_vars, *bootstrap_targets],
    )

    # Stage 2: Build & push the authenticated Cloud Run CT Submission Service container
    ar_docker_repo = f"{region}-docker.pkg.dev/{project_id}/ml-pipelines-repo"
    ct_image_uri = f"{ar_docker_repo}/ct-submission-service:latest"
    ct_dockerfile = repo_root / "services" / "ct_submission_service" / "Dockerfile"
    ct_digest_uri = build_and_push_image(
        image_uri=ct_image_uri,
        dockerfile_path=ct_dockerfile,
        context_dir=repo_root,
        project_id=project_id,
        use_cloud_build=not local_docker,
    )

    # Stage 3: Apply complete single-project MDK Lite + Continuous Training stack
    fs_tf_var = build_feature_store_tf_var(
        model_dir=repo_root / "models" / target_model,
        project_id=project_id,
        environment=environment,
    )
    stage3_vars = [*base_vars, f"-var=ct_service_image={ct_digest_uri}"]
    if fs_tf_var is not None:
        stage3_vars.append(fs_tf_var)
    _run_tf(
        tf_dir,
        [
            "apply",
            "-input=false",
            *approve_flags,
            *stage3_vars,
        ],
    )

    # Stage 4: Export Terraform outputs into models/<model>/state/<environment>.yml
    raw_outputs = _run_tf(tf_dir, ["output", "-json"], capture_json=True)
    tf_outputs = json.loads(raw_outputs)

    def _out(key: str, default: str | None = None) -> str | None:
        entry = tf_outputs.get(key)
        if isinstance(entry, dict) and entry.get("value") is not None:
            return str(entry["value"])
        return default

    state_dict = {
        "project_id": _out("project_id", project_id),
        "region": _out("region", region),
        "pipeline_service_account": _out("pipeline_service_account"),
        "data_bucket": _out("data_bucket"),
        "pipeline_staging_dir": _out("pipeline_staging_dir"),
        "artifact_registry_repo": _out("artifact_registry_repo", ar_docker_repo),
        "kfp_artifact_registry_repo": _out("kfp_artifact_registry_repo"),
        "experiment_name": f"{target_model.replace('_', '-')}-{environment}",
        "deployment_environment": environment,
        "retrain_notification_channel": _out("retrain_notification_channel"),
        "spark_subnetwork_uri": _out("spark_subnetwork_uri"),
    }
    validated = GCPConfig.model_validate(state_dict)

    paths = ModelPaths(repo_root / "models" / target_model)
    state_path = paths.state_dir / f"{environment}.yml"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        yaml.safe_dump(validated.model_dump(mode="json", exclude_none=True), sort_keys=False),
        encoding="utf-8",
    )
    logger.info("✓ Provisioned MDK Lite + CT infrastructure and wrote %s", state_path)
    return state_path
