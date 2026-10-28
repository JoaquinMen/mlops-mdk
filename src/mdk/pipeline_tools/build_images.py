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

"""Build container images declared in `pipeline_config.yml` via Cloud Build (default) or local Docker."""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import subprocess
import sys
import tempfile

import dotenv
import yaml

import mdk.config
import mdk.util.framework

logger = logging.getLogger(__name__)
WIDTH = 80


def _gcloud_env() -> dict[str, str]:
    """Preserves environment variables and appends Data Cloud resource attribution."""
    env = os.environ.copy()
    existing = env.get("CLOUDSDK_METRICS_ENVIRONMENT", "").strip()
    tag = "datacloud.antigravity"
    if tag not in existing.split():
        env["CLOUDSDK_METRICS_ENVIRONMENT"] = f"{existing} {tag}".strip()
    return env


def _validate_relative_repo_path(rel_path: str) -> pathlib.Path:
    """Ensures Dockerfile directory paths stay strictly within the repository root."""
    candidate = pathlib.Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Unsafe build_config_dir outside workspace: {rel_path}")
    return candidate


def build_and_push_image(
    image_uri: str,
    dockerfile_path: pathlib.Path,
    context_dir: pathlib.Path,
    project_id: str,
    use_cloud_build: bool = True,
    git_sha: str | None = None,
) -> str:
    """Builds and pushes a standalone container image (e.g., Cloud Run `ct-submission-service`)."""
    rel_dir = dockerfile_path.resolve().parent.relative_to(context_dir.resolve()).as_posix()
    if use_cloud_build:
        return _cloudBuildImage(
            image_url=image_uri,
            build_config_dir=rel_dir,
            project_id=project_id,
            git_sha=git_sha,
        )
    _dockerBuildImage(
        image_url=image_uri,
        build_config_dir=rel_dir,
        https_proxy=_read_dotenv().get("MDK_HTTPS_PROXY"),
        platform="linux/amd64",
        should_push_image=True,
        git_sha=git_sha,
    )
    return _getImageNamesWithDigest([image_uri])[0]


def resolve_existing_model_images(
    model_dir: pathlib.Path,
    ar_repo: str,
    project_id: str,
    image_name: str | None = None,
) -> list[str]:
    """Resolves existing Artifact Registry `@sha256` image digests without rebuilding containers."""
    paths = mdk.util.framework.ModelPaths(model_dir=model_dir)
    pipeline_config = mdk.config.readYAMLConfig(paths.get_pipeline_config())
    build_dir_lookup = _get_all_configured_images(pipeline_config, image_name)

    digests: list[str] = []
    for artifact in build_dir_lookup:
        image_url = f"{ar_repo}/{artifact}"
        describe_cmd = [
            "gcloud",
            "artifacts",
            "docker",
            "images",
            "describe",
            image_url,
            f"--project={project_id}",
            "--format=value(image_summary.fully_qualified_digest)",
            "--quiet",
        ]
        desc_proc = subprocess.run(
            describe_cmd,
            capture_output=True,
            text=True,
            env=_gcloud_env(),
            check=False,
        )
        if desc_proc.returncode != 0 or not desc_proc.stdout.strip():
            raise RuntimeError(
                f"Failed to resolve existing Artifact Registry @sha256 digest for '{image_url}': {desc_proc.stderr}"
            )
        digest_uri = desc_proc.stdout.strip()
        logger.info("Resolved existing digest: %s", digest_uri)
        digests.append(digest_uri)
    return digests


def build_model_images(
    model_dir: pathlib.Path,
    ar_repo: str,
    project_id: str,
    local_docker: bool = False,
    is_local_run: bool = False,
    image_name: str | None = None,
    git_sha: str | None = None,
) -> list[str]:
    """Builds all images in `models/<model>/config/pipeline_config.yml` and returns digest-pinned URIs."""
    dotenv_config = _read_dotenv()
    paths = mdk.util.framework.ModelPaths(model_dir=model_dir)
    pipeline_config = mdk.config.readYAMLConfig(paths.get_pipeline_config())
    build_dir_lookup = _get_all_configured_images(pipeline_config, image_name)

    if is_local_run:
        platform = f"linux/{os.uname().machine}"
        image_urls: list[str] = []
        for artifact, build_dir in build_dir_lookup.items():
            image_url = f"{ar_repo}/{artifact}"
            _dockerBuildImage(
                image_url=image_url,
                build_config_dir=build_dir,
                https_proxy=dotenv_config.get("MDK_HTTPS_PROXY"),
                platform=platform,
                should_push_image=False,
                git_sha=git_sha,
            )
            image_urls.append(image_url)
        return []

    if local_docker:
        image_urls = []
        for artifact, build_dir in build_dir_lookup.items():
            image_url = f"{ar_repo}/{artifact}"
            _dockerBuildImage(
                image_url=image_url,
                build_config_dir=build_dir,
                https_proxy=dotenv_config.get("MDK_HTTPS_PROXY"),
                platform="linux/amd64",
                should_push_image=True,
                git_sha=git_sha,
            )
            image_urls.append(image_url)
        return _getImageNamesWithDigest(image_urls)

    # Default: Google Cloud Build
    digests: list[str] = []
    for artifact, build_dir in build_dir_lookup.items():
        image_url = f"{ar_repo}/{artifact}"
        digest_uri = _cloudBuildImage(
            image_url=image_url,
            build_config_dir=build_dir,
            project_id=project_id,
            git_sha=git_sha,
        )
        digests.append(digest_uri)
    return digests


def buildImages(
    pipeline_dir: pathlib.Path,
    ar_repo: str,
    is_local: bool,
    image_name: str | None = None,
    git_sha: str | None = None,
    local_docker: bool = False,
    project_id: str | None = None,
) -> list[str]:
    """Backward-compatible wrapper around `build_model_images`."""
    model_dir, _ = mdk.util.framework.resolve_model_and_pipeline(
        pipeline_dir.name if isinstance(pipeline_dir, pathlib.Path) else str(pipeline_dir)
    )
    resolved_project = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    if not resolved_project and "/" in ar_repo:
        parts = ar_repo.split("/")
        if len(parts) >= 2:
            resolved_project = parts[1]
    return build_model_images(
        model_dir=model_dir,
        ar_repo=ar_repo,
        project_id=resolved_project,
        local_docker=local_docker or is_local,
        is_local_run=is_local,
        image_name=image_name,
        git_sha=git_sha,
    )


def _get_all_configured_images(
    pipeline_config: dict,
    image_name_to_build: str | None = None,
) -> dict[str, str]:
    """Returns `{artifact: build_config_dir}` for all images declared in `pipeline_config.yml`."""
    images_section = pipeline_config.get("images", {})
    lookup: dict[str, str] = {}
    for key, img_cfg in images_section.items():
        if image_name_to_build and key != image_name_to_build and img_cfg.get("artifact") != image_name_to_build:
            continue
        artifact = img_cfg["artifact"]
        build_dir = str(_validate_relative_repo_path(img_cfg["build_config_dir"]))
        lookup[artifact] = build_dir

    if image_name_to_build and not lookup:
        raise ValueError(
            f"Image '{image_name_to_build}' not found in pipeline_config.yml."
        )
    return lookup


def _cloudBuildImage(
    image_url: str,
    build_config_dir: str,
    project_id: str,
    git_sha: str | None = None,
) -> str:
    """Submits a subdirectory Dockerfile build to Google Cloud Build and resolves its `@sha256` digest."""
    safe_dir = _validate_relative_repo_path(build_config_dir)
    dockerfile_rel = (safe_dir / "Dockerfile").as_posix()
    if not pathlib.Path(dockerfile_rel).is_file():
        raise FileNotFoundError(f"Dockerfile not found at '{dockerfile_rel}'.")

    bare_image_url = image_url.split(":")[0]
    tags = [image_url]
    if git_sha:
        tags.append(f"{bare_image_url}:{git_sha}")

    docker_args = ["build", "--platform=linux/amd64", "-f", dockerfile_rel]
    for tag in tags:
        docker_args.extend(["-t", tag])
    docker_args.append(".")

    cloudbuild_spec = {
        "steps": [
            {
                "name": "gcr.io/cloud-builders/docker",
                "args": docker_args,
            }
        ],
        "images": tags,
    }

    msg = f" Cloud Build image: {image_url.split('/')[-1]} "
    logger.info(f"{msg:=^{WIDTH}}")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_cloudbuild.yaml", delete=False, encoding="utf-8"
    ) as tmp_cfg:
        yaml.safe_dump(cloudbuild_spec, tmp_cfg, sort_keys=False)
        tmp_cfg_path = tmp_cfg.name

    try:
        submit_cmd = [
            "gcloud",
            "builds",
            "submit",
            ".",
            f"--config={tmp_cfg_path}",
            f"--project={project_id}",
            "--quiet",
        ]
        logger.info(" ".join(submit_cmd))
        res = subprocess.run(submit_cmd, env=_gcloud_env(), check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Cloud Build failed for '{image_url}' with exit code {res.returncode}."
            )
    finally:
        if os.path.exists(tmp_cfg_path):
            os.remove(tmp_cfg_path)

    describe_cmd = [
        "gcloud",
        "artifacts",
        "docker",
        "images",
        "describe",
        image_url,
        f"--project={project_id}",
        "--format=value(image_summary.fully_qualified_digest)",
        "--quiet",
    ]
    desc_proc = subprocess.run(
        describe_cmd,
        capture_output=True,
        text=True,
        env=_gcloud_env(),
        check=False,
    )
    if desc_proc.returncode != 0 or not desc_proc.stdout.strip():
        raise RuntimeError(
            f"Failed to resolve Artifact Registry @sha256 digest for '{image_url}': {desc_proc.stderr}"
        )
    digest_uri = desc_proc.stdout.strip()
    logger.info("Resolved digest: %s", digest_uri)
    return digest_uri


def _dockerBuildImage(
    image_url: str,
    build_config_dir: str,
    https_proxy: str | None,
    platform: str,
    should_push_image: bool,
    git_sha: str | None = None,
) -> str:
    """Builds and optionally pushes a container image using the local Docker daemon."""
    safe_dir = _validate_relative_repo_path(build_config_dir)
    dockerfile = (safe_dir / "Dockerfile").as_posix()
    cmd = [
        "docker",
        "build",
        ".",
        "--tag",
        image_url,
        "--cache-from",
        image_url,
        "--platform",
        platform,
        "--file",
        dockerfile,
        "--progress=plain",
    ]

    bare_image_url = image_url.split(":")[0]
    if git_sha:
        cmd += ["--tag", f"{bare_image_url}:{git_sha}"]
    if https_proxy:
        cmd += ["--build-arg", f"HTTPS_PROXY={https_proxy}"]

    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"docker build failed with exit code {rc}")

    if should_push_image:
        push_cmd = ["docker", "push", "--all-tags", bare_image_url]
        rc = subprocess.run(push_cmd, check=False).returncode
        if rc != 0:
            raise RuntimeError(f"docker push failed with exit code {rc}")

    return image_url


def _getImageNamesWithDigest(image_urls: list[str]) -> list[str]:
    """Resolves `@sha256` digests from local Docker daemon after pushing."""
    image_names_with_digests: list[str] = []
    for image_url in image_urls:
        proc = subprocess.run(
            ["docker", "inspect", image_url, "--format={{.RepoDigests}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"docker inspect failed for {image_url}: {proc.stderr}")
        line = proc.stdout.strip().lstrip("[").rstrip("]").split()[0]
        image_names_with_digests.append(line)
    return image_names_with_digests


def _read_dotenv() -> dict[str, str | None]:
    dotenv_file = pathlib.Path(".env")
    if dotenv_file.exists():
        return dict(dotenv.dotenv_values(".env"))
    return {}


def main() -> None:
    logging.basicConfig(format="", level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_or_pipeline", help="Model name or pipeline key.")
    parser.add_argument("ar_repo", help="Artifact Registry Docker repository URL.")
    parser.add_argument("--project-id", default="", help="GCP project ID.")
    parser.add_argument("--image-name", default=None)
    parser.add_argument("--git-sha", default=None)
    parser.add_argument("--local", "-l", action="store_true", default=False)
    parser.add_argument("--local-docker", action="store_true", default=False)
    args = parser.parse_args(sys.argv[1:])

    model_dir, _ = mdk.util.framework.resolve_model_and_pipeline(args.model_or_pipeline)
    build_model_images(
        model_dir=model_dir,
        ar_repo=args.ar_repo,
        project_id=args.project_id,
        local_docker=args.local_docker,
        is_local_run=args.local,
        image_name=args.image_name,
        git_sha=args.git_sha,
    )


if __name__ == "__main__":
    main()
