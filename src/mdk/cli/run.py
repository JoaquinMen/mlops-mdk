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

"""Build container images, compile KFP v2 specs into `.build/`, and run/submit Vertex AI Pipelines."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)
WIDTH = 80


def run(
    *,
    pipeline_name: str | None = None,
    environment: str = "dev",
    local: bool = False,
    lite: bool = True,
    local_docker: bool = False,
    wait: bool = False,
    **_kwargs,
) -> str:
    """Executes the full MDK build -> compile -> submit lifecycle for a model or pipeline."""
    import mdk.config
    import mdk.pipeline_tools.build_images
    import mdk.pipeline_tools.compile_pipeline
    import mdk.pipeline_tools.execute_pipeline
    import mdk.util.framework

    model_dir, resolved_pipeline = mdk.util.framework.resolve_model_and_pipeline(
        pipeline_name
    )
    paths = mdk.util.framework.ModelPaths(model_dir=model_dir)

    gcp_config_path = paths.get_gcp_config(environment)
    gcp_config = mdk.config.GCPConfig.from_yaml_file(gcp_config_path)
    ar_repo = gcp_config.artifact_registry_repo
    if not ar_repo:
        raise RuntimeError(
            f"'artifact_registry_repo' is missing in {gcp_config_path}. Run 'mdk infra up' first."
        )

    _banner(
        f"Building images for '{model_dir.name}' ({'local-docker' if (local or local_docker) else 'Cloud Build'})"
    )
    image_digests = mdk.pipeline_tools.build_images.build_model_images(
        model_dir=model_dir,
        ar_repo=ar_repo,
        project_id=gcp_config.project_id,
        local_docker=local_docker,
        is_local_run=local,
    )
    for img in image_digests:
        logger.info("  Image digest: %s", img)

    _banner(f"Compiling KFP v2 pipeline '{resolved_pipeline}' into {paths.build_dir}")
    compiled_spec = mdk.pipeline_tools.compile_pipeline.compile_model_pipeline(
        model_dir=model_dir,
        pipeline_name=resolved_pipeline,
        ar_repo=ar_repo,
        tags=image_digests,
    )
    logger.info("  Compiled spec: %s", compiled_spec)

    _banner(
        f"{'Running locally' if local else 'Submitting to Vertex AI Pipelines'}: {resolved_pipeline}"
    )
    return mdk.pipeline_tools.execute_pipeline.execute_model_pipeline(
        model_dir=model_dir,
        pipeline_name=resolved_pipeline,
        environment=environment,
        is_local=local,
        is_lite=lite,
        wait=wait,
    )


def _banner(msg: str) -> None:
    padded = f" {msg} "
    logger.info(f"{padded:=^{WIDTH}}")
    if os.name == "nt":
        logger.debug("Running on Windows host.")
