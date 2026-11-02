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

"""Remove a config-only model instance from `models/<model_name>/` (local files only)."""

from __future__ import annotations

import logging
import pathlib
import shutil
import sys
from typing import Any

import yaml

import mdk.util.framework
from mdk.util.framework import MODEL_SLUG_RE, PIPELINE_CONFIG_BASENAME

logger = logging.getLogger(__name__)


def _stdin_is_interactive() -> bool:
    """Returns True only when a human can answer the confirmation prompt."""
    return sys.stdin is not None and sys.stdin.isatty()


def _declared_cloud_resources(model_dir: pathlib.Path) -> list[str]:
    """Lists Vertex AI resources declared in config.yml that `mdk rm` intentionally leaves untouched."""
    cfg_path = model_dir / "config" / "config.yml"
    try:
        cfg: Any = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(cfg, dict):
        return []

    declared = (
        ("general", "model_name", "Vertex AI Model Registry model"),
        ("deployment", "endpoint_name", "Vertex AI Endpoint"),
        ("model_monitoring", "model_monitor_display_name", "Vertex AI Model Monitor"),
    )
    resources: list[str] = []
    for section_name, field, label in declared:
        section = cfg.get(section_name)
        value = section.get(field) if isinstance(section, dict) else None
        if value:
            resources.append(f"{label} '{value}'")
    return resources


def rm(*, model_name: str, yes: bool = False, **_kwargs) -> pathlib.Path | None:
    """CLI handler for `mdk rm <model_name> [--yes]`.

    Deletes `models/<model_name>/` (config/, state/ and compiled `.build/` specs). Shared `templates/`
    modules, other models, and Google Cloud resources (Vertex AI Model Registry, Endpoints, Model
    Monitors, schedules) are never touched.
    """
    if not MODEL_SLUG_RE.match(model_name):
        raise ValueError(
            f"Invalid model_name '{model_name}'. Expected lowercase snake_case matching {MODEL_SLUG_RE.pattern}."
        )

    models_root = pathlib.Path("models")
    model_dir = models_root / model_name
    if model_dir.exists() and model_dir.resolve().parent != models_root.resolve():
        raise ValueError(
            f"Refusing to remove '{model_dir}': it resolves outside 'models/' ({model_dir.resolve()})."
        )

    discovered = mdk.util.framework.discover_models()
    if model_name not in discovered:
        raise ValueError(
            f"Model '{model_name}' not found under 'models/' (expected "
            f"models/{model_name}/config/{PIPELINE_CONFIG_BASENAME}). Discovered: {sorted(discovered)}"
        )

    cloud_resources = _declared_cloud_resources(model_dir)

    if not yes:
        if not _stdin_is_interactive():
            raise RuntimeError(
                f"Refusing to remove '{model_dir.as_posix()}/' without confirmation in a "
                "non-interactive session. Re-run with --yes."
            )
        answer = input(
            f"Remove '{model_dir.as_posix()}/' (config/, state/ and compiled .build/ specs)? "
            "Google Cloud resources are NOT deleted. [y/N]: "
        )
        if answer.strip().lower() not in {"y", "yes"}:
            logger.info("Aborted: '%s/' was not removed.", model_dir.as_posix())
            return None

    shutil.rmtree(model_dir)
    logger.info("✓ Removed config-only model '%s' (%s/).", model_name, model_dir.as_posix())
    logger.info("  Shared templates/ modules and other models are untouched.")
    if cloud_resources:
        logger.info("  Note: Google Cloud resources from previous `mdk run` executions were NOT deleted:")
        for resource in cloud_resources:
            logger.info("    • %s", resource)
        logger.info("    • Vertex AI PipelineJobSchedules and Model Monitoring schedules for this model")
    return model_dir
