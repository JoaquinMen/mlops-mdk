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

"""List configured models, pipelines, and bound template slots."""

from __future__ import annotations

import logging
from typing import Any

import mdk.config
import mdk.util.framework

logger = logging.getLogger(__name__)


def list_models() -> builtins_list[dict[str, Any]]:
    """Returns metadata for every discovered model under `models/`."""
    results = []
    for model_name, model_dir in mdk.util.framework.discover_models().items():
        pipe_cfg = mdk.config.readYAMLConfig(
            model_dir / "config" / mdk.util.framework.PIPELINE_CONFIG_BASENAME
        )
        pipelines = [k for k in pipe_cfg.get("pipelines", {})]
        slots = {
            slot: cfg.get("module_path", "")
            for slot, cfg in pipe_cfg.get("components", {}).items()
        }
        results.append(
            {
                "model": model_name,
                "model_dir": model_dir.as_posix(),
                "pipelines": pipelines,
                "slots": slots,
            }
        )
    return results


builtins_list = list


def list(**_kwargs) -> builtins_list[dict[str, Any]]:
    """CLI handler for `mdk list`."""
    models = list_models()
    if not models:
        logger.info("No models configured under models/.")
        return []
    logger.info("Configured MDK Models & Pipelines:")
    for item in models:
        logger.info(
            "  • %s (pipelines: %s)",
            item["model"],
            ", ".join(item["pipelines"]),
        )
        for slot_name, mod_path in item["slots"].items():
            logger.info("      [%s] -> %s", slot_name, mod_path)
    return models
