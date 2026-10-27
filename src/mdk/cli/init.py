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

"""Scaffold a config-only model instance under `models/<model_name>/`."""

from __future__ import annotations

import logging
import pathlib
import re

import yaml

logger = logging.getLogger(__name__)

_MODEL_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{1,62}$")


def init(
    *,
    model_name: str,
    overwrite: bool = False,
    **_kwargs,
) -> pathlib.Path:
    """Creates a config-only model directory under `models/<model_name>/config/`."""
    if not _MODEL_SLUG_RE.match(model_name):
        raise ValueError(
            f"Invalid model_name '{model_name}'. Expected lowercase snake_case matching {_MODEL_SLUG_RE.pattern}."
        )

    model_dir = pathlib.Path("models") / model_name
    config_dir = model_dir / "config"
    state_dir = model_dir / "state"

    if config_dir.exists() and any(config_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Model directory '{model_dir}' already exists. Pass --overwrite to replace."
        )

    config_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    kebab_name = model_name.replace("_", "-")
    pipeline_cfg = {
        "lite": True,
        "images": {
            "standard": {
                "artifact": "standard:latest",
                "build_config_dir": "templates/images/standard",
            },
            "serving": {
                "artifact": "tabular-serving:latest",
                "build_config_dir": "templates/images/serving",
            },
        },
        "pipelines": {
            f"{model_name}_e2e": {
                "description": f"End-to-end training, Champion/Challenger promotion, serving & drift CT for {model_name}",
                "function": "pipeline",
                "module_path": "templates/pipelines/e2e_ct_pipeline/pipeline.py",
            }
        },
        "components": {
            "preprocess": {
                "function": "preprocess",
                "module_path": "templates/preprocessing/bq_tabular/component.py",
                "image_artifact": "standard:latest",
                "cpu": "2",
                "mem": "8G",
            },
            "train": {
                "function": "train",
                "module_path": "templates/training/xgboost_sklearn/component.py",
                "image_artifact": "standard:latest",
                "cpu": "4",
                "mem": "16G",
            },
            "evaluate": {
                "function": "evaluate",
                "module_path": "templates/evaluation/champion_challenger/component.py",
                "image_artifact": "standard:latest",
                "cpu": "2",
                "mem": "8G",
            },
            "serve": {
                "function": "serve",
                "module_path": "templates/serving/vertex_online_endpoint/component.py",
                "image_artifact": "standard:latest",
                "cpu": "2",
                "mem": "4G",
            },
            "monitor": {
                "function": "monitor",
                "module_path": "templates/monitoring/vertex_drift_monitor/component.py",
                "image_artifact": "standard:latest",
                "cpu": "2",
                "mem": "4G",
            },
        },
    }

    general_cfg = {
        "general": {
            "model_name": f"{kebab_name}-predictor",
            "model_inference_reference": "champion",
        },
        "training": {
            "cron_schedule": "0 2 * * 0",
        },
        "evaluation": {
            "primary_metric": "roc_auc",
            "higher_is_better": True,
            "min_threshold": 0.70,
            "min_improvement_delta": 0.005,
        },
    }

    (config_dir / "pipeline_config.yml").write_text(
        yaml.safe_dump(pipeline_cfg, sort_keys=False), encoding="utf-8"
    )
    (config_dir / "config.yml").write_text(
        yaml.safe_dump(general_cfg, sort_keys=False), encoding="utf-8"
    )
    logger.info("Initialized config-only model skeleton at %s", model_dir)
    return model_dir
