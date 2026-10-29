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
import shutil
from typing import Any

import yaml

import mdk.util.framework
from mdk.util.framework import MODEL_SLUG_RE, PIPELINE_CONFIG_BASENAME

logger = logging.getLogger(__name__)


def init(
    *,
    model_name: str,
    overwrite: bool = False,
    from_model: str | None = None,
    **_kwargs,
) -> pathlib.Path:
    """Creates a config-only model directory under `models/<model_name>/`.

    With `from_model`, clones a ready-to-run model (configs + GCP state) from an existing
    `models/<from_model>/` instance and assigns unique Vertex AI resource names. Without it,
    writes a minimal skeleton bound to the shared `templates/` catalog.
    """
    if not MODEL_SLUG_RE.match(model_name):
        raise ValueError(
            f"Invalid model_name '{model_name}'. Expected lowercase snake_case matching {MODEL_SLUG_RE.pattern}."
        )

    src_dir = _resolve_source_model(from_model, model_name) if from_model is not None else None

    model_dir = pathlib.Path("models") / model_name
    config_dir = model_dir / "config"
    state_dir = model_dir / "state"

    if config_dir.exists() and any(config_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Model directory '{model_dir}' already exists. Pass --overwrite to replace."
        )

    if src_dir is not None and from_model is not None:
        return _clone_from_existing_model(
            model_name=model_name,
            from_model=from_model,
            src_dir=src_dir,
            model_dir=model_dir,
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
    logger.info(
        "Tip: `mdk init %s --from <existing_model> --overwrite` clones a ready-to-run model "
        "(data source, features, serving, monitoring & GCP state) instead of this blank skeleton.",
        model_name,
    )
    return model_dir


def _resolve_source_model(from_model: str, model_name: str) -> pathlib.Path:
    """Validates `--from` and returns the existing source model directory."""
    if not MODEL_SLUG_RE.match(from_model):
        raise ValueError(
            f"Invalid --from model '{from_model}'. Expected lowercase snake_case matching {MODEL_SLUG_RE.pattern}."
        )
    if from_model == model_name:
        raise ValueError(f"--from must reference a different, existing model (got '{from_model}').")
    models = mdk.util.framework.discover_models()
    if from_model not in models:
        raise ValueError(
            f"Source model '{from_model}' not found under 'models/'. Discovered: {sorted(models)}"
        )
    return models[from_model]


def _derive_pipeline_key(source_key: str, *, from_model: str, model_name: str, single: bool) -> str:
    """Derives the cloned pipeline key (pipeline keys must stay unique across every `models/*`)."""
    if source_key == from_model or source_key.startswith(f"{from_model}_"):
        return model_name + source_key[len(from_model):]
    if single:
        return f"{model_name}_e2e"
    return f"{model_name}_{source_key}"


def _rename_key_sub(old_key: str, new_key: str) -> tuple[str, str]:
    """Line-anchored substitution renaming a mapping key (e.g. `  shipment_delay_e2e:`)."""
    return rf"^([ \t]*){re.escape(old_key)}:([ \t]*)$", rf"\g<1>{new_key}:\g<2>"


def _replace_value_sub(field: str, old_value: str, new_value: str) -> tuple[str, str]:
    """Line-anchored substitution replacing a scalar value while preserving quotes & trailing comments."""
    return (
        rf"^([ \t]*{re.escape(field)}:[ \t]*)([\"']?){re.escape(old_value)}\2([ \t]*(?:#.*)?)$",
        rf"\g<1>\g<2>{new_value}\g<2>\g<3>",
    )


def _dump_yaml(data: dict[str, Any]) -> str:
    """Dumps YAML with a blank line between top-level sections."""
    return "\n".join(
        yaml.safe_dump({key: value}, sort_keys=False, allow_unicode=True)
        for key, value in data.items()
    )


def _patch_yaml_text(
    source_text: str,
    substitutions: list[tuple[str, str]],
    expected: dict[str, Any],
) -> str:
    """Keeps the hand-authored YAML layout; falls back to a normalized dump if the patch diverges."""
    patched = source_text
    for pattern, replacement in substitutions:
        patched = re.sub(pattern, replacement, patched, flags=re.MULTILINE)
    try:
        if yaml.safe_load(patched) == expected:
            return patched
    except yaml.YAMLError:
        pass
    logger.debug("Layout-preserving YAML patch diverged; writing normalized YAML instead.")
    return _dump_yaml(expected)


def _get_section(cfg: dict[str, Any], *path: str) -> dict[str, Any] | None:
    """Returns a nested mapping (e.g. `model_monitoring.retraining`) or None when absent."""
    node: Any = cfg
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node if isinstance(node, dict) else None


def _clone_from_existing_model(
    *,
    model_name: str,
    from_model: str,
    src_dir: pathlib.Path,
    model_dir: pathlib.Path,
) -> pathlib.Path:
    """Clones `src_dir` configs + GCP state into `model_dir` with unique, model-scoped resource names."""
    kebab = model_name.replace("_", "-")
    renamed: list[tuple[str, str, str]] = []

    # 1. Copy every declarative file under config/ (compiled `.build/` specs are never cloned).
    shutil.copytree(src_dir / "config", model_dir / "config", dirs_exist_ok=True)

    # 2. pipeline_config.yml: re-key pipelines so `get_pipeline_mapping()` stays collision-free.
    pipe_text = (src_dir / "config" / PIPELINE_CONFIG_BASENAME).read_text(encoding="utf-8")
    pipe_cfg: dict[str, Any] = yaml.safe_load(pipe_text) or {}
    src_pipelines: dict[str, Any] = pipe_cfg.get("pipelines") or {}
    key_map = {
        key: _derive_pipeline_key(
            key, from_model=from_model, model_name=model_name, single=len(src_pipelines) == 1
        )
        for key in src_pipelines
    }
    pipe_cfg["pipelines"] = {key_map[key]: entry for key, entry in src_pipelines.items()}
    pipe_subs = [_rename_key_sub(old, new) for old, new in key_map.items() if old != new]
    (model_dir / "config" / PIPELINE_CONFIG_BASENAME).write_text(
        _patch_yaml_text(pipe_text, pipe_subs, pipe_cfg), encoding="utf-8"
    )
    renamed.extend(("Pipeline key", old, new) for old, new in key_map.items() if old != new)

    # 3. config.yml: dedicated Vertex AI resource names so the clone never collides with its source.
    gen_src = src_dir / "config" / "config.yml"
    if gen_src.is_file():
        gen_text = gen_src.read_text(encoding="utf-8")
        gen_cfg: dict[str, Any] = yaml.safe_load(gen_text) or {}
        gen_subs: list[tuple[str, str]] = []
        resource_names = (
            (("general",), "model_name", f"{kebab}-predictor", "Vertex AI Model Registry"),
            (("deployment",), "endpoint_name", f"{kebab}-endpoint", "Vertex AI Endpoint"),
            (("model_monitoring",), "model_monitor_display_name", f"{kebab}-monitor", "Model Monitor"),
            (
                ("model_monitoring",),
                "model_monitor_job_display_name",
                f"{kebab}-drift-job",
                "Model Monitoring job",
            ),
        )
        for section_path, field, new_value, label in resource_names:
            section = _get_section(gen_cfg, *section_path)
            old_value = section.get(field) if section is not None else None
            if section is not None and isinstance(old_value, str) and old_value != new_value:
                section[field] = new_value
                gen_subs.append(_replace_value_sub(field, old_value, new_value))
                renamed.append((label, old_value, new_value))

        # Drift-triggered CT must retrain the clone's own pipeline, never the source model's.
        retraining = _get_section(gen_cfg, "model_monitoring", "retraining")
        for field in ("training_pipeline_name", "inference_pipeline_name"):
            old_value = retraining.get(field) if retraining is not None else None
            if retraining is not None and isinstance(old_value, str) and old_value in key_map:
                retraining[field] = key_map[old_value]
                gen_subs.append(_replace_value_sub(field, old_value, key_map[old_value]))

        labels = gen_cfg.get("additional_pipeline_labels")
        if isinstance(labels, dict):
            gen_cfg["additional_pipeline_labels"] = {
                key_map.get(key, key): value for key, value in labels.items()
            }
            gen_subs.extend(
                _rename_key_sub(key, key_map[key])
                for key in labels
                if isinstance(key, str) and key in key_map and key_map[key] != key
            )

        (model_dir / "config" / "config.yml").write_text(
            _patch_yaml_text(gen_text, gen_subs, gen_cfg), encoding="utf-8"
        )

    # 4. state/<env>.yml: inherit shared single-project GCP bindings with a dedicated Vertex AI Experiment.
    state_dir = model_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    src_state_dir = src_dir / "state"
    inherited_envs: list[str] = []
    state_files = sorted(src_state_dir.glob("*.yml")) if src_state_dir.is_dir() else []
    for state_src in state_files:
        state_text = state_src.read_text(encoding="utf-8")
        state_cfg: dict[str, Any] = yaml.safe_load(state_text) or {}
        environment = state_src.stem
        new_experiment = f"{kebab}-{environment}"  # mirrors the `mdk infra up` naming convention
        old_experiment = state_cfg.get("experiment_name")
        state_cfg["experiment_name"] = new_experiment
        state_subs: list[tuple[str, str]] = []
        if isinstance(old_experiment, str) and old_experiment != new_experiment:
            state_subs.append(_replace_value_sub("experiment_name", old_experiment, new_experiment))
            renamed.append((f"Vertex AI Experiment ({environment})", old_experiment, new_experiment))
        (state_dir / state_src.name).write_text(
            _patch_yaml_text(state_text, state_subs, state_cfg), encoding="utf-8"
        )
        inherited_envs.append(environment)

    # 5. Transparent summary (exact resource names the next `mdk run` will create or reuse).
    logger.info("✓ Initialized '%s' from '%s' at %s/", model_name, from_model, model_dir.as_posix())
    for label, old_value, new_value in renamed:
        logger.info("    %-28s %s -> %s", label, old_value, new_value)
    if inherited_envs:
        logger.info(
            "    %-28s inherited from %s/state/ (%s)",
            "GCP state bindings",
            src_dir.as_posix(),
            ", ".join(inherited_envs),
        )
    else:
        logger.info(
            "    No state/<env>.yml found in '%s': run `mdk infra up --model %s --env <env>` before `mdk run`.",
            src_dir.as_posix(),
            model_name,
        )
    logger.info(
        "Next: swap slot templates in %s, then run `mdk validate --model %s`.",
        (model_dir / "config" / PIPELINE_CONFIG_BASENAME).as_posix(),
        model_name,
    )
    return model_dir
