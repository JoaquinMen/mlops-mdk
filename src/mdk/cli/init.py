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

"""Create config-only model instances under `models/<model_name>/` from catalog-owned defaults.

`src/mdk/` never hardcodes template module paths, pipeline keys, image names, or naming suffixes.
A new model is either copied from the `scaffold/` shipped by a pipeline template
(`templates/pipelines/<template>/scaffold/`) or cloned from an existing model (`--from`).
"""

from __future__ import annotations

import logging
import pathlib
import re
import shutil
import string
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
    pipeline: str | None = None,
    **_kwargs,
) -> pathlib.Path:
    """Creates `models/<model_name>/` from a pipeline template scaffold or by cloning `from_model`.

    Args:
        model_name: Lowercase snake_case folder name for the new model.
        overwrite: Replace config files when `models/<model_name>/config/` already exists.
        from_model: Existing model to clone (configs + GCP state, with model-scoped names re-rooted).
        pipeline: Pipeline template whose `scaffold/` to copy (optional when only one template ships one).
    """
    if not MODEL_SLUG_RE.match(model_name):
        raise ValueError(
            f"Invalid model_name '{model_name}'. Expected lowercase snake_case matching {MODEL_SLUG_RE.pattern}."
        )
    if from_model is not None and pipeline is not None:
        raise ValueError("Use either --from <existing_model> or --pipeline <pipeline_template>, not both.")

    model_dir = pathlib.Path("models") / model_name

    if from_model is not None:
        src_dir = _resolve_source_model(from_model, model_name)
        _ensure_target_is_free(model_dir, overwrite)
        return _clone_from_existing_model(
            model_name=model_name,
            from_model=from_model,
            src_dir=src_dir,
            model_dir=model_dir,
        )

    template_name, scaffold_dir = _resolve_scaffold(pipeline)
    _ensure_target_is_free(model_dir, overwrite)
    return _init_from_scaffold(
        model_name=model_name,
        template_name=template_name,
        scaffold_dir=scaffold_dir,
        model_dir=model_dir,
    )


def _ensure_target_is_free(model_dir: pathlib.Path, overwrite: bool) -> None:
    config_dir = model_dir / "config"
    if config_dir.exists() and any(config_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Model directory '{model_dir}' already exists. Pass --overwrite to replace."
        )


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


def _resolve_scaffold(pipeline: str | None) -> tuple[str, pathlib.Path]:
    """Picks the pipeline template scaffold to copy (explicit `--pipeline`, or the only one available)."""
    scaffolds = mdk.util.framework.discover_pipeline_scaffolds()
    location = (
        f"{mdk.util.framework.PIPELINE_TEMPLATES_DIR.as_posix()}/<template>/"
        f"{mdk.util.framework.SCAFFOLD_DIRNAME}/{PIPELINE_CONFIG_BASENAME}"
    )
    if pipeline is not None:
        if pipeline not in scaffolds:
            raise ValueError(
                f"Pipeline template '{pipeline}' not found (expected {location.replace('<template>', pipeline)}). "
                f"Templates with a scaffold: {sorted(scaffolds)}"
            )
        return pipeline, scaffolds[pipeline]
    if len(scaffolds) == 1:
        return next(iter(scaffolds.items()))
    if not scaffolds:
        raise ValueError(
            f"No pipeline template ships a scaffold ({location}). Clone an existing model with "
            "`mdk init <model_name> --from <existing_model>`, or add a scaffold/ next to your pipeline template."
        )
    raise ValueError(
        f"Several pipeline templates ship a scaffold ({sorted(scaffolds)}); choose one with --pipeline <template>."
    )


def _init_from_scaffold(
    *,
    model_name: str,
    template_name: str,
    scaffold_dir: pathlib.Path,
    model_dir: pathlib.Path,
) -> pathlib.Path:
    """Copies a pipeline template's scaffold into `models/<model_name>/config/`, filling its placeholders.

    Scaffolds may use `${model_name}` and `${model_name_kebab}`; everything else (including runtime
    placeholders such as `{project_id}` and comments) is copied verbatim.
    """
    substitutions = {"model_name": model_name, "model_name_kebab": model_name.replace("_", "-")}
    config_dir = model_dir / "config"

    rendered: list[tuple[pathlib.Path, str]] = []
    for src in sorted(p for p in scaffold_dir.rglob("*") if p.is_file()):
        rel = src.relative_to(scaffold_dir)
        if src.suffix in {".py", ".pyc"} or any(part.startswith((".", "__")) for part in rel.parts):
            continue  # models/<name>/ stays config-only
        text = string.Template(src.read_text(encoding="utf-8")).safe_substitute(substitutions)
        if src.suffix in {".yml", ".yaml"}:
            try:
                yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ValueError(
                    f"Scaffold '{src}' is not valid YAML after placeholder substitution: {exc}"
                ) from exc
        rendered.append((config_dir / rel, text))

    for dst, text in rendered:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
    (model_dir / "state").mkdir(parents=True, exist_ok=True)

    logger.info(
        "✓ Initialized '%s' from the '%s' pipeline scaffold at %s/",
        model_name,
        template_name,
        model_dir.as_posix(),
    )
    for dst, _ in rendered:
        logger.info("    %s", dst.as_posix())
    logger.info(
        "Next: replace the TODO values in %s/, then run `mdk validate --model %s`.",
        config_dir.as_posix(),
        model_name,
    )
    logger.info(
        "GCP state: run `mdk infra up --model %s --env <env>`, or clone an existing model with "
        "`mdk init %s --from <existing_model> --overwrite`.",
        model_name,
        model_name,
    )
    return model_dir


def _rebase_name(value: str, *, from_model: str, model_name: str, default_sep: str) -> str:
    """Re-roots a model-scoped identifier from the source model's name onto the new model's name.

    The longest token prefix shared with the source model name is replaced and the rest is kept, so
    the client's own naming survives cloning. For example, cloning `fraud_v1` into `fraud_v2`:
    `fraud-v1-endpoint` -> `fraud-v2-endpoint`, `fraud_training` -> `fraud_v2_training`,
    `nightly_retrain` -> `fraud_v2_nightly_retrain`.
    """
    sep = "-" if "-" in value else "_" if "_" in value else default_sep
    value_tokens = value.split(sep)
    shared = 0
    for value_token, source_token in zip(value_tokens, from_model.split("_")):
        if value_token != source_token:
            break
        shared += 1
    return sep.join([model_name.replace("_", sep), *value_tokens[shared:]])


def _rename_key_sub(old_key: str, new_key: str) -> tuple[str, str]:
    """Line-anchored substitution renaming a mapping key (e.g. `  nightly_retrain:` or `  job: "0 * * * *"`)."""
    return rf"^([ \t]*){re.escape(old_key)}:([ \t]*(?:.*)?)$", rf"\g<1>{new_key}:\g<2>"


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
    """Clones `src_dir` configs + GCP state into `model_dir`, re-rooting model-scoped identifiers."""
    renamed: list[tuple[str, str, str]] = []

    def rebase(value: str, default_sep: str) -> str:
        return _rebase_name(value, from_model=from_model, model_name=model_name, default_sep=default_sep)

    # 1. Copy every declarative file under config/ (compiled `.build/` specs are never cloned).
    shutil.copytree(src_dir / "config", model_dir / "config", dirs_exist_ok=True)

    # 2. pipeline_config.yml: re-key pipelines so `get_pipeline_mapping()` stays collision-free.
    pipe_text = (src_dir / "config" / PIPELINE_CONFIG_BASENAME).read_text(encoding="utf-8")
    pipe_cfg: dict[str, Any] = yaml.safe_load(pipe_text) or {}
    src_pipelines: dict[str, Any] = pipe_cfg.get("pipelines") or {}
    key_map = {key: rebase(key, "_") for key in src_pipelines}
    if len(set(key_map.values())) != len(key_map):
        key_map = {key: f"{model_name}_{key}" for key in src_pipelines}
    pipe_cfg["pipelines"] = {key_map[key]: entry for key, entry in src_pipelines.items()}
    pipe_subs = [_rename_key_sub(old, new) for old, new in key_map.items() if old != new]
    (model_dir / "config" / PIPELINE_CONFIG_BASENAME).write_text(
        _patch_yaml_text(pipe_text, pipe_subs, pipe_cfg), encoding="utf-8"
    )
    renamed.extend(("Pipeline key", old, new) for old, new in key_map.items() if old != new)

    # 3. config.yml: re-root the model-scoped identifiers defined by MDK's own config schema.
    gen_src = src_dir / "config" / "config.yml"
    if gen_src.is_file():
        gen_text = gen_src.read_text(encoding="utf-8")
        gen_cfg: dict[str, Any] = yaml.safe_load(gen_text) or {}
        gen_subs: list[tuple[str, str]] = []
        model_scoped_fields = (
            (("general",), "model_name", "Vertex AI Model Registry", "-"),
            (("deployment",), "endpoint_name", "Vertex AI Endpoint", "-"),
            (("model_monitoring",), "model_monitor_display_name", "Model Monitor", "-"),
            (("model_monitoring",), "model_monitor_job_display_name", "Model Monitoring job", "-"),
            (("feature_store",), "feature_group_id", "Vertex AI Feature Group", "_"),
            (("feature_store",), "online_store_name", "Feature Online Store", "_"),
            (("feature_store",), "feature_view_id", "Feature View", "_"),
        )
        for section_path, field, label, default_sep in model_scoped_fields:
            section = _get_section(gen_cfg, *section_path)
            old_value = section.get(field) if section is not None else None
            if section is None or not isinstance(old_value, str) or not old_value:
                continue
            new_value = rebase(old_value, default_sep)
            if new_value != old_value:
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

        schedules = gen_cfg.get("schedules")
        if isinstance(schedules, dict):
            gen_cfg["schedules"] = {
                key_map.get(key, key): value for key, value in schedules.items()
            }
            gen_subs.extend(
                _rename_key_sub(key, key_map[key])
                for key in schedules
                if isinstance(key, str) and key in key_map and key_map[key] != key
            )
            renamed.extend(
                ("Pipeline schedule key", key, key_map[key])
                for key in schedules
                if isinstance(key, str) and key in key_map and key_map[key] != key
            )

        envs_node = gen_cfg.get("environments")
        if isinstance(envs_node, dict):
            for env_cfg in envs_node.values():
                if not isinstance(env_cfg, dict):
                    continue
                env_sched = env_cfg.get("schedules")
                if isinstance(env_sched, dict):
                    env_cfg["schedules"] = {
                        key_map.get(key, key): value
                        for key, value in env_sched.items()
                    }
                    gen_subs.extend(
                        _rename_key_sub(key, key_map[key])
                        for key in env_sched
                        if isinstance(key, str) and key in key_map and key_map[key] != key
                    )

        batch_section = _get_section(gen_cfg, "batch_prediction")
        old_out_uri = batch_section.get("output_uri") if batch_section is not None else None
        if (
            batch_section is not None
            and isinstance(old_out_uri, str)
            and old_out_uri.startswith("bq://")
            and "." in old_out_uri
        ):
            prefix, old_table = old_out_uri.rsplit(".", maxsplit=1)
            new_table = rebase(old_table, "_")
            if new_table != old_table:
                new_out_uri = f"{prefix}.{new_table}"
                batch_section["output_uri"] = new_out_uri
                gen_subs.append(_replace_value_sub("output_uri", old_out_uri, new_out_uri))
                renamed.append(("Batch Output Table", old_out_uri, new_out_uri))

        # Re-root model-scoped BigQuery output tables (e.g., curated or KPI tables)
        bq_table_fields = (
            (("spark_preprocessing",), "curated_bq_table", "Spark Curated Table"),
            (("spark_kpi",), "output_kpi_bq_table", "Spark KPI Table"),
        )
        for section_path, field, label in bq_table_fields:
            section = _get_section(gen_cfg, *section_path)
            old_bq = section.get(field) if section is not None else None
            if section is not None and isinstance(old_bq, str) and "." in old_bq:
                prefix, old_table = old_bq.rsplit(".", maxsplit=1)
                new_table = rebase(old_table, "_")
                if new_table != old_table:
                    new_bq = f"{prefix}.{new_table}"
                    section[field] = new_bq
                    gen_subs.append(_replace_value_sub(field, old_bq, new_bq))
                    renamed.append((label, old_bq, new_bq))

        # Re-root model-scoped GCS export/input paths when they embed the source model slug
        gcs_uri_fields = (
            (("preprocessing",), "export_gcs_uri", "Preprocess Export GCS URI"),
            (("spark_kpi",), "input_gcs_uri", "Spark KPI Input GCS URI"),
        )
        for section_path, field, label in gcs_uri_fields:
            section = _get_section(gen_cfg, *section_path)
            old_uri = section.get(field) if section is not None else None
            if (
                section is not None
                and isinstance(old_uri, str)
                and old_uri.startswith("gs://")
                and f"/{from_model}/" in old_uri
            ):
                new_uri = old_uri.replace(f"/{from_model}/", f"/{model_name}/")
                section[field] = new_uri
                gen_subs.append(_replace_value_sub(field, old_uri, new_uri))
                renamed.append((label, old_uri, new_uri))

        (model_dir / "config" / "config.yml").write_text(
            _patch_yaml_text(gen_text, gen_subs, gen_cfg), encoding="utf-8"
        )

    # 4. state/<env>.yml: inherit shared single-project GCP bindings with a re-rooted Vertex AI Experiment.
    state_dir = model_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    src_state_dir = src_dir / "state"
    inherited_envs: list[str] = []
    state_files = sorted(src_state_dir.glob("*.yml")) if src_state_dir.is_dir() else []
    for state_src in state_files:
        state_text = state_src.read_text(encoding="utf-8")
        state_cfg: dict[str, Any] = yaml.safe_load(state_text) or {}
        environment = state_src.stem
        state_subs: list[tuple[str, str]] = []
        old_experiment = state_cfg.get("experiment_name")
        if isinstance(old_experiment, str) and old_experiment:
            new_experiment = rebase(old_experiment, "-")
            if new_experiment != old_experiment:
                state_cfg["experiment_name"] = new_experiment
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
