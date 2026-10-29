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

"""Core MDK framework helpers for config-only models/ and composable templates/."""

from __future__ import annotations

import ast
import logging
import os
import pathlib
import re
from dataclasses import dataclass
from typing import Union

import kfp.components
import kfp.dsl.yaml_component

import mdk.config

logger = logging.getLogger(__name__)

AR_REPO_URL_PLACEHOLDER = "AR_REPO_URL_PLACEHOLDER"
PIPELINE_CONFIG_BASENAME = "pipeline_config.yml"
ACTIVE_MODEL_ENV_VAR = "MDK_ACTIVE_MODEL_DIR"
# Lowercase snake_case model folder names under `models/` (also blocks path traversal like `../x`).
MODEL_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{1,62}$")

# Catalog conventions: each pipeline template lives in `templates/pipelines/<template>/`, declares the
# slots it needs in a literal `SLOT_CONTRACTS` dict, and may ship a `scaffold/` with default model config.
PIPELINE_TEMPLATES_DIR = pathlib.Path("templates") / "pipelines"
SCAFFOLD_DIRNAME = "scaffold"
SLOT_CONTRACTS_SYMBOL = "SLOT_CONTRACTS"
# Images flagged `component_image: true` in `pipeline_config.yml` can run MDK slot components.
COMPONENT_IMAGE_FLAG = "component_image"
UNRESOLVED_IMAGE_ARTIFACT = "unresolved-component-image:latest"


def get_repo_root() -> pathlib.Path:
    """Returns the active repository root (preferring cwd when it contains models/ or infra/)."""
    cwd = pathlib.Path.cwd()
    if (cwd / "models").is_dir() or (cwd / "infra").is_dir() or (cwd / "templates").is_dir():
        return cwd
    return pathlib.Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ModelPaths:
    """Centralizes path resolution for config-only `models/<model_name>/` instances."""

    model_dir: pathlib.Path

    def __post_init__(self) -> None:
        normalized = pathlib.Path(self.model_dir)
        if ".." in normalized.parts:
            raise ValueError(
                f"Unsafe path traversal detected in model_dir: {self.model_dir}"
            )
        object.__setattr__(self, "model_dir", normalized)

    @property
    def config_dir(self) -> pathlib.Path:
        return self.model_dir / "config"

    @property
    def state_dir(self) -> pathlib.Path:
        return self.model_dir / "state"

    @property
    def build_dir(self) -> pathlib.Path:
        return self.model_dir / ".build"

    @property
    def components_build_dir(self) -> pathlib.Path:
        return self.build_dir / "components"

    @property
    def pipelines_build_dir(self) -> pathlib.Path:
        return self.build_dir / "pipelines"

    def get_gcp_config(self, environment: str) -> str:
        return (self.state_dir / f"{environment}.yml").as_posix()

    def get_general_config(self) -> str:
        return (self.config_dir / "config.yml").as_posix()

    def get_pipeline_config(self) -> str:
        return (self.config_dir / PIPELINE_CONFIG_BASENAME).as_posix()

    def get_compiled_component_path(self, slot_name: str) -> pathlib.Path:
        return self.components_build_dir / f"{slot_name}.yml"

    def get_compiled_pipeline_path(self, pipeline_name: str) -> pathlib.Path:
        return self.pipelines_build_dir / f"{pipeline_name}.yml"


@dataclass(frozen=True)
class PipelinePaths:
    """Legacy-compatible path resolver supporting both `models/<name>` and `model_products/`."""

    base: pathlib.Path

    @property
    def _model_root(self) -> pathlib.Path:
        env_model = os.environ.get(ACTIVE_MODEL_ENV_VAR)
        if env_model:
            return pathlib.Path(env_model)
        return self.base.parent.parent.parent

    @property
    def config_dir(self) -> pathlib.Path:
        return self._model_root / "config"

    @property
    def state_dir(self) -> pathlib.Path:
        return self._model_root / "state"

    def get_gcp_config(self, environment: str) -> str:
        return (self.state_dir / f"{environment}.yml").as_posix()

    def get_general_config(self) -> str:
        return (self.config_dir / "config.yml").as_posix()

    def get_pipeline_config(self) -> str:
        return (self.config_dir / PIPELINE_CONFIG_BASENAME).as_posix()


def _resolve_active_pipeline_config_path(component_filename: str) -> pathlib.Path:
    """Determines which `pipeline_config.yml` applies when importing a shared template component."""
    active_model_dir = os.environ.get(ACTIVE_MODEL_ENV_VAR)
    if active_model_dir:
        candidate = (
            pathlib.Path(active_model_dir) / "config" / PIPELINE_CONFIG_BASENAME
        )
        if candidate.is_file():
            return candidate

    legacy = (
        pathlib.Path(component_filename).parent.parent.parent
        / "config"
        / PIPELINE_CONFIG_BASENAME
    )
    if legacy.is_file():
        return legacy

    # Fallback during standalone unit-test import when no active model is set yet:
    models_root = pathlib.Path("models")
    if models_root.is_dir():
        for model_dir in sorted(models_root.iterdir()):
            cfg = model_dir / "config" / PIPELINE_CONFIG_BASENAME
            if cfg.is_file():
                return cfg
    return legacy


def get_component_image_artifacts(pipeline_config: dict) -> list[str]:
    """Returns the artifacts of images flagged `component_image: true` (able to run MDK slot components)."""
    images = pipeline_config.get("images") or {}
    return [
        str(entry["artifact"])
        for entry in images.values()
        if isinstance(entry, dict) and entry.get(COMPONENT_IMAGE_FLAG) and entry.get("artifact")
    ]


def declares_component_images(pipeline_config: dict) -> bool:
    """True when any image entry sets `component_image` (explicit mode); configs predating the flag set none."""
    images = pipeline_config.get("images") or {}
    return any(isinstance(entry, dict) and COMPONENT_IMAGE_FLAG in entry for entry in images.values())


def image_keys_for_artifact(pipeline_config: dict, artifact: str) -> list[str]:
    """Returns the `images:` keys whose `artifact` equals `artifact` (used for actionable error messages)."""
    images = pipeline_config.get("images") or {}
    return [
        str(key)
        for key, entry in images.items()
        if isinstance(entry, dict) and entry.get("artifact") == artifact
    ]


def getTargetImage(
    component_filename: str,
    component_name: str,
) -> str:
    """Returns the placeholder Artifact Registry image URI for a slot component.

    Never raises: KFP also evaluates this inside running containers when it imports the component module.
    """
    pipeline_config_filename = _resolve_active_pipeline_config_path(component_filename)
    if not pipeline_config_filename.is_file():
        return f"{AR_REPO_URL_PLACEHOLDER}/{UNRESOLVED_IMAGE_ARTIFACT}"

    pipeline_config = mdk.config.readYAMLConfig(pipeline_config_filename)
    component_config = pipeline_config.get("components", {}).get(component_name, {})
    component_images = get_component_image_artifacts(pipeline_config)
    default_artifact = component_images[0] if component_images else UNRESOLVED_IMAGE_ARTIFACT

    if "container_specs" in component_config:
        image_artifact = default_artifact
    else:
        image_artifact = component_config.get("image_artifact", default_artifact)

    return f"{AR_REPO_URL_PLACEHOLDER}/{image_artifact}"


def get_resource_value_from_config(
    pipeline_config_filename: str,
    resource_type: str,
    componentName: str,
) -> Union[str, int, dict, None]:
    """Reads CPU, memory, node selector, or accelerator settings for a slot component."""
    pipeline_config = mdk.config.readYAMLConfig(pipeline_config_filename)
    component_config = pipeline_config.get("components", {}).get(componentName, {})

    if resource_type == "cpu":
        val = component_config.get("cpu")
        return str(val) if val is not None else None
    if resource_type == "mem":
        mem_value = component_config.get("mem")
        if isinstance(mem_value, (int, float)):
            return f"{int(mem_value)}G"
        if isinstance(mem_value, str):
            if any(unit in mem_value for unit in ["G", "M", "K"]):
                return mem_value
            try:
                float(mem_value)
                return f"{mem_value}G"
            except ValueError:
                return mem_value
        return None
    if resource_type in ("selector_constraint", "accelerator_type"):
        return component_config.get(resource_type)
    if resource_type == "accelerator_limit":
        accel_limit = component_config.get("accelerator_limit")
        if accel_limit is not None:
            try:
                return int(accel_limit)
            except (ValueError, TypeError):
                logger.warning(
                    "Invalid accelerator_limit '%s' for '%s'; ignoring.",
                    accel_limit,
                    componentName,
                )
        return None
    return None


def apply_resource_settings_to_task(
    task_object,
    pipeline_config_filename: str,
    component_name: str,
):
    """Applies Lite Mode env, active model dir env, CPU/Memory, and accelerator settings to a KFP task."""
    normalized_name = component_name.replace("-", "_")
    pipeline_config = mdk.config.readYAMLConfig(pipeline_config_filename)

    if pipeline_config.get("lite", True):
        task_object.set_env_variable("MDK_LITE_MODE", "True")

    model_dir = pathlib.Path(pipeline_config_filename).parent.parent
    task_object.set_env_variable(ACTIVE_MODEL_ENV_VAR, model_dir.as_posix())

    cpu_limit = get_resource_value_from_config(
        pipeline_config_filename, "cpu", normalized_name
    )
    if cpu_limit is not None:
        task_object.set_cpu_limit(str(cpu_limit))

    mem_limit = get_resource_value_from_config(
        pipeline_config_filename, "mem", normalized_name
    )
    if mem_limit is not None:
        task_object.set_memory_limit(str(mem_limit))

    selector_constraint = get_resource_value_from_config(
        pipeline_config_filename, "selector_constraint", normalized_name
    )
    if selector_constraint is not None:
        if isinstance(selector_constraint, dict):
            for key, value in selector_constraint.items():
                task_object.add_node_selector_constraint(key, value)
        else:
            task_object.add_node_selector_constraint(str(selector_constraint))

    accelerator_type = get_resource_value_from_config(
        pipeline_config_filename, "accelerator_type", normalized_name
    )
    if accelerator_type is not None:
        task_object.set_accelerator_type(str(accelerator_type))

    accelerator_limit = get_resource_value_from_config(
        pipeline_config_filename, "accelerator_limit", normalized_name
    )
    if isinstance(accelerator_limit, int):
        task_object.set_accelerator_limit(accelerator_limit)

    return task_object


def loadComponentSpec(
    pipeline_config_filename: str,
    componentName: str,
) -> kfp.dsl.yaml_component.YamlComponent:
    """Loads the compiled KFP v2 component spec from `models/<model>/.build/components/<slot>.yml`."""
    cfg_path = pathlib.Path(pipeline_config_filename)
    model_paths = ModelPaths(model_dir=cfg_path.parent.parent)
    isolated_spec = model_paths.get_compiled_component_path(componentName)
    if isolated_spec.is_file():
        return kfp.components.load_component_from_file(str(isolated_spec))

    pipeline_config = mdk.config.readYAMLConfig(pipeline_config_filename)
    module_path = pipeline_config["components"][componentName]["module_path"]
    spec_filename = module_path.removesuffix(".py") + ".yml"
    return kfp.components.load_component_from_file(spec_filename)


def discover_models(models_root: pathlib.Path | None = None) -> dict[str, pathlib.Path]:
    """Discovers all config-only model directories under `models/`."""
    root = models_root or pathlib.Path("models")
    discovered: dict[str, pathlib.Path] = {}
    if not root.is_dir():
        return discovered
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            if (entry / "config" / PIPELINE_CONFIG_BASENAME).is_file():
                discovered[entry.name] = entry
    return discovered


def discover_pipeline_scaffolds(
    pipelines_root: pathlib.Path | None = None,
) -> dict[str, pathlib.Path]:
    """Maps pipeline template names to the `scaffold/` (default model config) they ship."""
    root = pipelines_root or PIPELINE_TEMPLATES_DIR
    discovered: dict[str, pathlib.Path] = {}
    if not root.is_dir():
        return discovered
    for entry in sorted(root.iterdir()):
        scaffold_dir = entry / SCAFFOLD_DIRNAME
        if entry.is_dir() and (scaffold_dir / PIPELINE_CONFIG_BASENAME).is_file():
            discovered[entry.name] = scaffold_dir
    return discovered


def read_pipeline_slot_contracts(module_path: pathlib.Path | str) -> dict[str, set[str]] | None:
    """Statically reads the literal `SLOT_CONTRACTS` dict declared by a pipeline template module.

    The module is parsed with `ast` instead of imported: importing a KFP pipeline module traces its
    `@dsl.pipeline` DAG, which needs compiled slot components. Returns None when no contract is declared.
    """
    path = pathlib.Path(module_path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == SLOT_CONTRACTS_SYMBOL
            for target in node.targets
        ):
            value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == SLOT_CONTRACTS_SYMBOL
        ):
            value = node.value
        if value is None:
            continue
        try:
            raw = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError) as exc:
            raise ValueError(
                f"{path}: {SLOT_CONTRACTS_SYMBOL} must be a literal dict mapping slot names to parameter names."
            ) from exc
        if not isinstance(raw, dict) or not all(
            isinstance(slot, str)
            and isinstance(params, (set, frozenset, list, tuple))
            and all(isinstance(param, str) for param in params)
            for slot, params in raw.items()
        ):
            raise ValueError(
                f"{path}: {SLOT_CONTRACTS_SYMBOL} must map slot names to collections of parameter names."
            )
        return {slot: set(params) for slot, params in raw.items()}
    return None


def resolve_model_and_pipeline(
    target: str | None = None,
    pipeline_override: str | None = None,
) -> tuple[pathlib.Path, str]:
    """Resolves a CLI target (either model directory name or pipeline key) to `(model_dir, pipeline_name)`."""
    models = discover_models()
    if not models:
        raise RuntimeError(
            "No configured models found under 'models/<model_name>/config/pipeline_config.yml'."
        )

    if target is None:
        if len(models) == 1:
            only_model_dir = next(iter(models.values()))
            pipe_cfg = mdk.config.readYAMLConfig(
                only_model_dir / "config" / PIPELINE_CONFIG_BASENAME
            )
            pipelines = list(pipe_cfg.get("pipelines", {}).keys())
            if not pipelines:
                raise RuntimeError(f"No pipelines defined in {only_model_dir}")
            chosen = pipeline_override or pipelines[0]
            return only_model_dir, chosen
        raise RuntimeError(
            f"Multiple models exist ({list(models.keys())}); specify a model or pipeline name."
        )

    # Direct match on model folder name (e.g. `mdk run <model_name>`)
    if target in models:
        model_dir = models[target]
        pipe_cfg = mdk.config.readYAMLConfig(
            model_dir / "config" / PIPELINE_CONFIG_BASENAME
        )
        pipelines = list(pipe_cfg.get("pipelines", {}).keys())
        if not pipelines:
            raise RuntimeError(f"No pipelines configured for model '{target}'.")
        chosen = pipeline_override or pipelines[0]
        if chosen not in pipe_cfg["pipelines"]:
            raise RuntimeError(
                f"Pipeline '{chosen}' not found in {model_dir / 'config' / PIPELINE_CONFIG_BASENAME}."
            )
        return model_dir, chosen

    # Match on pipeline key across models (e.g. `mdk run <pipeline_key>`)
    for model_dir in models.values():
        pipe_cfg = mdk.config.readYAMLConfig(
            model_dir / "config" / PIPELINE_CONFIG_BASENAME
        )
        if target in pipe_cfg.get("pipelines", {}):
            return model_dir, target

    raise RuntimeError(
        f"Unable to find model or pipeline '{target}'. Available models: {list(models.keys())}"
    )


def get_pipeline_mapping() -> dict[str, pathlib.Path]:
    """Maps every configured pipeline key across `models/*` to its owning `model_dir`."""
    mapping: dict[str, pathlib.Path] = {}
    for model_name, model_dir in discover_models().items():
        pipe_cfg = mdk.config.readYAMLConfig(
            model_dir / "config" / PIPELINE_CONFIG_BASENAME
        )
        for pipeline_name in pipe_cfg.get("pipelines", {}):
            if pipeline_name in mapping:
                raise RuntimeError(
                    f"Duplicate pipeline key '{pipeline_name}' across '{mapping[pipeline_name]}' and '{model_dir}'."
                )
            mapping[pipeline_name] = model_dir
    return mapping


def getPipelineSpecFilename(
    pipeline_name: str,
    config_filename: str | None = None,
) -> str:
    """Returns the compiled pipeline YAML spec path for `pipeline_name`."""
    if config_filename:
        cfg_path = pathlib.Path(config_filename)
        model_paths = ModelPaths(model_dir=cfg_path.parent.parent)
        return model_paths.get_compiled_pipeline_path(pipeline_name).as_posix()

    model_dir, resolved_pipeline = resolve_model_and_pipeline(pipeline_name)
    return ModelPaths(model_dir=model_dir).get_compiled_pipeline_path(resolved_pipeline).as_posix()
