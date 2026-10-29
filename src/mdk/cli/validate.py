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

"""Validate config-only `models/<name>/` instances against the slot contracts owned by `templates/`.

Each pipeline template declares the slots it needs (and their I/O parameters) in a literal
`SLOT_CONTRACTS` dict inside its pipeline module. `mdk validate` enforces the union of the contracts of
every pipeline bound in a model's `pipeline_config.yml`, so new pipeline shapes need zero changes here.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import pathlib
import sys
from typing import Any

import mdk.config
import mdk.util.framework
from mdk.config.shared_models import ModelReferenceConfig

logger = logging.getLogger(__name__)


def _load_python_symbol(module_path: pathlib.Path, symbol_name: str) -> Any:
    """Dynamically loads a Python module from disk (without caching stale bytecode) and extracts `symbol_name`."""
    if not module_path.is_file():
        raise FileNotFoundError(f"Template module not found: '{module_path}'")

    unique_name = f"_mdk_validate_{'_'.join(module_path.with_suffix('').parts)}_{module_path.stat().st_mtime_ns}"
    spec = importlib.util.spec_from_file_location(unique_name, module_path)
    if not spec or not spec.loader:
        raise ValueError(f"Cannot load module specification from '{module_path}'")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(unique_name, None)

    if not hasattr(module, symbol_name):
        raise ValueError(
            f"Module '{module_path}' does not export expected function '{symbol_name}'."
        )
    return getattr(module, symbol_name)


def _collect_slot_contracts(
    pipelines: dict[str, Any],
) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """Unions the `SLOT_CONTRACTS` declared by every pipeline template bound to a model."""
    contracts: dict[str, set[str]] = {}
    owners: dict[str, list[str]] = {}
    for pipe_name, pipe_entry in pipelines.items():
        pipe_path = pathlib.Path(pipe_entry["module_path"])
        if not pipe_path.is_file():
            raise FileNotFoundError(f"Pipeline module not found: '{pipe_path}'")
        declared = mdk.util.framework.read_pipeline_slot_contracts(pipe_path)
        if declared is None:
            logger.warning(
                "Pipeline '%s' (%s) declares no %s; only checking that its components load and compile.",
                pipe_name,
                pipe_path.as_posix(),
                mdk.util.framework.SLOT_CONTRACTS_SYMBOL,
            )
            continue
        for slot_name, params in declared.items():
            contracts.setdefault(slot_name, set()).update(params)
            owners.setdefault(slot_name, []).append(pipe_path.as_posix())
    return contracts, owners


def validate_model(model_name: str) -> dict[str, Any]:
    """Validates a single model's YAML configs, config-only purity, Dockerfiles, and Slot I/O contracts."""
    models = mdk.util.framework.discover_models()
    if model_name not in models:
        raise ValueError(
            f"Model '{model_name}' not found under 'models/'. Discovered: {list(models.keys())}"
        )

    model_dir = models[model_name]
    paths = mdk.util.framework.ModelPaths(model_dir=model_dir)

    # 1. Enforce config-only model folder invariant (zero Python files inside models/<name>/)
    py_files = [
        p.as_posix()
        for p in model_dir.rglob("*.py")
        if ".build" not in p.parts
    ]
    if py_files:
        raise ValueError(
            f"Config-only violation in '{model_dir}': unexpected Python files found: {py_files}"
        )

    # 2. Validate config.yml & pipeline_config.yml structure
    general_cfg_path = pathlib.Path(paths.get_general_config())
    if not general_cfg_path.is_file():
        raise FileNotFoundError(f"Missing general config file: {general_cfg_path}")
    raw_general = mdk.config.readYAMLConfig(general_cfg_path)
    if "general" not in raw_general:
        raise ValueError(f"'{general_cfg_path}' must contain a top-level 'general' block.")
    ModelReferenceConfig(**raw_general["general"])

    pipeline_cfg_path = pathlib.Path(paths.get_pipeline_config())
    pipeline_cfg = mdk.config.readYAMLConfig(pipeline_cfg_path)

    # 3. Validate declared container image build directories
    images = pipeline_cfg.get("images", {})
    if not images:
        raise ValueError(f"'{pipeline_cfg_path}' must declare at least one image in 'images'.")
    for img_key, img_entry in images.items():
        build_dir = pathlib.Path(img_entry["build_config_dir"])
        dockerfile = build_dir / "Dockerfile"
        if not dockerfile.is_file():
            raise FileNotFoundError(
                f"Image '{img_key}' references missing Dockerfile at '{dockerfile}'."
            )

    # 4. Validate pipeline entrypoints and collect the slot contracts owned by their templates
    pipelines = pipeline_cfg.get("pipelines", {})
    if not pipelines:
        raise ValueError(f"'{pipeline_cfg_path}' must declare at least one pipeline in 'pipelines'.")
    slot_contracts, contract_owners = _collect_slot_contracts(pipelines)

    previous_active_model = os.environ.get(mdk.util.framework.ACTIVE_MODEL_ENV_VAR)
    os.environ[mdk.util.framework.ACTIVE_MODEL_ENV_VAR] = model_dir.as_posix()
    validated_slots: list[str] = []
    try:
        components = pipeline_cfg.get("components", {})

        # 5a. Slots required by the bound pipeline templates must be bound and honor their I/O contracts
        for slot_name, required_params in slot_contracts.items():
            owners = ", ".join(contract_owners[slot_name])
            if slot_name not in components:
                raise ValueError(
                    f"Model '{model_name}' is missing required slot '{slot_name}' "
                    f"(declared by {owners}) in {pipeline_cfg_path}."
                )
            comp_entry = components[slot_name]
            comp_path = pathlib.Path(comp_entry["module_path"])
            comp_fn_name = comp_entry["function"]

            kfp_obj = _load_python_symbol(comp_path, comp_fn_name)
            underlying_fn = getattr(kfp_obj, "python_func", kfp_obj)
            actual_params = set(inspect.signature(underlying_fn).parameters.keys())
            missing_params = sorted(required_params - actual_params)
            if missing_params:
                raise ValueError(
                    f"Slot '{slot_name}' ({comp_path}::{comp_fn_name}) violates the Slot I/O contract "
                    f"declared by {owners}. Missing required parameter(s): {missing_params}"
                )
            validated_slots.append(slot_name)

        # 5b. Every other configured component must at least load and export its function
        for slot_name, comp_entry in components.items():
            if slot_name in slot_contracts:
                continue
            _load_python_symbol(pathlib.Path(comp_entry["module_path"]), comp_entry["function"])
            validated_slots.append(slot_name)

        # 6. Compile components + pipeline DAG into models/<name>/.build/ to verify KFP v2 graph wiring
        from mdk.pipeline_tools.compile_pipeline import compile_model_pipeline

        for pipe_name in pipelines:
            compile_model_pipeline(
                model_dir=model_dir,
                pipeline_name=pipe_name,
                ar_repo="us-central1-docker.pkg.dev/validation-project/ml-pipelines-repo",
            )
    finally:
        if previous_active_model is None:
            os.environ.pop(mdk.util.framework.ACTIVE_MODEL_ENV_VAR, None)
        else:
            os.environ[mdk.util.framework.ACTIVE_MODEL_ENV_VAR] = previous_active_model

    return {
        "valid": True,
        "model": model_name,
        "model_dir": model_dir.as_posix(),
        "pipelines": list(pipelines.keys()),
        "validated_slots": validated_slots,
    }


def validate(*, model: str | None = None, **_kwargs) -> list[dict[str, Any]]:
    """CLI handler for `mdk validate [--model <name>]`."""
    if model:
        targets = [model]
    else:
        targets = list(mdk.util.framework.discover_models().keys())
        if not targets:
            raise RuntimeError("No models found under 'models/'.")

    reports: list[dict[str, Any]] = []
    for target_model in targets:
        report = validate_model(target_model)
        reports.append(report)
        logger.info(
            "✓ Validated model '%s' | pipelines=%s | slots=%s",
            report["model"],
            report["pipelines"],
            report["validated_slots"],
        )
    return reports
