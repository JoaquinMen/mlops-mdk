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

"""Compile slot KFP components and pipelines into per-model `.build/` directories."""

from __future__ import annotations

import argparse
import collections
import importlib.util
import logging
import os
import pathlib
import sys

import kfp
import kfp.compiler
import yaml

import mdk.config
import mdk.util.framework

logger = logging.getLogger(__name__)

ImageName = collections.namedtuple("ImageName", ["base", "hash", "tag"])


def main() -> None:
    """CLI entrypoint for `python -m mdk.pipeline_tools.compile_pipeline`."""
    logging.basicConfig(format="", level=logging.INFO)
    args = _parseCommandLine(sys.argv)
    model_dir, pipeline_name = mdk.util.framework.resolve_model_and_pipeline(
        str(args.model_or_pipeline)
    )
    compile_model_pipeline(
        model_dir=model_dir,
        pipeline_name=pipeline_name,
        ar_repo=args.ar_repo,
        tags=args.tag,
    )


def compile_model_pipeline(
    model_dir: pathlib.Path,
    pipeline_name: str,
    ar_repo: str,
    tags: list[str] | None = None,
) -> pathlib.Path:
    """Compiles all slot components and the target pipeline into `models/<name>/.build/`."""
    resolved_tags = list(tags or [])
    paths = mdk.util.framework.ModelPaths(model_dir=model_dir)
    paths.components_build_dir.mkdir(parents=True, exist_ok=True)
    paths.pipelines_build_dir.mkdir(parents=True, exist_ok=True)

    pipeline_config_path = paths.config_dir / mdk.util.framework.PIPELINE_CONFIG_BASENAME
    pipeline_config = mdk.config.readYAMLConfig(pipeline_config_path)

    previous_active_model = os.environ.get(mdk.util.framework.ACTIVE_MODEL_ENV_VAR)
    os.environ[mdk.util.framework.ACTIVE_MODEL_ENV_VAR] = model_dir.as_posix()
    try:
        compileAllComponents(
            config=pipeline_config,
            ar_repo=ar_repo,
            tags=resolved_tags,
            output_dir=paths.components_build_dir,
            config_label=pipeline_config_path.as_posix(),
        )

        if pipeline_name not in pipeline_config.get("pipelines", {}):
            raise ValueError(
                f"Pipeline '{pipeline_name}' not found in {pipeline_config_path}"
            )
        pipeline_cfg = pipeline_config["pipelines"][pipeline_name]
        pipeline_module_path = pathlib.Path(pipeline_cfg["module_path"])
        pipeline_function_name = pipeline_cfg["function"]
        compiled_pipeline_path = paths.get_compiled_pipeline_path(pipeline_name)

        compileSingleComponent(
            modulePath=pipeline_module_path,
            functionName=pipeline_function_name,
            compiledFilename=compiled_pipeline_path,
        )
    finally:
        if previous_active_model is None:
            os.environ.pop(mdk.util.framework.ACTIVE_MODEL_ENV_VAR, None)
        else:
            os.environ[mdk.util.framework.ACTIVE_MODEL_ENV_VAR] = previous_active_model

    logger.info("Compiled pipeline spec written to %s", compiled_pipeline_path)
    return compiled_pipeline_path


def compilePipeline(
    pipeline_dir: pathlib.Path,
    ar_repo: str,
    tags: list[str] | None = None,
) -> pathlib.Path:
    """Backward-compatible wrapper resolving `pipeline_dir` or model name."""
    model_dir, pipeline_name = mdk.util.framework.resolve_model_and_pipeline(
        pipeline_dir.name if isinstance(pipeline_dir, pathlib.Path) else str(pipeline_dir)
    )
    return compile_model_pipeline(
        model_dir=model_dir,
        pipeline_name=pipeline_name,
        ar_repo=ar_repo,
        tags=tags,
    )


def _infer_legacy_component_images(config: dict, config_label: str) -> set[str]:
    """Configs predating `component_image` flag no image: treat images used by components as component images."""
    flag = mdk.util.framework.COMPONENT_IMAGE_FLAG
    used = {
        str(component["image_artifact"])
        for component in (config.get("components") or {}).values()
        if isinstance(component, dict)
        and component.get("image_artifact")
        and "container_specs" not in component
        and not component.get("is_user_defined", False)
    }
    if used:
        keys = sorted(
            {key for artifact in used for key in mdk.util.framework.image_keys_for_artifact(config, artifact)}
        )
        logger.warning(
            "%s declares no `%s: true` image; treating %s (used by components) as component image(s). "
            "Add `%s: true` under %s to make this explicit.",
            config_label,
            flag,
            sorted(used),
            flag,
            ", ".join(f"images.{key}" for key in keys) or "the matching image entry",
        )
    return used


def compileAllComponents(
    config: dict,
    ar_repo: str,
    tags: list[str],
    output_dir: pathlib.Path | None = None,
    config_label: str = mdk.util.framework.PIPELINE_CONFIG_BASENAME,
) -> None:
    """Compiles every slot component in `pipeline_config.yml` and post-processes container specs."""
    flag = mdk.util.framework.COMPONENT_IMAGE_FLAG
    if mdk.util.framework.declares_component_images(config):
        component_images = set(mdk.util.framework.get_component_image_artifacts(config))
    else:
        component_images = _infer_legacy_component_images(config, config_label)
    for component_name, component_config in config.get("components", {}).items():
        if component_config.get("is_user_defined", False):
            continue
        image_artifact = component_config.get("image_artifact")
        if image_artifact not in component_images and "container_specs" not in component_config:
            keys = mdk.util.framework.image_keys_for_artifact(config, str(image_artifact))
            fix = (
                f"add `{flag}: true` under images.{keys[0]}"
                if keys
                else f"declare '{image_artifact}' under 'images' with `{flag}: true`"
            )
            raise ValueError(
                f"Error in {config_label}: {component_name}: image_artifact '{image_artifact}' is not flagged "
                f"`{flag}: true` (component images: {sorted(component_images) or 'none'}). To fix it, {fix} "
                "if that image can run slot components (kfp under /app/.venv), or give the component "
                "'container_specs'."
            )

        component_module_path = component_config["module_path"]
        if not component_module_path.endswith(".py"):
            raise RuntimeError(
                f"Component '{component_name}' module_path must end in .py; got '{component_module_path}'."
            )
        function_name = component_config["function"]
        if output_dir is not None:
            compiled_path = output_dir / f"{component_name}.yml"
        else:
            compiled_path = pathlib.Path(component_module_path.removesuffix(".py") + ".yml")

        compileSingleComponent(
            pathlib.Path(component_module_path), function_name, compiled_path
        )
        _postprocess(
            str(compiled_path),
            component_module_path,
            function_name,
            ar_repo,
            tags,
        )


def compileSingleComponent(
    modulePath: pathlib.Path,
    functionName: str,
    compiledFilename: pathlib.Path,
) -> None:
    """Dynamically imports a Python module and compiles its KFP component or pipeline function."""
    logger.info("Compiling: %s", compiledFilename)
    path = pathlib.Path(modulePath)
    if not path.is_file():
        raise FileNotFoundError(f"KFP module file not found: {path}")

    unique_module_name = f"_mdk_dynamic_{'_'.join(path.with_suffix('').parts)}"
    module = _importFromPath(unique_module_name, path)

    try:
        function = module.__dict__[functionName]
    except KeyError as e:
        e.add_note(
            f"Module '{modulePath}' does not define function '{functionName}'."
        )
        raise

    compiledFilename.parent.mkdir(parents=True, exist_ok=True)
    kfp.compiler.Compiler().compile(
        pipeline_func=function,
        package_path=str(compiledFilename),
    )


def _importFromPath(
    module_name: str,
    file_path: pathlib.Path,
):
    """Imports a Python source module from an explicit filesystem path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if not spec or not spec.loader:
        raise RuntimeError(f"Unable to load Python module spec from: {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _postprocess(
    componentFilename: str,
    componentModulePath: str,
    functionName: str,
    ar_repo: str,
    images_with_tags: list[str],
) -> None:
    """Rewrites KFP executor command, module path, Artifact Registry URL, and @sha256 digest."""
    with open(componentFilename, "r", encoding="utf-8") as fin:
        spec = yaml.safe_load(fin)

    executor_label = f"exec-{functionName.replace('_', '-')}"
    container = spec["deploymentSpec"]["executors"][executor_label]["container"]

    args = container["args"]
    args.append("--component_module_path")
    args.append(componentModulePath)

    command = container["command"]
    if command[0] == "python3":
        command[0] = "/app/.venv/bin/python"
    elif command[0] == "sh" and any("kfp.dsl.executor_main" in str(part) for part in command):
        # KFP base_image lightweight mode wraps executor_main in sh -c; component images
        # (`component_image: true`) pre-install kfp under /app/.venv, so invoke executor_main directly.
        container["command"] = ["/app/.venv/bin/python", "-m", "kfp.dsl.executor_main"]
    else:
        raise RuntimeError(
            f"{componentFilename}: Unexpected KFP container command: {command}"
        )

    placeholder = mdk.util.framework.AR_REPO_URL_PLACEHOLDER
    container["image"] = container["image"].replace(placeholder, ar_repo)

    old_image_str = container["image"]
    old_image_name = _parseImageName(old_image_str)
    for new_image_str in images_with_tags:
        new_image_name = _parseImageName(new_image_str)
        if new_image_name.base == old_image_name.base:
            container["image"] = new_image_str

    with open(componentFilename, "w", encoding="utf-8") as fout:
        fout.write(yaml.safe_dump(spec, sort_keys=False))


def _parseImageName(image_str: str) -> ImageName:
    """Parses `IMAGE`, `IMAGE:TAG`, or `IMAGE@sha256:HASH` into `(base, hash, tag)`."""
    parts = image_str.split(":")
    if len(parts) > 2:
        raise RuntimeError(
            f"Expected IMAGE_NAME, IMAGE_NAME:TAG, or IMAGE_NAME@sha256:HASH; got: {image_str}"
        )

    name, digest_hash, tag = None, None, None
    if parts[0].endswith("@sha256"):
        if len(parts) == 1:
            raise RuntimeError(f"Missing digest hash after @sha256 in: {image_str}")
        name = parts[0].removesuffix("@sha256")
        digest_hash = parts[1]
    else:
        name = parts[0]
        if len(parts) == 2:
            tag = parts[1]
    return ImageName(name, digest_hash, tag)


def _parseCommandLine(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=pathlib.Path(__file__).name, description=__doc__
    )
    parser.add_argument(
        "model_or_pipeline",
        help="Model folder name under models/ or pipeline key.",
    )
    parser.add_argument(
        "ar_repo",
        metavar="ARTIFACT_REGISTRY_REPOSITORY",
        help="Artifact Registry Docker repository URL.",
    )
    parser.add_argument(
        "--tag",
        "-t",
        action="append",
        default=[],
        help="Optional digest-pinned image override (can be passed multiple times).",
    )
    return parser.parse_args(argv[1:])


if __name__ == "__main__":
    main()
