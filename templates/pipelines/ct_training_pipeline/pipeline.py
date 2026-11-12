"""Composable Continuous Training & Model Registry Promotion KFP v2 Pipeline (`ct_training_pipeline`).

Executes `preprocess -> train -> evaluate -> dsl.If(is_blessed == True) [register]` without provisioning
an online Vertex AI Endpoint or invoking drift monitoring before batch predictions exist.
"""

import logging
import os
import pathlib

from kfp import dsl

import mdk.util.framework

logger = logging.getLogger(__name__)

SLOT_CONTRACTS: dict[str, set[str]] = {
    "preprocess": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "train_dataset",
        "val_dataset",
        "test_dataset",
        "baseline_dataset_uri",
    },
    "train": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "train_dataset",
        "val_dataset",
        "trained_model",
        "train_metrics",
    },
    "evaluate": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "trained_model",
        "test_dataset",
        "scalar_metrics",
        "classification_metrics",
        "is_blessed",
    },
    "register": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "trained_model",
        "scalar_metrics",
        "registered_model",
    },
}


@dsl.pipeline(
    name="mdk-ct-training-pipeline",
    description=(
        "Agnostic 4-slot training & governance pipeline: Preprocess -> Train -> "
        "Champion/Challenger Gate -> Conditional Endpoint-Free @champion Registration."
    ),
)
def pipeline(
    environment: str = "dev",
):
    """Compiles the decoupled training, evaluation, and Model Registry promotion graph."""
    active_model_env = os.environ.get(mdk.util.framework.ACTIVE_MODEL_ENV_VAR)
    if active_model_env:
        active_model_dir = pathlib.Path(active_model_env)
    else:
        models = mdk.util.framework.discover_models()
        if not models:
            raise RuntimeError(
                "MDK_ACTIVE_MODEL_DIR is unset and no models exist under models/."
            )
        active_model_dir = next(iter(models.values()))

    paths = mdk.util.framework.ModelPaths(model_dir=active_model_dir)
    gcp_config_filename = paths.get_gcp_config(environment)
    general_config_filename = paths.get_general_config()
    pipeline_config_filename = paths.get_pipeline_config()

    preprocess_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "preprocess"
    )
    train_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "train"
    )
    evaluate_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "evaluate"
    )
    register_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "register"
    )

    preprocess_task = preprocess_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
    )

    train_task = train_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
        train_dataset=preprocess_task.outputs["train_dataset"],
        val_dataset=preprocess_task.outputs["val_dataset"],
    ).after(preprocess_task)

    evaluate_task = evaluate_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
        trained_model=train_task.outputs["trained_model"],
        test_dataset=preprocess_task.outputs["test_dataset"],
    ).after(train_task)

    with dsl.If(
        evaluate_task.outputs["is_blessed"] == True,  # noqa: E712 - KFP DSL requires == True
        name="register-blessed-challenger",
    ):
        register_task = register_op(
            gcp_config_filename=gcp_config_filename,
            pipeline_config_filename=pipeline_config_filename,
            general_config_filename=general_config_filename,
            pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
            trained_model=train_task.outputs["trained_model"],
            scalar_metrics=evaluate_task.outputs["scalar_metrics"],
        ).after(evaluate_task)

    for slot_name, task_obj in (
        ("preprocess", preprocess_task),
        ("train", train_task),
        ("evaluate", evaluate_task),
        ("register", register_task),
    ):
        mdk.util.framework.apply_resource_settings_to_task(
            task_object=task_obj,
            pipeline_config_filename=pipeline_config_filename,
            component_name=slot_name,
        )
