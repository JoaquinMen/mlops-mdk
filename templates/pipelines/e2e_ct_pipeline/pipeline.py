"""Composable End-to-End Continuous Training Kubeflow v2 Pipeline template (`e2e_ct_pipeline`).

Model instances under `models/<model_name>/` bind their `preprocess`, `train`, `evaluate`, `serve`,
and `monitor` building-block slots via `models/<model_name>/config/pipeline_config.yml`.

This template owns its contract and defaults (`src/mdk/` hardcodes neither):
- `SLOT_CONTRACTS` (below) is enforced offline by `mdk validate` for every model bound to this pipeline.
- `scaffold/` holds the default model config copied by `mdk init <model_name> --pipeline e2e_ct_pipeline`.
"""

import logging
import os
import pathlib

from kfp import dsl

import mdk.util.framework

logger = logging.getLogger(__name__)

# Slot I/O contract owned by this pipeline template. `mdk validate` parses this literal statically
# (without importing the module) and requires every bound slot module to accept these parameters.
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
    "serve": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "trained_model",
        "scalar_metrics",
        "registered_model",
        "serving_target",
    },
    "monitor": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "serving_target",
        "baseline_dataset_uri",
        "monitoring_job",
        "monitoring_schedule",
    },
}


@dsl.pipeline(
    name="mdk-e2e-continuous-training-pipeline",
    description=(
        "Agnostic 5-slot MLOps pipeline: Preprocess -> Train -> Champion/Challenger Gate "
        "-> Conditional Serve & Vertex AI Model Monitoring v2 Drift Setup."
    ),
)
def pipeline(
    environment: str = "dev",
):
    """Compiles the end-to-end ML training, Champion/Challenger promotion, serving, and drift CT graph."""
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
    serve_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "serve"
    )
    monitor_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "monitor"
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
        name="promote-blessed-challenger",
    ):
        serve_task = serve_op(
            gcp_config_filename=gcp_config_filename,
            pipeline_config_filename=pipeline_config_filename,
            general_config_filename=general_config_filename,
            pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
            trained_model=train_task.outputs["trained_model"],
            scalar_metrics=evaluate_task.outputs["scalar_metrics"],
        ).after(evaluate_task)

        monitor_task = monitor_op(
            gcp_config_filename=gcp_config_filename,
            pipeline_config_filename=pipeline_config_filename,
            general_config_filename=general_config_filename,
            serving_target=serve_task.outputs["serving_target"],
            baseline_dataset_uri=preprocess_task.outputs["baseline_dataset_uri"],
        ).after(serve_task)

    for slot_name, task_obj in (
        ("preprocess", preprocess_task),
        ("train", train_task),
        ("evaluate", evaluate_task),
        ("serve", serve_task),
        ("monitor", monitor_task),
    ):
        mdk.util.framework.apply_resource_settings_to_task(
            task_object=task_obj,
            pipeline_config_filename=pipeline_config_filename,
            component_name=slot_name,
        )
