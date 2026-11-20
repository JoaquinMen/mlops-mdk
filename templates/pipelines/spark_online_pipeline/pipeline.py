"""Composable Spark Curation, Training & Online Endpoint KFP v2 Pipeline (`spark_online_pipeline`).

Executes `spark_preprocess -> preprocess -> train -> evaluate -> dsl.If(is_blessed == True) [serve]`
without enabling Continuous Training or Vertex AI Model Monitoring. Stage 1 runs Dataproc Serverless
curation into BigQuery; Stage 2 preprocess splits chronologically and exports a Spark-compatible GCS
Parquet snapshot for decoupled Stage 3 KPI analysis.
"""

import logging
import os
import pathlib

from kfp import dsl

import mdk.util.framework

logger = logging.getLogger(__name__)

SLOT_CONTRACTS: dict[str, set[str]] = {
    "spark_preprocess": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "curated_bq_table",
        "curation_metrics",
    },
    "preprocess": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "curated_bq_table",
        "train_dataset",
        "val_dataset",
        "test_dataset",
        "exported_dataset_uri",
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
}


@dsl.pipeline(
    name="mdk-spark-online-pipeline",
    description=(
        "Agnostic 5-slot Spark + Online Endpoint pipeline (no monitoring/CT): "
        "Dataproc Serverless Curate -> Preprocess + GCS Parquet Export -> Train -> "
        "Champion/Challenger Gate -> Conditional Online Endpoint Deploy."
    ),
)
def pipeline(
    environment: str = "dev",
):
    """Compiles the Spark curation, training, evaluation, and online endpoint deployment graph."""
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

    spark_preprocess_op = mdk.util.framework.loadComponentSpec(
        pipeline_config_filename, "spark_preprocess"
    )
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

    spark_preprocess_task = spark_preprocess_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
        pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
    )

    preprocess_task = preprocess_op(
        gcp_config_filename=gcp_config_filename,
        pipeline_config_filename=pipeline_config_filename,
        general_config_filename=general_config_filename,
        curated_bq_table=spark_preprocess_task.outputs["curated_bq_table"],
    ).after(spark_preprocess_task)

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
        name="deploy-blessed-challenger",
    ):
        serve_task = serve_op(
            gcp_config_filename=gcp_config_filename,
            pipeline_config_filename=pipeline_config_filename,
            general_config_filename=general_config_filename,
            pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
            trained_model=train_task.outputs["trained_model"],
            scalar_metrics=evaluate_task.outputs["scalar_metrics"],
        ).after(evaluate_task)

    for slot_name, task_obj in (
        ("spark_preprocess", spark_preprocess_task),
        ("preprocess", preprocess_task),
        ("train", train_task),
        ("evaluate", evaluate_task),
        ("serve", serve_task),
    ):
        mdk.util.framework.apply_resource_settings_to_task(
            task_object=task_obj,
            pipeline_config_filename=pipeline_config_filename,
            component_name=slot_name,
        )
