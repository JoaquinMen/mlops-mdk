"""Composable `evaluate` slot module: Champion vs. Challenger governance gate on held-out test set."""

import logging
import os
import pathlib
import tempfile
from typing import Optional

import joblib
import pandas as pd
from kfp import dsl
from kfp.dsl import (
    ClassificationMetrics,
    Dataset,
    Input,
    Metrics,
    Model,
    Output,
    OutputPath,
)
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import mdk.config
import mdk.model.registry
import mdk.util.framework
import mdk.util.storage

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "evaluate")
)
def evaluate(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    trained_model: Input[Model],
    test_dataset: Input[Dataset],
    scalar_metrics: Output[Metrics],
    classification_metrics: Output[ClassificationMetrics],
    is_blessed: OutputPath(bool),
):
    """Scores Challenger vs. reigning Vertex AI `champion` on `test_dataset` and emits lowercase boolean."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )

    prep_cfg = general_cfg["preprocessing"]
    train_cfg = general_cfg.get("training", {})
    eval_cfg = general_cfg.get("evaluation", {})
    general_block = general_cfg["general"]

    target_col = prep_cfg["target_column"]
    feature_cols = list(prep_cfg["numeric_features"]) + list(prep_cfg["categorical_features"])
    model_filename = train_cfg.get("model_filename", "model.joblib")

    test_df = pd.read_parquet(test_dataset.path)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(int)

    # Load Challenger model artifact
    local_challenger_path = pathlib.Path(trained_model.path) / model_filename
    if local_challenger_path.is_file():
        challenger_model = joblib.load(local_challenger_path)
    else:
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_challenger = tmp.name
        try:
            mdk.util.storage.download(
                f"{trained_model.uri.rstrip('/')}/{model_filename}", tmp_challenger
            )
            challenger_model = joblib.load(tmp_challenger)
        finally:
            if os.path.exists(tmp_challenger):
                os.remove(tmp_challenger)

    challenger_probs = challenger_model.predict_proba(X_test)[:, 1]
    challenger_preds = (challenger_probs >= 0.5).astype(int)

    challenger_metrics = {
        "roc_auc": float(roc_auc_score(y_test, challenger_probs)),
        "f1": float(f1_score(y_test, challenger_preds, zero_division=0)),
        "precision": float(precision_score(y_test, challenger_preds, zero_division=0)),
        "recall": float(recall_score(y_test, challenger_preds, zero_division=0)),
    }
    for m_name, m_val in challenger_metrics.items():
        scalar_metrics.log_metric(m_name, round(m_val, 6))

    cm = confusion_matrix(y_test, challenger_preds, labels=[0, 1])
    classification_metrics.log_confusion_matrix(["on_time", "delayed"], cm.tolist())

    primary_metric = eval_cfg.get("primary_metric", "roc_auc")
    higher_is_better = bool(eval_cfg.get("higher_is_better", True))
    min_threshold = float(eval_cfg.get("min_threshold", 0.65))
    min_delta = float(eval_cfg.get("min_improvement_delta", 0.0))

    challenger_score = challenger_metrics[primary_metric]
    passes_floor = (
        challenger_score >= min_threshold
        if higher_is_better
        else challenger_score <= min_threshold
    )

    # Attempt to load reigning Champion from Vertex AI Model Registry (`champion` alias)
    champion_score: Optional[float] = None
    model_ref_data = {
        "model_name": general_block["model_name"],
        "model_inference_reference": general_block.get(
            "model_inference_reference", "champion"
        ),
        "deployment_environment": gcp_cfg.deployment_environment,
    }
    try:
        champion_uri = mdk.model.registry.get_model_uri_for_inference(
            model_reference_config_data=model_ref_data,
            gcp_project_id=gcp_cfg.project_id,
            gcp_region=gcp_cfg.region,
            expanded_model_registry_endpoint=gcp_cfg.expanded_model_registry_endpoint,
        )
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp_champ:
            tmp_champ_path = tmp_champ.name
        try:
            mdk.util.storage.download(
                f"{champion_uri.rstrip('/')}/{model_filename}", tmp_champ_path
            )
            champion_model = joblib.load(tmp_champ_path)
            champion_probs = champion_model.predict_proba(X_test)[:, 1]
            champion_preds = (champion_probs >= 0.5).astype(int)
            champion_metrics = {
                "roc_auc": float(roc_auc_score(y_test, champion_probs)),
                "f1": float(f1_score(y_test, champion_preds, zero_division=0)),
                "precision": float(
                    precision_score(y_test, champion_preds, zero_division=0)
                ),
                "recall": float(recall_score(y_test, champion_preds, zero_division=0)),
            }
            champion_score = champion_metrics[primary_metric]
            scalar_metrics.log_metric(
                f"champion_{primary_metric}", round(champion_score, 6)
            )
        finally:
            if os.path.exists(tmp_champ_path):
                os.remove(tmp_champ_path)
    except Exception as exc:
        logger.info(
            "No existing Champion resolved (%s); evaluating Cold-Start threshold gate.",
            exc,
        )

    if champion_score is None:
        blessed = passes_floor
    else:
        beats_champion = (
            (challenger_score >= champion_score + min_delta)
            if higher_is_better
            else (challenger_score <= champion_score - min_delta)
        )
        blessed = passes_floor and beats_champion

    scalar_metrics.log_metric("is_blessed", 1.0 if blessed else 0.0)

    # Propagate GOV-01 & GOV-02 Feature Store lineage metadata from test_dataset into scalar_metrics
    test_meta = dict(getattr(test_dataset, "metadata", {}) or {})
    lineage_keys = (
        "feature_group_id",
        "source_bq_uri",
        "feature_contract_sha256",
        "point_in_time_correct",
        "dataplex_lineage_enabled",
    )
    feature_lineage = {k: test_meta[k] for k in lineage_keys if k in test_meta}
    if isinstance(getattr(scalar_metrics, "metadata", None), dict):
        scalar_metrics.metadata.update(feature_lineage)

    # Optional GOV-03 Challenger staging in Vertex AI Model Registry (`challenger` alias, is_default_version=False)
    if bool(eval_cfg.get("stage_challenger_in_registry", False)):
        try:
            from mdk.model.registry.models import RegistryAppConfig

            stage_cfg = RegistryAppConfig.from_yaml_files(
                gcp_config_path=gcp_config_filename,
                general_config_path=general_config_filename,
            )
            serving_img = (
                stage_cfg.metadata.vertex_mr.serving_container_image_uri
                or "tabular-serving:latest"
            )
            if "/" not in serving_img:
                stage_cfg.metadata.vertex_mr.serving_container_image_uri = (
                    f"{stage_cfg.gcp.artifact_registry_repo.rstrip('/')}/{serving_img}"
                )
            stage_cfg.metadata.vertex_mr.model_version_aliases = ["challenger"]
            stage_cfg.metadata.vertex_mr.is_default_version = False
            staged_res = mdk.model.registry.upload_model(
                config=stage_cfg,
                artifact_folder_uri=trained_model.uri,
                performance_metrics_summary=challenger_metrics,
            )
            if isinstance(getattr(scalar_metrics, "metadata", None), dict):
                scalar_metrics.metadata["staged_challenger_resource_name"] = staged_res
        except Exception as stage_err:
            logger.warning("Optional Challenger staging skipped: %s", stage_err)

    # KFP v2 OutputPath(bool) strictly requires lowercase "true" or "false"
    out_flag = pathlib.Path(is_blessed)
    out_flag.parent.mkdir(parents=True, exist_ok=True)
    out_flag.write_text("true" if blessed else "false", encoding="utf-8")

    logger.info(
        "Champion/Challenger decision: blessed=%s | challenger_%s=%.4f | champion_%s=%s | floor=%.4f",
        blessed,
        primary_metric,
        challenger_score,
        primary_metric,
        f"{champion_score:.4f}" if champion_score is not None else "N/A (cold-start)",
        min_threshold,
    )
