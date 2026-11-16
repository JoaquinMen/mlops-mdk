"""Composable `evaluate` slot module: Champion vs. Challenger governance gate on held-out test set."""

import json
import logging
import os
import pathlib
import tempfile
from typing import Any, Optional

import joblib
import numpy as np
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
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

import mdk.config
import mdk.model.registry
import mdk.util.central_metrics
import mdk.util.framework
import mdk.util.storage

logger = logging.getLogger(__name__)


@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "evaluate"))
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
    clipped_probs = np.clip(challenger_probs, 1e-15, 1.0 - 1e-15)

    challenger_metrics = {
        "roc_auc": float(roc_auc_score(y_test, challenger_probs)),
        "au_prc": float(average_precision_score(y_test, challenger_probs)),
        "log_loss": float(log_loss(y_test, clipped_probs, labels=[0, 1])),
        "f1": float(f1_score(y_test, challenger_preds, zero_division=0)),
        "precision": float(precision_score(y_test, challenger_preds, zero_division=0)),
        "recall": float(recall_score(y_test, challenger_preds, zero_division=0)),
    }
    for m_name, m_val in challenger_metrics.items():
        scalar_metrics.log_metric(m_name, round(m_val, 6))

    configured_labels = eval_cfg.get("class_labels")
    if isinstance(configured_labels, list) and len(configured_labels) == 2:
        class_labels = [str(lbl) for lbl in configured_labels]
    else:
        est_classes = getattr(challenger_model, "classes_", None)
        if est_classes is not None and len(est_classes) == 2:
            class_labels = [str(c) for c in est_classes]
        else:
            class_labels = ["0", "1"]

    cm = confusion_matrix(y_test, challenger_preds, labels=[0, 1])
    classification_metrics.log_confusion_matrix(class_labels, cm.tolist())

    y_true_arr = y_test.to_numpy()
    thresholds = [round(float(t), 2) for t in np.linspace(0.0, 0.95, 20)] + [0.99]
    confidence_curve: list[dict[str, Any]] = []
    for thr in thresholds:
        preds_thr = (challenger_probs >= thr).astype(int)
        tp = int(np.sum((preds_thr == 1) & (y_true_arr == 1)))
        fp = int(np.sum((preds_thr == 1) & (y_true_arr == 0)))
        fn = int(np.sum((preds_thr == 0) & (y_true_arr == 1)))
        tn = int(np.sum((preds_thr == 0) & (y_true_arr == 0)))
        prec_thr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_thr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_thr = (
            (2.0 * prec_thr * rec_thr) / (prec_thr + rec_thr) if (prec_thr + rec_thr) > 0 else 0.0
        )
        fpr_thr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        confidence_curve.append(
            {
                "confidenceThreshold": thr,
                "recall": round(rec_thr, 6),
                "precision": round(prec_thr, 6),
                "f1Score": round(f1_thr, 6),
                "falsePositiveRate": round(fpr_thr, 6),
                "truePositiveCount": tp,
                "falsePositiveCount": fp,
                "falseNegativeCount": fn,
                "trueNegativeCount": tn,
            }
        )

    vertex_confusion_matrix: dict[str, Any] = {
        "annotationSpecs": [
            {"id": "0", "displayName": class_labels[0]},
            {"id": "1", "displayName": class_labels[1]},
        ],
        "rows": [[int(v) for v in row] for row in cm.tolist()],
    }

    primary_metric = eval_cfg.get("primary_metric", "roc_auc")
    higher_is_better = bool(eval_cfg.get("higher_is_better", True))
    min_threshold = float(eval_cfg.get("min_threshold", 0.65))
    min_delta = float(eval_cfg.get("min_improvement_delta", 0.0))

    challenger_score = challenger_metrics[primary_metric]
    passes_floor = (
        challenger_score >= min_threshold if higher_is_better else challenger_score <= min_threshold
    )

    # Attempt to load reigning Champion from Vertex AI Model Registry (`champion` alias)
    champion_score: Optional[float] = None
    model_ref_data = {
        "model_name": general_block["model_name"],
        "model_inference_reference": general_block.get("model_inference_reference", "champion"),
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
                "precision": float(precision_score(y_test, champion_preds, zero_division=0)),
                "recall": float(recall_score(y_test, champion_preds, zero_division=0)),
            }
            champion_score = champion_metrics[primary_metric]
            scalar_metrics.log_metric(f"champion_{primary_metric}", round(champion_score, 6))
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

    # One line to the central observability hub: every evaluation, blessed or not.
    mdk.util.central_metrics.emit_central_metric(
        project_id=gcp_cfg.project_id,
        environment=gcp_cfg.deployment_environment,
        model_name=general_block["model_name"],
        event="evaluation",
        is_blessed=blessed,
        primary_metric=primary_metric,
        champion_score=champion_score,
        test_rows=int(len(y_test)),
        **{name: round(value, 6) for name, value in challenger_metrics.items()},
    )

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
        scalar_metrics.metadata["confidence_metrics_json"] = json.dumps(confidence_curve)
        scalar_metrics.metadata["confusion_matrix_json"] = json.dumps(vertex_confusion_matrix)

    if bool(eval_cfg.get("stage_challenger_in_registry", False)):
        try:
            from mdk.model.registry.models import RegistryAppConfig

            stage_cfg = RegistryAppConfig.from_yaml_files(
                gcp_config_path=gcp_config_filename,
                general_config_path=general_config_filename,
            )
            serving_img = (
                stage_cfg.metadata.vertex_mr.serving_container_image_uri or "tabular-serving:latest"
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
            try:
                mdk.model.registry.import_model_evaluation_to_vertex(
                    model_resource_name=staged_res,
                    project_id=stage_cfg.gcp.project_id,
                    region=stage_cfg.gcp.region,
                    metrics=challenger_metrics,
                    display_name="mdk-challenger-evaluation",
                    feature_lineage=feature_lineage,
                    confidence_metrics=confidence_curve,
                    confusion_matrix=vertex_confusion_matrix,
                )
            except Exception as stage_eval_err:
                logger.warning(
                    "Staged Challenger ModelEvaluation import skipped: %s",
                    stage_eval_err,
                    exc_info=True,
                )
            try:
                mdk.model.registry.upload_model_card(
                    artifact_folder_uri=trained_model.uri,
                    model_name=stage_cfg.metadata.vertex_mr.model_name,
                    model_resource_name=staged_res,
                    aliases=["challenger"],
                    metrics=challenger_metrics,
                    feature_lineage=feature_lineage,
                    git_commit=stage_cfg.metadata.expanded_mr.git_commit_hash,
                    git_branch=stage_cfg.metadata.expanded_mr.git_branch,
                )
            except Exception as stage_card_err:
                logger.warning(
                    "Staged Challenger Model Card upload skipped: %s",
                    stage_card_err,
                    exc_info=True,
                )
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
