"""Composable `train` slot module: zero-skew `ColumnTransformer + KNeighborsClassifier` Scikit-Learn Pipeline."""

import logging
import pathlib
from typing import Any

import joblib
import pandas as pd
from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import mdk.config
import mdk.util.framework

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "train")
)
def train(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    train_dataset: Input[Dataset],
    val_dataset: Input[Dataset],
    trained_model: Output[Model],
    train_metrics: Output[Metrics],
):
    """Fits preprocessing transformers and KNeighborsClassifier strictly on `train_dataset`."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )

    prep_cfg = general_cfg["preprocessing"]
    train_cfg = general_cfg.get("training", {})

    target_col = prep_cfg["target_column"]
    numeric_cols = list(prep_cfg["numeric_features"])
    categorical_cols = list(prep_cfg["categorical_features"])
    feature_cols = numeric_cols + categorical_cols

    train_df = pd.read_parquet(train_dataset.path)
    val_df = pd.read_parquet(val_dataset.path)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(int)
    X_val = val_df[feature_cols]
    y_val = val_df[target_col].astype(int)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    hyperparams: dict[str, Any] = {
        "n_neighbors": 15,
        "weights": "distance",
        "metric": "minkowski",
        "p": 2,
        "n_jobs": -1,
    }
    hyperparams.update(train_cfg.get("hyperparameters", {}))

    # Drop hyperparameters KNeighborsClassifier does not accept (e.g. tree/boosting keys inherited
    # via `mdk init <new> --from <existing_model>`) instead of failing the Vertex AI training step.
    supported_params = set(KNeighborsClassifier().get_params())
    ignored_params = sorted(set(hyperparams) - supported_params)
    if ignored_params:
        logger.warning(
            "Ignoring hyperparameters not supported by KNeighborsClassifier: %s", ignored_params
        )
    hyperparams = {k: v for k, v in hyperparams.items() if k in supported_params}

    if "n_neighbors" in hyperparams and len(X_train) > 0:
        requested_k = int(hyperparams["n_neighbors"])
        if requested_k > len(X_train):
            logger.warning(
                "Clamping n_neighbors from %d to %d to match training row count.",
                requested_k,
                len(X_train),
            )
            hyperparams["n_neighbors"] = len(X_train)

    model_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("estimator", KNeighborsClassifier(**hyperparams)),
        ]
    )

    # Fit strictly on chronological train split (zero validation/test leakage)
    model_pipeline.fit(X_train, y_train)

    train_probs = model_pipeline.predict_proba(X_train)[:, 1]
    val_probs = model_pipeline.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)

    metrics = {
        "train_roc_auc": float(roc_auc_score(y_train, train_probs)),
        "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
        "val_f1": float(f1_score(y_val, val_preds, zero_division=0)),
        "val_precision": float(precision_score(y_val, val_preds, zero_division=0)),
        "val_recall": float(recall_score(y_val, val_preds, zero_division=0)),
    }
    for name, value in metrics.items():
        train_metrics.log_metric(name, round(value, 6))

    model_filename = train_cfg.get("model_filename", "model.joblib")
    out_dir = pathlib.Path(trained_model.path)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_file = out_dir / model_filename
    joblib.dump(model_pipeline, artifact_file)

    logger.info(
        "Saved unified preprocessing+KNN pipeline to %s | val_roc_auc=%.4f",
        artifact_file,
        metrics["val_roc_auc"],
    )
