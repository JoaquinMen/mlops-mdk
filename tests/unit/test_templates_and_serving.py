"""Unit, ML-hygiene, and security tests for Phase 2 Task 1: serving container + preprocess/train/evaluate slots."""

from __future__ import annotations

import json
import math
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient


def _make_synthetic_shipments(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic tabular shipment DataFrame with timestamps, missingness, and signal."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    # Shuffle row order so preprocess must prove it sorts chronologically!
    perm = rng.permutation(n)
    timestamps = timestamps[perm]

    distance = rng.uniform(50.0, 2000.0, size=n)
    weight = rng.uniform(1.0, 80.0, size=n)
    weather = rng.beta(2.0, 5.0, size=n)
    hub_util = rng.uniform(0.35, 0.95, size=n)
    carrier = rng.choice(["GROUND", "EXPRESS", "FREIGHT"], size=n)
    origin = rng.choice(["MIDWEST", "SOUTH", "WEST", "NORTHEAST"], size=n)
    dest = rng.choice(["MIDWEST", "SOUTH", "WEST", "NORTHEAST"], size=n)

    logit = (
        -3.2
        + 0.0018 * distance
        + 5.2 * weather
        + 4.5 * (hub_util - 0.5)
        + np.where(carrier == "GROUND", 1.1, -0.6)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    is_delayed = (rng.uniform(0.0, 1.0, size=n) < probs).astype(int)

    df = pd.DataFrame(
        {
            "shipment_id": [f"SHP-{i:05d}" for i in range(n)],
            "dispatch_timestamp": timestamps,
            "distance_miles": distance,
            "package_weight_lbs": weight,
            "weather_severity_index": weather,
            "hub_utilization_pct": hub_util,
            "carrier_tier": carrier,
            "origin_region": origin,
            "destination_region": dest,
            "is_delayed": is_delayed,
        }
    )
    # Inject realistic missingness to verify SimpleImputer handling without leakage
    df.loc[df.index[:5], "package_weight_lbs"] = np.nan
    df.loc[df.index[5:9], "carrier_tier"] = None
    return df


def _make_fake_kfp_artifact(path: pathlib.Path) -> SimpleNamespace:
    metrics_logged: dict[str, float] = {}

    def log_metric(k: str, v: float) -> None:
        metrics_logged[k] = float(v)

    def log_confusion_matrix(categories, matrix) -> None:
        metrics_logged["cm_logged"] = 1.0

    return SimpleNamespace(
        path=str(path),
        uri=str(path),
        metadata=metrics_logged,
        log_metric=log_metric,
        log_confusion_matrix=log_confusion_matrix,
    )


def _write_demo_configs(tmp_path: pathlib.Path) -> tuple[str, str, str]:
    gcp_cfg_path = tmp_path / "dev.yml"
    pipe_cfg_path = tmp_path / "pipeline_config.yml"
    gen_cfg_path = tmp_path / "config.yml"

    gcp_cfg_path.write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-data",
                "pipeline_staging_dir": "gs://fedex-mlops-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "shipment-delay-exp",
                "deployment_environment": "dev",
                "bq_dataset_id": "ml_dataset",
            }
        )
    )
    pipe_cfg_path.write_text(yaml.safe_dump({"lite": True, "components": {}}))
    gen_cfg_path.write_text(
        yaml.safe_dump(
            {
                "general": {
                    "model_name": "shipment-delay-predictor",
                    "model_inference_reference": "champion",
                },
                "preprocessing": {
                    "source_bq_table": "fedex-mlops.ml_dataset.shipment_delays_train",
                    "baseline_bq_table": "fedex-mlops.ml_dataset.shipment_delays_baseline",
                    "timestamp_column": "dispatch_timestamp",
                    "id_columns": ["shipment_id"],
                    "target_column": "is_delayed",
                    "numeric_features": [
                        "distance_miles",
                        "package_weight_lbs",
                        "weather_severity_index",
                        "hub_utilization_pct",
                    ],
                    "categorical_features": [
                        "carrier_tier",
                        "origin_region",
                        "destination_region",
                    ],
                    "train_split": 0.70,
                    "val_split": 0.15,
                    "test_split": 0.15,
                },
                "training": {
                    "model_filename": "model.joblib",
                    "hyperparameters": {
                        "n_estimators": 40,
                        "max_depth": 3,
                        "learning_rate": 0.1,
                        "random_state": 42,
                    },
                },
                "evaluation": {
                    "primary_metric": "roc_auc",
                    "higher_is_better": True,
                    "min_threshold": 0.55,
                    "min_improvement_delta": 0.0,
                },
            }
        )
    )
    return str(gcp_cfg_path), str(pipe_cfg_path), str(gen_cfg_path)


def test_preprocess_chronological_split_train_pipeline_and_serving_app(tmp_path, monkeypatch):
    """Verifies chronological split, zero-skew Pipeline training, and hardened FastAPI serving."""
    gcp_cfg, pipe_cfg, gen_cfg = _write_demo_configs(tmp_path)
    raw_df = _make_synthetic_shipments(n=300, seed=7)

    from templates.preprocessing.bq_tabular.component import preprocess
    from templates.training.xgboost_sklearn.component import train

    train_art = _make_fake_kfp_artifact(tmp_path / "train.parquet")
    val_art = _make_fake_kfp_artifact(tmp_path / "val.parquet")
    test_art = _make_fake_kfp_artifact(tmp_path / "test.parquet")
    baseline_uri_file = tmp_path / "baseline_uri.txt"

    mock_bq_client = MagicMock()
    mock_bq_client.query.return_value.to_dataframe.return_value = raw_df

    with patch("google.cloud.bigquery.Client", return_value=mock_bq_client):
        preprocess.python_func(
            gcp_config_filename=gcp_cfg,
            pipeline_config_filename=pipe_cfg,
            general_config_filename=gen_cfg,
            train_dataset=train_art,
            val_dataset=val_art,
            test_dataset=test_art,
            baseline_dataset_uri=str(baseline_uri_file),
        )

    assert baseline_uri_file.read_text().strip() == "bq://fedex-mlops.ml_dataset.shipment_delays_baseline"
    train_df = pd.read_parquet(train_art.path)
    val_df = pd.read_parquet(val_art.path)
    test_df = pd.read_parquet(test_art.path)

    assert len(train_df) == 210
    assert len(val_df) == 45
    assert len(test_df) == 45
    # Strict chronological ordering check (zero future data leakage into train)
    assert train_df["dispatch_timestamp"].max() <= val_df["dispatch_timestamp"].min()
    assert val_df["dispatch_timestamp"].max() <= test_df["dispatch_timestamp"].min()

    # Step 2: Run train slot component
    model_dir = tmp_path / "trained_model_dir"
    model_art = _make_fake_kfp_artifact(model_dir)
    train_metrics_art = _make_fake_kfp_artifact(tmp_path / "train_metrics.json")

    train.python_func(
        gcp_config_filename=gcp_cfg,
        pipeline_config_filename=pipe_cfg,
        general_config_filename=gen_cfg,
        train_dataset=train_art,
        val_dataset=val_art,
        trained_model=model_art,
        train_metrics=train_metrics_art,
    )

    saved_joblib = model_dir / "model.joblib"
    assert saved_joblib.is_file()
    assert "val_roc_auc" in train_metrics_art.metadata

    # Step 3: Load saved model.joblib into tabular-serving FastAPI container and verify predictions & security
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(saved_joblib))
    from templates.images.serving.app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"
        # Verify mandatory security headers
        assert health_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert health_resp.headers["X-Frame-Options"] == "DENY"
        assert health_resp.headers["Cache-Control"] == "no-store"

        pred_resp = client.post(
            "/predict",
            json={
                "instances": [
                    {
                        "distance_miles": 850.0,
                        "package_weight_lbs": 24.0,
                        "weather_severity_index": 0.75,
                        "hub_utilization_pct": 0.88,
                        "carrier_tier": "GROUND",
                        "origin_region": "MIDWEST",
                        "destination_region": "NORTHEAST",
                    },
                    {
                        # Unseen category + missing optional value handling
                        "distance_miles": 120.0,
                        "package_weight_lbs": None,
                        "weather_severity_index": 0.05,
                        "hub_utilization_pct": 0.40,
                        "carrier_tier": "DRONE_FUTURE_TIER",
                        "origin_region": "WEST",
                        "destination_region": "WEST",
                    },
                ]
            },
        )
        assert pred_resp.status_code == 200
        preds = pred_resp.json()["predictions"]
        assert len(preds) == 2
        assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in preds)

        # Reject extra unexpected top-level keys (extra="forbid")
        bad_extra = client.post("/predict", json={"instances": [{"distance_miles": 10.0}], "evil": 1})
        assert bad_extra.status_code == 422

        # Reject empty instances list
        bad_empty = client.post("/predict", json={"instances": []})
        assert bad_empty.status_code == 422

        # Reject empty dict instance
        bad_row = client.post("/predict", json={"instances": [{}]})
        assert bad_row.status_code == 422

    # Verify AIP_STORAGE_URI GCS download path in serving container
    monkeypatch.delenv("LOCAL_MODEL_PATH", raising=False)
    monkeypatch.setenv("AIP_STORAGE_URI", "gs://fedex-mlops-data/models/v1")
    fake_blob = MagicMock()
    fake_blob.exists.return_value = True
    fake_blob.download_to_filename.side_effect = lambda dst: pathlib.Path(dst).write_bytes(
        saved_joblib.read_bytes()
    )
    fake_bucket = MagicMock()
    fake_bucket.blob.return_value = fake_blob
    fake_gcs_client = MagicMock()
    fake_gcs_client.bucket.return_value = fake_bucket

    with patch("templates.images.serving.app.main.storage.Client", return_value=fake_gcs_client):
        gcs_app = create_app()
        with TestClient(gcs_app) as gcs_client:
            assert gcs_client.get("/health").status_code == 200


def test_champion_challenger_blessing_gate_cold_start_promotion_and_regression(tmp_path):
    """Verifies cold-start blessing ('true'), Challenger promotion ('true'), and regression rejection ('false')."""
    gcp_cfg, pipe_cfg, gen_cfg = _write_demo_configs(tmp_path)
    df = _make_synthetic_shipments(n=600, seed=19).sort_values("dispatch_timestamp").reset_index(drop=True)

    train_df = df.iloc[:420]
    val_df = df.iloc[420:510]
    test_df = df.iloc[510:]

    train_art = _make_fake_kfp_artifact(tmp_path / "train.parquet")
    val_art = _make_fake_kfp_artifact(tmp_path / "val.parquet")
    test_art = _make_fake_kfp_artifact(tmp_path / "test.parquet")
    train_df.to_parquet(train_art.path, index=False)
    val_df.to_parquet(val_art.path, index=False)
    test_df.to_parquet(test_art.path, index=False)

    from templates.evaluation.champion_challenger.component import evaluate
    from templates.training.xgboost_sklearn.component import train

    challenger_dir = tmp_path / "challenger_model"
    challenger_art = _make_fake_kfp_artifact(challenger_dir)
    train.python_func(
        gcp_config_filename=gcp_cfg,
        pipeline_config_filename=pipe_cfg,
        general_config_filename=gen_cfg,
        train_dataset=train_art,
        val_dataset=val_art,
        trained_model=challenger_art,
        train_metrics=_make_fake_kfp_artifact(tmp_path / "tm.json"),
    )

    # 1. Cold start (no existing Champion in Vertex AI Model Registry -> ValueError from registry lookup)
    blessed_file = tmp_path / "is_blessed_cold.txt"
    scalar_art = _make_fake_kfp_artifact(tmp_path / "scalars_cold.json")
    cls_art = _make_fake_kfp_artifact(tmp_path / "cls_cold.json")

    with patch(
        "mdk.model.registry.get_model_uri_for_inference",
        side_effect=ValueError("No Vertex AI Model found"),
    ):
        evaluate.python_func(
            gcp_config_filename=gcp_cfg,
            pipeline_config_filename=pipe_cfg,
            general_config_filename=gen_cfg,
            trained_model=challenger_art,
            test_dataset=test_art,
            scalar_metrics=scalar_art,
            classification_metrics=cls_art,
            is_blessed=str(blessed_file),
        )
    assert blessed_file.read_text() == "true"

    # 2. Regression rejection: create a weak/corrupted Challenger (inverted labels) vs strong Champion
    corrupted_train = train_df.copy()
    corrupted_train["is_delayed"] = 1 - corrupted_train["is_delayed"]
    corrupted_train_art = _make_fake_kfp_artifact(tmp_path / "corrupted_train.parquet")
    corrupted_train.to_parquet(corrupted_train_art.path, index=False)

    weak_challenger_dir = tmp_path / "weak_challenger"
    weak_challenger_art = _make_fake_kfp_artifact(weak_challenger_dir)
    train.python_func(
        gcp_config_filename=gcp_cfg,
        pipeline_config_filename=pipe_cfg,
        general_config_filename=gen_cfg,
        train_dataset=corrupted_train_art,
        val_dataset=val_art,
        trained_model=weak_challenger_art,
        train_metrics=_make_fake_kfp_artifact(tmp_path / "tm_weak.json"),
    )

    def fake_download(gcs_uri: str, dest: str):
        # Copy the strong model as the reigning Champion!
        pathlib.Path(dest).write_bytes((challenger_dir / "model.joblib").read_bytes())

    blessed_reject_file = tmp_path / "is_blessed_reject.txt"
    with (
        patch(
            "mdk.model.registry.get_model_uri_for_inference",
            return_value="gs://fedex-mlops-data/champion/v1",
        ),
        patch("mdk.util.storage.download", side_effect=fake_download),
    ):
        evaluate.python_func(
            gcp_config_filename=gcp_cfg,
            pipeline_config_filename=pipe_cfg,
            general_config_filename=gen_cfg,
            trained_model=weak_challenger_art,
            test_dataset=test_art,
            scalar_metrics=_make_fake_kfp_artifact(tmp_path / "scalars_rej.json"),
            classification_metrics=_make_fake_kfp_artifact(tmp_path / "cls_rej.json"),
            is_blessed=str(blessed_reject_file),
        )

    # KFP v2 OutputPath(bool) MUST receive lowercase "false" so Live Endpoint is protected!
    assert blessed_reject_file.read_text() == "false"

    # 3. Challenger beats weaker Champion -> blessed == "true"
    def fake_download_weak_champ(gcs_uri: str, dest: str):
        pathlib.Path(dest).write_bytes((weak_challenger_dir / "model.joblib").read_bytes())

    blessed_promote_file = tmp_path / "is_blessed_promote.txt"
    with (
        patch(
            "mdk.model.registry.get_model_uri_for_inference",
            return_value="gs://fedex-mlops-data/champion/v0",
        ),
        patch("mdk.util.storage.download", side_effect=fake_download_weak_champ),
    ):
        evaluate.python_func(
            gcp_config_filename=gcp_cfg,
            pipeline_config_filename=pipe_cfg,
            general_config_filename=gen_cfg,
            trained_model=challenger_art,
            test_dataset=test_art,
            scalar_metrics=_make_fake_kfp_artifact(tmp_path / "scalars_prom.json"),
            classification_metrics=_make_fake_kfp_artifact(tmp_path / "cls_prom.json"),
            is_blessed=str(blessed_promote_file),
        )
    assert blessed_promote_file.read_text() == "true"
    _ = json, joblib

    # 4. Also verify Random Forest composable train slot (templates/training/random_forest_sklearn/component.py)
    #    tolerates XGBoost-only hyperparameters inherited via `mdk init <new> --from <xgboost_model>`.
    from templates.training.random_forest_sklearn.component import train as rf_train

    rf_dir = tmp_path / "rf_model_dir"
    rf_art = _make_fake_kfp_artifact(rf_dir)
    rf_metrics = _make_fake_kfp_artifact(tmp_path / "rf_metrics.json")
    rf_gen_cfg = tmp_path / "rf_config.yml"
    rf_cfg_data = yaml.safe_load(pathlib.Path(gen_cfg).read_text())
    rf_cfg_data["training"]["hyperparameters"] = {
        "n_estimators": 20,
        "max_depth": 4,
        "random_state": 42,
        "learning_rate": 0.1,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
    }
    rf_gen_cfg.write_text(yaml.safe_dump(rf_cfg_data))
    rf_train.python_func(
        gcp_config_filename=gcp_cfg,
        pipeline_config_filename=pipe_cfg,
        general_config_filename=str(rf_gen_cfg),
        train_dataset=train_art,
        val_dataset=val_art,
        trained_model=rf_art,
        train_metrics=rf_metrics,
    )
    assert (rf_dir / "model.joblib").is_file()
    assert "val_roc_auc" in rf_metrics.metadata
    rf_estimator = joblib.load(rf_dir / "model.joblib").named_steps["estimator"]
    assert rf_estimator.n_estimators == 20
    assert rf_estimator.max_depth == 4

    # 5. Also verify KNN composable train slot (templates/training/knn_sklearn/component.py)
    #    tolerates tree/boosting hyperparameters and clamps n_neighbors cleanly.
    from templates.training.knn_sklearn.component import train as knn_train

    knn_dir = tmp_path / "knn_model_dir"
    knn_art = _make_fake_kfp_artifact(knn_dir)
    knn_metrics = _make_fake_kfp_artifact(tmp_path / "knn_metrics.json")
    knn_gen_cfg = tmp_path / "knn_config.yml"
    knn_cfg_data = yaml.safe_load(pathlib.Path(gen_cfg).read_text())
    knn_cfg_data["training"]["hyperparameters"] = {
        "n_neighbors": 9,
        "weights": "distance",
        "metric": "minkowski",
        "p": 2,
        "learning_rate": 0.08,
        "n_estimators": 150,
    }
    knn_gen_cfg.write_text(yaml.safe_dump(knn_cfg_data))
    knn_train.python_func(
        gcp_config_filename=gcp_cfg,
        pipeline_config_filename=pipe_cfg,
        general_config_filename=str(knn_gen_cfg),
        train_dataset=train_art,
        val_dataset=val_art,
        trained_model=knn_art,
        train_metrics=knn_metrics,
    )
    assert (knn_dir / "model.joblib").is_file()
    assert "val_roc_auc" in knn_metrics.metadata
    knn_estimator = joblib.load(knn_dir / "model.joblib").named_steps["estimator"]
    assert knn_estimator.n_neighbors == 9
    assert knn_estimator.weights == "distance"


class _PredictOnlyModel:
    """Minimal module-level estimator without `feature_names_in_` or `predict_proba`."""

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df["feat_num_a"].to_numpy(dtype=float)


def test_serving_container_supports_5000_instances_and_dynamic_key_projection(tmp_path, monkeypatch):
    """Verifies max_length=5000, dynamic model.feature_names_in_ projection for arbitrary keys, 422 on missing features, and WEB_CONCURRENCY."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    train_df = pd.DataFrame(
        {
            "feat_num_a": [1.0, 2.0, -1.5, -2.0, 0.5, -0.5],
            "feat_cat_b": ["A", "B", "A", "B", "A", "B"],
        }
    )
    y = np.array([1, 1, 0, 0, 1, 0])
    clf = Pipeline(
        steps=[
            (
                "prep",
                ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), ["feat_num_a"]),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), ["feat_cat_b"]),
                    ]
                ),
            ),
            ("est", LogisticRegression()),
        ]
    )
    clf.fit(train_df, y)

    model_dir = tmp_path / "domain_agnostic_model"
    model_dir.mkdir()
    joblib.dump(clf, model_dir / "model.joblib")
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(model_dir))

    from templates.images.serving.app.main import create_app

    with TestClient(create_app()) as client:
        # 1. 1,500 instances (>1000 old cap, <=5000 new cap) with arbitrary domain primary keys & timestamps
        batch_rows = [
            {
                "customer_uuid": f"CUST-{i:06d}",
                "composite_tenant_key": "TENANT-EAST",
                "event_timestamp": "2026-11-12T22:00:00Z",
                "feat_num_a": 1.25 if i % 2 == 0 else -0.75,
                "feat_cat_b": "A" if i % 2 == 0 else "B",
            }
            for i in range(1500)
        ]
        ok_resp = client.post("/predict", json={"instances": batch_rows})
        assert ok_resp.status_code == 200
        preds = ok_resp.json()["predictions"]
        assert len(preds) == 1500

        # 2. >5,000 instances rejected with 422
        too_many_resp = client.post(
            "/predict",
            json={"instances": [{"feat_num_a": 0.1, "feat_cat_b": "A"}] * 5001},
        )
        assert too_many_resp.status_code == 422

        # 3. Missing required model feature rejected with 422 naming the missing feature
        missing_feat_resp = client.post(
            "/predict",
            json={"instances": [{"customer_uuid": "CUST-1", "feat_cat_b": "A"}]},
        )
        assert missing_feat_resp.status_code == 422
        assert "feat_num_a" in missing_feat_resp.text

    # 4. Verify feature_columns.json fallback + non-proba .predict() path + non-finite float rejection + 503 unloaded
    fallback_dir = tmp_path / "fallback_model"
    fallback_dir.mkdir()
    joblib.dump(_PredictOnlyModel(), fallback_dir / "model.joblib")
    (fallback_dir / "feature_columns.json").write_text(
        json.dumps(["feat_num_a"]), encoding="utf-8"
    )
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(fallback_dir))
    with TestClient(create_app()) as fb_client:
        fb_resp = fb_client.post(
            "/predict",
            json={"instances": [{"arbitrary_pk": 999, "feat_num_a": 0.8}]},
        )
        assert fb_resp.status_code == 200
        assert fb_resp.json()["predictions"] == [0.8]

    # Direct Pydantic validator guard against non-finite float values
    import pytest as _pytest

    from templates.images.serving.app.main import PredictRequest, _download_model_from_gcs

    with _pytest.raises(ValueError, match="Non-finite float"):
        PredictRequest(instances=[{"feat_num_a": float("nan")}])

    # Unloaded model returns 503 on both /health and /predict
    monkeypatch.delenv("LOCAL_MODEL_PATH", raising=False)
    monkeypatch.delenv("AIP_STORAGE_URI", raising=False)
    with TestClient(create_app()) as empty_client:
        assert empty_client.get("/health").status_code == 503
        assert (
            empty_client.post("/predict", json={"instances": [{"feat_num_a": 1.0}]}).status_code
            == 503
        )

    # Local file & directory fallbacks + FileNotFoundError in _download_model_from_gcs
    assert _download_model_from_gcs(str(fallback_dir), tmp_path / "dl") == (
        fallback_dir / "model.joblib"
    )
    assert _download_model_from_gcs(str(fallback_dir / "model.joblib"), tmp_path / "dl2") == (
        fallback_dir / "model.joblib"
    )
    with _pytest.raises(FileNotFoundError):
        _download_model_from_gcs(str(tmp_path / "nonexistent_dir"), tmp_path / "dl3")

    # 5. Verify Dockerfile enables multi-worker uvicorn via WEB_CONCURRENCY
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    dockerfile_text = (repo_root / "templates" / "images" / "serving" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "--workers ${WEB_CONCURRENCY:-2}" in dockerfile_text



