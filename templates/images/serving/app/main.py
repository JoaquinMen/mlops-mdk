"""Custom Vertex AI tabular prediction server supporting named JSON feature dictionaries."""

from __future__ import annotations

import json
import logging
import math
import os
import pathlib
from contextlib import asynccontextmanager
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from google.cloud import storage
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

PrimitiveFeatureValue = float | int | str | bool | None


class PredictRequest(BaseModel):
    """Strict Vertex AI custom-container prediction payload (`{"instances": [{...}]}`)."""

    model_config = ConfigDict(extra="forbid")

    instances: list[dict[str, PrimitiveFeatureValue]] = Field(
        ..., min_length=1, max_length=5000
    )
    parameters: dict[str, Any] | None = Field(default=None)

    @field_validator("instances")
    @classmethod
    def validate_finite_feature_values(
        cls, instances: list[dict[str, PrimitiveFeatureValue]]
    ) -> list[dict[str, PrimitiveFeatureValue]]:
        for idx, row in enumerate(instances):
            if not row:
                raise ValueError(f"Instance at index {idx} cannot be empty.")
            for col, val in row.items():
                if isinstance(val, float) and not math.isfinite(val):
                    raise ValueError(
                        f"Non-finite float value in column '{col}' at instance {idx}."
                    )
        return instances


class PredictResponse(BaseModel):
    """Standard Vertex AI prediction response."""

    predictions: list[float]


def _download_model_from_gcs(storage_uri: str, dest_dir: pathlib.Path) -> pathlib.Path:
    """Downloads `model.joblib` from `AIP_STORAGE_URI` (`gs://<bucket>/<prefix>`)."""
    if not storage_uri.startswith("gs://"):
        local_candidate = pathlib.Path(storage_uri)
        if local_candidate.is_file():
            return local_candidate
        if (local_candidate / "model.joblib").is_file():
            return local_candidate / "model.joblib"
        raise FileNotFoundError(f"Model artifact not found at '{storage_uri}'.")

    without_scheme = storage_uri.removeprefix("gs://")
    bucket_name, _, prefix = without_scheme.partition("/")
    prefix = prefix.rstrip("/")

    project = (
        os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("GCLOUD_PROJECT")
        or os.environ.get("CLOUD_ML_PROJECT_ID")
        or "mdk-serving"
    )
    client = storage.Client(project=project)
    bucket = client.bucket(bucket_name)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / "model.joblib"

    blob_path = f"{prefix}/model.joblib" if prefix else "model.joblib"
    blob = bucket.blob(blob_path)
    if blob.exists():
        blob.download_to_filename(str(target_path))
        fc_blob_path = f"{prefix}/feature_columns.json" if prefix else "feature_columns.json"
        fc_blob = bucket.blob(fc_blob_path)
        if fc_blob.exists():
            fc_blob.download_to_filename(str(dest_dir / "feature_columns.json"))
        return target_path

    # Fallback: locate the first .joblib artifact under prefix
    for candidate_blob in bucket.list_blobs(prefix=prefix):
        if candidate_blob.name.endswith(".joblib"):
            candidate_blob.download_to_filename(str(target_path))
            return target_path

    raise FileNotFoundError(
        f"No 'model.joblib' artifact found under AIP_STORAGE_URI='{storage_uri}'."
    )


def _resolve_expected_features(
    model: Any | None, artifact_dir: pathlib.Path | None
) -> list[str] | None:
    """Resolves expected feature names dynamically without hardcoding domain columns."""
    if model is None:
        return None

    raw_names = getattr(model, "feature_names_in_", None)
    if raw_names is not None and len(raw_names) > 0:
        return [str(col) for col in raw_names]

    steps = getattr(model, "steps", None)
    if steps and len(steps) > 0:
        first_names = getattr(steps[0][1], "feature_names_in_", None)
        if first_names is not None and len(first_names) > 0:
            return [str(col) for col in first_names]

    if artifact_dir is not None:
        fc_path = artifact_dir / "feature_columns.json"
        if fc_path.is_file():
            loaded = json.loads(fc_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                return [str(col) for col in loaded]

    return None


def _load_pipeline_artifact_with_features() -> tuple[Any | None, list[str] | None]:
    """Loads the serialized model pipeline and resolves expected feature column names."""
    local_override = os.environ.get("LOCAL_MODEL_PATH", "").strip()
    if local_override:
        p = pathlib.Path(local_override)
        target = p / "model.joblib" if p.is_dir() else p
        artifact_dir = p if p.is_dir() else p.parent
        logger.info("Loading local model pipeline from %s", target)
        model = joblib.load(target)
        return model, _resolve_expected_features(model, artifact_dir)

    aip_uri = os.environ.get("AIP_STORAGE_URI", "").strip()
    if aip_uri:
        cache_dir = pathlib.Path("/tmp/mdk_serving_model")
        model_file = _download_model_from_gcs(aip_uri, cache_dir)
        logger.info("Loaded Vertex AI model artifact from %s", aip_uri)
        model = joblib.load(model_file)
        return model, _resolve_expected_features(model, model_file.parent)

    return None, None


def _load_pipeline_artifact() -> Any | None:
    """Backward-compatible helper returning only the loaded model object."""
    model, _ = _load_pipeline_artifact_with_features()
    return model


def create_app() -> FastAPI:
    """Creates the FastAPI serving application with security headers and lifecycle hooks."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        try:
            model, expected_features = _load_pipeline_artifact_with_features()
            fastapi_app.state.model = model
            fastapi_app.state.expected_features = expected_features
        except Exception as exc:
            logger.exception("Failed to preload model artifact on startup: %s", exc)
            print(f"[tabular-serving] Startup preload error: {exc}", flush=True)
            fastapi_app.state.model = None
            fastapi_app.state.expected_features = None
        yield

    fastapi_app = FastAPI(
        title="MDK Tabular Serving Container",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @fastapi_app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    health_routes = {"/health", os.environ.get("AIP_HEALTH_ROUTE", "/health").strip() or "/health"}
    predict_routes = {
        "/predict",
        os.environ.get("AIP_PREDICT_ROUTE", "/predict").strip() or "/predict",
    }

    async def health(request: Request) -> dict[str, str]:
        if getattr(request.app.state, "model", None) is None:
            model, expected_features = _load_pipeline_artifact_with_features()
            request.app.state.model = model
            request.app.state.expected_features = expected_features
        if getattr(request.app.state, "model", None) is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
        return {"status": "healthy"}

    async def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        model = getattr(request.app.state, "model", None)
        if model is None:
            model, expected_features = _load_pipeline_artifact_with_features()
            request.app.state.model = model
            request.app.state.expected_features = expected_features
        if model is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

        features_df = pd.DataFrame(payload.instances)
        expected_features = getattr(request.app.state, "expected_features", None)
        if expected_features:
            missing = [col for col in expected_features if col not in features_df.columns]
            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=f"Missing required model feature columns: {missing}",
                )
            features_df = features_df[expected_features]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features_df)[:, 1]
            scores = [round(float(p), 6) for p in probabilities]
        else:
            raw_preds = model.predict(features_df)
            scores = [float(p) for p in raw_preds]

        return PredictResponse(predictions=scores)

    for h_route in sorted(health_routes):
        fastapi_app.add_api_route(h_route, health, methods=["GET"])
    for p_route in sorted(predict_routes):
        fastapi_app.add_api_route(
            p_route, predict, methods=["POST"], response_model=PredictResponse
        )

    return fastapi_app


app = create_app()
