"""Pydantic v2 configuration and result models for managed Vertex AI Batch Prediction."""

from __future__ import annotations

import re
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

import mdk.config

SQL_COLUMN_ID_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
WINDOW_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")


class BatchPredictionConfig(BaseModel):
    """Declarative batch prediction & BigQuery consolidation settings."""

    model_reference_config: mdk.config.ModelReferenceConfig = Field(
        default_factory=lambda: mdk.config.ModelReferenceConfig(
            model_name="batch-model",
            model_inference_reference="champion",
            vertex_ai_model_resource_name=None,
            vertex_ai_model_version_id=None,
        ),
        description="Specifies how to resolve the registered model version (e.g. @champion).",
    )
    input_uri: str = Field(
        ...,
        description="Input BigQuery table/view URI (bq://...) or GCS URI (gs://...).",
    )
    output_uri: str = Field(
        ...,
        description="Canonical BigQuery destination table URI (bq://...) or GCS prefix (gs://...).",
    )
    instances_format: Literal["bigquery", "jsonl", "csv"] = "bigquery"
    predictions_format: Literal["bigquery", "jsonl"] = "bigquery"
    machine_type: str = Field(
        default="n1-standard-2",
        description="Compute Engine machine type for ephemeral batch prediction workers.",
    )
    starting_replica_count: int = Field(
        default=1,
        ge=1,
        description=(
            "Horizontal worker replica count. Custom-container BatchPredictionJobs partition "
            "data at startup and ignore max_replica_count."
        ),
    )
    batch_size: int = Field(
        default=1000,
        ge=1,
        le=5000,
        description="Mini-batch instances per localhost HTTP /predict request (<=5000, <1.5 MB).",
    )
    excluded_fields: list[str] = Field(
        default_factory=list,
        description="Optional non-key wide columns excluded from BatchPredictionJob payloads.",
    )
    clustering_columns: list[str] = Field(
        default_factory=list,
        description="Optional model-specific BigQuery clustering columns (up to 3 alongside batch_window_id).",
    )
    batch_window_id: Optional[str] = Field(
        default=None,
        description="Optional deterministic window identifier for idempotent partition overwrites.",
    )
    max_error_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Maximum tolerated failed row fraction before aborting consolidation.",
    )
    run_monitoring: bool = Field(
        default=True,
        description="Whether downstream inline drift monitoring should execute after consolidation.",
    )

    @field_validator("input_uri", "output_uri")
    @classmethod
    def validate_uri_scheme(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned.startswith(("bq://", "gs://")):
            raise ValueError(
                f"URI '{value}' must begin with 'bq://' or 'gs://'."
            )
        return cleaned

    @field_validator("excluded_fields")
    @classmethod
    def validate_excluded_fields(cls, cols: list[str]) -> list[str]:
        for col in cols:
            if not SQL_COLUMN_ID_PATTERN.fullmatch(col):
                raise ValueError(
                    f"Invalid column identifier '{col}' in excluded_fields."
                )
        return cols

    @field_validator("clustering_columns")
    @classmethod
    def validate_clustering_columns(cls, cols: list[str]) -> list[str]:
        if len(cols) > 3:
            raise ValueError(
                "clustering_columns supports at most 3 columns because batch_window_id "
                "occupies the first of BigQuery's 4 clustering slots."
            )
        for col in cols:
            if not SQL_COLUMN_ID_PATTERN.fullmatch(col):
                raise ValueError(
                    f"Invalid SQL identifier '{col}' in clustering_columns."
                )
        return cols

    @field_validator("batch_window_id")
    @classmethod
    def validate_batch_window_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not WINDOW_ID_PATTERN.fullmatch(cleaned):
            raise ValueError(
                f"Invalid batch_window_id '{value}'. Allowed characters: [A-Za-z0-9_.:-]."
            )
        return cleaned


class BatchPredictionAppConfig(BaseModel):
    """Unified GCP + model + batch prediction configuration."""

    gcp: mdk.config.GCPConfig
    batch_prediction: BatchPredictionConfig

    @classmethod
    def from_yaml_files(
        cls, gcp_config_path: str, general_config_path: str
    ) -> "BatchPredictionAppConfig":
        """Loads and validates GCPConfig and BatchPredictionConfig from YAML files."""
        with open(gcp_config_path, "r", encoding="utf-8") as fin:
            gcp_data = yaml.safe_load(fin) or {}
        environment = gcp_data["deployment_environment"]

        general_config = mdk.config.readAndMergeYAMLConfig(
            config_filename=general_config_path,
            environment=environment,
        )
        general_data = dict(general_config.get("general") or {})
        batch_data = dict(general_config.get("batch_prediction") or {})

        model_ref_fields = set(mdk.config.ModelReferenceConfig.model_fields.keys())
        model_reference_data = {
            k: v for k, v in general_data.items() if k in model_ref_fields
        }
        model_reference_data["deployment_environment"] = environment
        batch_data["model_reference_config"] = model_reference_data

        return cls(
            gcp=mdk.config.GCPConfig(**gcp_data),
            batch_prediction=BatchPredictionConfig(**batch_data),
        )


class BatchPredictionResult(BaseModel):
    """Structured execution & consolidation result emitted by run_batch_prediction_and_consolidate."""

    batch_job_resource_name: str
    model_resource_name: str
    model_version_id: str
    canonical_output_uri: str
    batch_window_id: str
    window_date: str
    rows_written: int
    error_rate: float
    target_dataset_query: str = ""
