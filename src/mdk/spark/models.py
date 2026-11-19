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

"""Pydantic configuration and result schemas for Dataproc Serverless batches."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from mdk.data.db import validate_bq_table_identifier

COLUMN_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
ALLOWED_SERVERLESS_CORES = frozenset({"4", "8", "16"})
GCS_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")

DEFAULT_SPARK_PROPERTIES: dict[str, str] = {
    "spark.driver.cores": "4",
    "spark.executor.cores": "4",
    "spark.dynamicAllocation.initialExecutors": "2",
    "spark.dynamicAllocation.maxExecutors": "4",
}


def validate_sql_column_identifier(column_name: str, *, field_name: str = "column") -> str:
    """Validates a SQL/BigQuery column identifier against a strict allowlist."""
    cleaned = str(column_name).strip()
    if not COLUMN_IDENTIFIER_RE.fullmatch(cleaned):
        raise ValueError(
            f"Unsafe {field_name} identifier '{column_name}'. "
            f"Must match {COLUMN_IDENTIFIER_RE.pattern}."
        )
    return cleaned


def validate_gcs_uri(uri: str, *, field_name: str = "gcs_uri") -> str:
    """Validates a `gs://<bucket>/<path>` URI and blocks path traversal sequences."""
    cleaned = str(uri).strip()
    if not cleaned.startswith("gs://"):
        raise ValueError(f"{field_name} must start with 'gs://'; got '{uri}'.")
    if "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"{field_name} contains forbidden characters: '{uri}'.")
    remainder = cleaned.removeprefix("gs://")
    bucket, sep, obj_path = remainder.partition("/")
    if not GCS_BUCKET_RE.fullmatch(bucket):
        raise ValueError(f"{field_name} contains invalid GCS bucket name '{bucket}'.")
    if not sep or not obj_path.strip("/"):
        raise ValueError(f"{field_name} must include an object path after bucket: '{uri}'.")
    segments = [seg for seg in obj_path.split("/") if seg]
    if any(seg in {".", ".."} for seg in segments):
        raise ValueError(f"Path traversal segment detected in {field_name}: '{uri}'.")
    return cleaned


class NumericRangeFilter(BaseModel):
    """Inclusive lower/upper numeric filter bounds for a dataset column."""

    min: Optional[float] = Field(default=None, description="Inclusive minimum value.")
    max: Optional[float] = Field(default=None, description="Inclusive maximum value.")

    @model_validator(mode="after")
    def validate_bounds(self) -> "NumericRangeFilter":
        for bound_name, val in (("min", self.min), ("max", self.max)):
            if val is not None and not math.isfinite(val):
                raise ValueError(f"NumericRangeFilter.{bound_name} must be finite.")
        if self.min is None and self.max is None:
            raise ValueError("NumericRangeFilter requires at least one of 'min' or 'max'.")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(
                f"NumericRangeFilter min ({self.min}) cannot exceed max ({self.max})."
            )
        return self


class SparkBatchConfig(BaseModel):
    """Runtime and execution settings for Dataproc Serverless PySpark batches."""

    runtime_version: str = Field(
        default="2.3",
        description="Dataproc Serverless Spark runtime version (e.g., '2.3').",
    )
    subnetwork_uri: Optional[str] = Field(
        default=None,
        description="Optional VPC subnetwork URI override (defaults to GCPConfig.spark_subnetwork_uri).",
    )
    ttl_seconds: int = Field(
        default=1800,
        ge=600,
        le=86400,
        description="Maximum batch execution TTL in seconds (Dataproc Serverless minimum is 600s).",
    )
    properties: Dict[str, str] = Field(
        default_factory=lambda: dict(DEFAULT_SPARK_PROPERTIES),
        description="Spark runtime configuration properties.",
    )

    @field_validator("runtime_version")
    @classmethod
    def validate_runtime_version(cls, value: str) -> str:
        cleaned = str(value).strip()
        if not re.fullmatch(r"\d+\.\d+", cleaned):
            raise ValueError(
                f"Invalid Dataproc Serverless runtime_version '{value}'. Expected '<major>.<minor>' (e.g., '2.3')."
            )
        return cleaned

    @field_validator("properties")
    @classmethod
    def validate_spark_properties(cls, props: Dict[str, str]) -> Dict[str, str]:
        merged = dict(DEFAULT_SPARK_PROPERTIES)
        for key, raw_val in (props or {}).items():
            k = str(key).strip()
            v = str(raw_val).strip()
            if not k:
                raise ValueError("Spark property key cannot be empty.")
            merged[k] = v

        for core_key in ("spark.driver.cores", "spark.executor.cores"):
            core_val = merged.get(core_key)
            if core_val is not None and core_val not in ALLOWED_SERVERLESS_CORES:
                raise ValueError(
                    f"Invalid {core_key}='{core_val}'. Dataproc Serverless requires one of {sorted(ALLOWED_SERVERLESS_CORES)}."
                )

        jars_packages = merged.get("spark.jars.packages", "")
        if re.search(r"spark-[a-z0-9._-]*bigquery", jars_packages, re.IGNORECASE):
            raise ValueError(
                "Do not pass a spark-bigquery connector in spark.jars.packages; Dataproc Serverless "
                "pre-installs the BigQuery connector and adding it causes classpath collisions."
            )
        return merged


class SparkPreprocessConfig(BaseModel):
    """Domain-agnostic Stage 1 Spark curation configuration."""

    raw_source_bq_table: str = Field(..., description="Source BigQuery table (`project.dataset.table`).")
    curated_bq_table: str = Field(..., description="Destination curated BigQuery table (`project.dataset.table`).")
    batch_id_prefix: str = Field(default="mdk-spark-curate", description="Prefix for Dataproc batch IDs.")
    deduplicate: bool = Field(default=True, description="Deduplicate rows by configured ID columns.")
    lookback_days: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional trailing lookback window in days relative to MAX(timestamp_column).",
    )
    max_rows_per_class: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional deterministic stratified row cap per target class.",
    )
    numeric_filters: Dict[str, NumericRangeFilter] = Field(
        default_factory=dict,
        description="Optional column_name -> {min, max} event filtering bounds.",
    )

    @field_validator("raw_source_bq_table", "curated_bq_table")
    @classmethod
    def validate_bq_tables(cls, value: str) -> str:
        return validate_bq_table_identifier(str(value).removeprefix("bq://"))

    @field_validator("numeric_filters")
    @classmethod
    def validate_filter_columns(
        cls, filters: Dict[str, NumericRangeFilter]
    ) -> Dict[str, NumericRangeFilter]:
        return {
            validate_sql_column_identifier(col, field_name="numeric_filters column"): bounds
            for col, bounds in (filters or {}).items()
        }


class SparkKpiConfig(BaseModel):
    """Domain-agnostic Stage 3 Spark distributed Pandas KPI configuration."""

    input_gcs_uri: str = Field(..., description="GCS Parquet URI exported from preprocessing.")
    output_kpi_bq_table: str = Field(..., description="BigQuery KPI destination table (Append mode).")
    batch_id_prefix: str = Field(default="mdk-spark-kpi", description="Prefix for Dataproc batch IDs.")
    group_by_columns: List[str] = Field(
        ...,
        min_length=1,
        description="Categorical/dimension columns used to group distributed Pandas KPIs.",
    )
    numeric_kpi_columns: List[str] = Field(
        default_factory=list,
        description="Numeric columns for which mean, p50, and p95 KPIs are computed per group.",
    )
    emit_central_metrics: bool = Field(
        default=True,
        description="Emit aggregate summary to central observability (`aif.mlops.metrics`, event='kpi').",
    )

    @field_validator("input_gcs_uri")
    @classmethod
    def validate_input_uri(cls, value: str) -> str:
        return validate_gcs_uri(value, field_name="input_gcs_uri")

    @field_validator("output_kpi_bq_table")
    @classmethod
    def validate_output_table(cls, value: str) -> str:
        return validate_bq_table_identifier(str(value).removeprefix("bq://"))

    @field_validator("group_by_columns")
    @classmethod
    def validate_group_by_cols(cls, cols: List[str]) -> List[str]:
        return [
            validate_sql_column_identifier(col, field_name="group_by_columns")
            for col in cols
        ]

    @field_validator("numeric_kpi_columns")
    @classmethod
    def validate_numeric_kpi_cols(cls, cols: List[str]) -> List[str]:
        return [
            validate_sql_column_identifier(col, field_name="numeric_kpi_columns")
            for col in cols
        ]


class SparkBatchResult(BaseModel):
    """Structured metadata returned after a Dataproc Serverless batch completes."""

    batch_id: str
    batch_resource_name: str
    state: str
    staged_script_uri: str
    console_url: str
    driver_output_uri: Optional[str] = None
