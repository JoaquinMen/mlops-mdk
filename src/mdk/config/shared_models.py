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

"""Shared Pydantic models used across mdk sub-packages."""

import re
from typing import Optional

from pydantic import BaseModel, Field, model_validator

from mdk.config import _util

VERTEX_ALIAS_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,126}[a-z0-9]$")


class GCPConfig(BaseModel):
    """Configuration for Google Cloud Platform resources."""

    project_id: str = Field(..., description="Google Cloud project ID")
    region: str = Field(..., description="Google Cloud region")
    pipeline_service_account: str = Field(
        ..., description="Service account to use for Vertex AI Pipelines"
    )
    data_bucket: str = Field(
        ...,
        description="Google Cloud Storage (GCS) bucket used for general purpose storage",
    )
    pipeline_staging_dir: str = Field(
        ...,
        description="Google Cloud Storage (GCS) bucket and folder used as temp storage for Vertex AI Pipelines",
    )
    artifact_registry_repo: str = Field(
        ...,
        description="Artifact Registry repository in which to store container images",
    )
    expanded_model_registry_endpoint: str = Field(
        "",
        description="Optional URL for the Expanded Model Registry service (empty in Lite Mode)",
    )
    experiment_name: str = Field(
        ..., description="Name to use for Vertex AI Experiments"
    )
    deployment_environment: str = Field(
        "dev", description="Deployment environment (e.g., 'dev', 'stage', 'prod')."
    )
    bq_dataset_id: str = Field(
        "ml_dataset", description="Default BigQuery dataset ID for ML tables."
    )
    kfp_artifact_registry_repo: Optional[str] = Field(
        None,
        description="Optional Artifact Registry KFP template repository URI.",
    )
    retrain_notification_channel: Optional[str] = Field(
        None,
        description="Optional Cloud Monitoring notification channel resource name for CT drift alerts.",
    )
    spark_subnetwork_uri: Optional[str] = Field(
        None,
        description="Optional Private Google Access VPC subnetwork URI for Dataproc Serverless batches.",
    )

    @classmethod
    def from_yaml_file(
        cls,
        filename: str,
    ) -> "GCPConfig":
        """Loads and validates configuration from YAML files."""
        data = _util.readYAMLConfig(filename)
        try:
            obj = cls(**data)
        except Exception as e:
            e.add_note(f"Error reading file: {filename}")
            raise

        return obj


class ModelReferenceConfig(BaseModel):
    """Pydantic model for model reference configuration.

    Supports 'latest', 'primary', semantic versions ('1.0.0'), GCS URIs ('gs://...'),
    and native Vertex AI Model Registry version aliases (e.g., 'champion', 'challenger').
    """

    vertex_ai_model_resource_name: Optional[str] = Field(
        None,
        description="Explicit Vertex AI model resource name for direct model reference.",
    )
    vertex_ai_model_version_id: Optional[str] = Field(
        None,
        description="Explicit Vertex AI model version ID to use with vertex_ai_model_resource_name.",
    )
    model_name: Optional[str] = Field(
        None,
        description="Logical display name of the model in Vertex AI Model Registry.",
    )
    model_inference_reference: Optional[str] = Field(
        None,
        description=(
            "Strategy for model inference reference: 'latest', 'primary', "
            "Vertex AI alias (e.g., 'champion', 'challenger'), semantic version ('1.0.0'), "
            "or GCS URI ('gs://...')."
        ),
    )
    deployment_environment: str = "dev"

    @model_validator(mode="after")
    def validate_model_inference_reference_format(self) -> "ModelReferenceConfig":
        """Validates the format of the model_inference_reference string."""
        v = self.model_inference_reference
        if v is None:
            return self

        if v in ["latest", "primary"] or v.startswith("gs://"):
            return self
        if re.fullmatch(r"^\d+\.\d+\.\d+$", v):
            return self
        if VERTEX_ALIAS_PATTERN.fullmatch(v):
            return self

        raise ValueError(
            f"model_inference_reference '{v}' does not match expected formats: "
            "'latest', 'primary', Vertex AI alias ('champion'), semantic version ('1.0.0'), "
            "or GCS URI ('gs://...')."
        )
