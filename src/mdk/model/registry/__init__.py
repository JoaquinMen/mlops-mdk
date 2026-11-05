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

"""Public facade function for the model.registry module."""

import logging
import math
from typing import Any, Dict, Optional, Tuple

from google.cloud import aiplatform

from mdk.model.registry.clients.expanded_model_registry import (
    ExpandedModelRegistryClient,
)
from mdk.model.registry.models import RegistryAppConfig
from mdk.model.registry.providers.factory import ProviderFactory

logger = logging.getLogger(__name__)


def upload_model(
    config: RegistryAppConfig,
    artifact_folder_uri: str,
    registry_provider_name: str = "vertex",
    performance_metrics_summary: dict | None = None,
    vertex_ai_pipeline_job_run_id: str | None = None,
    access_token: str | None = None,
) -> str:
    """
    High-level function to upload a model. This is the main entry point
    for using this package as a library for model registration.

    Args:
        config: The fully populated RegistryAppConfig object.
        artifact_folder_uri: The URI of the model to upload.
        registry_provider_name: The registry provider. Defaults to 'vertex'.
        performance_metrics_summary: Performance metrics associated with the trained model.
        vertex_ai_pipeline_job_run_id: Vertex AI pipeline job ID associated with the trained model.
        access_token:  Optional. An auth token. If not provided, one will be generated.

    Returns:
        The resource name of the uploaded model in Vertex AI Model Registry.
    """
    logger.info(f"Starting model upload using '{registry_provider_name}' provider.")

    # Extract required GCP parameters from RegistryAppConfig for the provider
    gcp_project_id = config.gcp.project_id
    gcp_region = config.gcp.region
    expanded_model_registry_endpoint = config.gcp.expanded_model_registry_endpoint

    provider = ProviderFactory.get_provider(
        provider_name=registry_provider_name,
        project_id=gcp_project_id,
        region=gcp_region,
        expanded_model_registry_endpoint=expanded_model_registry_endpoint,
        app_config_for_upload=config,  # Pass the full RegistryAppConfig for upload operations
        access_token=access_token,
    )
    uploaded_model_resource_name = provider.upload(
        artifact_folder_uri=artifact_folder_uri,
        performance_metrics=performance_metrics_summary,
        pipeline_job_id=vertex_ai_pipeline_job_run_id,
    )

    logger.info("Model upload completed successfully.")
    return uploaded_model_resource_name


def get_model_uri_for_inference(
    model_reference_config_data: Dict[str, Any],
    gcp_project_id: str,
    gcp_region: str,
    expanded_model_registry_endpoint: str,
    access_token: Optional[str] = None,
    registry_provider_name: str = "vertex",
) -> str:
    """
    High-level function to retrieve the GCS URI of a model artifact for batch inference.
    This function acts as the main entry point for using the package to locate models.

    Args:
        model_reference_config_data: A dictionary containing the parameters for identifying the model.
                               This data will be validated against the ModelReferenceConfig Pydantic model.
                               Expected keys: "model_inference_reference", "model_name",
                               "deployment_environment", "vertex_ai_model_resource_name", etc.
        gcp_project_id: The Google Cloud project ID where the model registry operates.
        gcp_region: The Google Cloud region where the model registry operates.
        expanded_model_registry_endpoint: The endpoint URL for the Expanded Model Registry service.
        access_token:  Optional. An auth token. If not provided, one will be generated.
        registry_provider_name: The registry provider to use for model lookup. Defaults to 'vertex'.

    Returns:
        The GCS URI of the model artifacts.

    Raises:
        ValueError: If the model reference configuration is invalid or the model URI cannot be determined.
        Exception: Any exception raised by the underlying EMR client or Vertex AI SDK.
    """
    logger.info(
        f"Starting model URI retrieval using '{registry_provider_name}' provider."
    )

    # Get the provider instance, which will initialize necessary clients (like EMR)
    provider = ProviderFactory.get_provider(
        provider_name=registry_provider_name,
        project_id=gcp_project_id,
        region=gcp_region,
        expanded_model_registry_endpoint=expanded_model_registry_endpoint,
        app_config_for_upload=None,  # No RegistryAppConfig needed for model reference retrieval
        access_token=access_token,
    )

    # Delegate the retrieval to the provider's specific method
    model_uri = provider.get_model_uri_for_inference(model_reference_config_data)

    logger.info(f"Model URI retrieval completed successfully: {model_uri}")
    return model_uri


def get_emr_model_object(
    model_reference_config_data: Dict[str, Any],
    gcp_project_id: str,
    gcp_region: str,
    expanded_model_registry_endpoint: str,
    access_token: Optional[str] = None,
    registry_provider_name: str = "vertex",
) -> Dict[str, Any]:
    """
    High-level function to retrieve the entire model record from the Expanded Model Registry
    as a dictionary based on the provided configuration.

    Args:
        model_reference_config_data: A dictionary containing the parameters for identifying the model.
                                     Expected keys: "model_inference_reference", "model_name",
                                     "deployment_environment", etc., depending on the strategy.
        gcp_project_id: The Google Cloud project ID where the model registry operates.
        gcp_region: The Google Cloud region where the model registry operates.
        expanded_model_registry_endpoint: The endpoint URL for the Expanded Model Registry service.
        access_token:  Optional. An auth token. If not provided, one will be generated.
        registry_provider_name: The registry provider to use for model lookup. Defaults to 'vertex'.

    Returns:
        A dictionary representing the full model record from the Expanded Model Registry.
        Returns an empty dictionary if the strategy does not involve an EMR lookup
        (e.g., GCS URI or direct Vertex AI model reference).

    Raises:
        ValueError: If the model reference configuration is invalid or the model cannot be determined.
        Exception: Any exception raised by the underlying EMR client.
    """
    logger.info(
        f"Starting EMR model object retrieval using '{registry_provider_name}' provider."
    )

    provider = ProviderFactory.get_provider(
        provider_name=registry_provider_name,
        project_id=gcp_project_id,
        region=gcp_region,
        expanded_model_registry_endpoint=expanded_model_registry_endpoint,
        app_config_for_upload=None,
        access_token=access_token,
    )

    model_response_dict = provider.get_emr_model_object(model_reference_config_data)

    logger.info(f"EMR model object retrieved successfully: {model_response_dict}")
    return model_response_dict


def get_vertex_ai_model_object_for_inference(
    model_reference_config_data: Dict[str, Any],
    gcp_project_id: str,
    gcp_region: str,
    expanded_model_registry_endpoint: str,
    access_token: Optional[str] = None,
    registry_provider_name: str = "vertex",
) -> Optional[aiplatform.Model]:
    """
    High-level function to retrieve the aiplatform.Model object for a registered Vertex AI model.

    Args:
        model_reference_config_data: A dictionary containing the parameters for identifying the model.
        gcp_project_id: The Google Cloud project ID.
        gcp_region: The Google Cloud region.
        expanded_model_registry_endpoint: The endpoint URL for the Expanded Model Registry service.
        access_token:  Optional. An auth token. If not provided, one will be generated.
        registry_provider_name: The registry provider to use for model lookup. Defaults to 'vertex'.

    Returns:
        An instance of aiplatform.Model if the configuration resolves to a registered
        Vertex AI model, otherwise None (e.g., if it's a direct GCS URI).

    Raises:
        ValueError: If the model reference configuration is invalid or the model cannot be determined.
        Exception: Any exception raised by the underlying EMR client or Vertex AI SDK.
    """
    logger.info(
        f"Starting Vertex AI Model object retrieval using '{registry_provider_name}' provider."
    )

    provider = ProviderFactory.get_provider(
        provider_name=registry_provider_name,
        project_id=gcp_project_id,
        region=gcp_region,
        expanded_model_registry_endpoint=expanded_model_registry_endpoint,
        app_config_for_upload=None,
        access_token=access_token,
    )

    model_object = provider.get_vertex_ai_model_object(model_reference_config_data)

    if model_object:
        logger.info(
            f"Vertex AI Model object retrieved successfully: {model_object.resource_name}"
        )
    else:
        logger.info(
            "Vertex AI Model object could not be retrieved (e.g., not a registered model)."
        )
    return model_object


def get_vertex_ai_model_resource_name_and_version_for_inference(
    model_reference_config_data: Dict[str, Any],
    gcp_project_id: str,
    gcp_region: str,
    expanded_model_registry_endpoint: str,
    access_token: Optional[str] = None,
    registry_provider_name: str = "vertex",
) -> Tuple[Optional[str], Optional[str]]:
    """
    High-level function to retrieve the Vertex AI model's resource name and version ID.

    Args:
        model_reference_config_data: A dictionary containing the parameters for identifying the model.
        gcp_project_id: The Google Cloud project ID.
        gcp_region: The Google Cloud region.
        expanded_model_registry_endpoint: The endpoint URL for the Expanded Model Registry service.
        access_token:  Optional. An auth token. If not provided, one will be generated.
        registry_provider_name: The registry provider to use for model lookup. Defaults to 'vertex'.

    Returns:
        A tuple (resource_name, version_id) if the configuration resolves to a registered
        Vertex AI model, otherwise (None, None).

    Raises:
        ValueError: If the model reference configuration is invalid or the model cannot be determined.
        Exception: Any exception raised by the underlying EMR client or Vertex AI SDK.
    """
    logger.info(
        f"Starting Vertex AI Model resource name and version retrieval using '{registry_provider_name}' provider."
    )

    provider = ProviderFactory.get_provider(
        provider_name=registry_provider_name,
        project_id=gcp_project_id,
        region=gcp_region,
        expanded_model_registry_endpoint=expanded_model_registry_endpoint,
        app_config_for_upload=None,
        access_token=access_token,
    )

    resource_name, version_id = provider.get_vertex_ai_model_resource_name_and_version(
        model_reference_config_data
    )

    if resource_name:
        logger.info(
            f"Vertex AI Model resource details retrieved: resource='{resource_name}', version='{version_id}'"
        )
    else:
        logger.info(
            "Vertex AI Model resource details could not be retrieved (e.g., not a registered model)."
        )
    return resource_name, version_id


# Vertex AI parses ImportModelEvaluation `metrics` strictly: a value in the wrong
# shape fails the whole request with "400 Invalid Metrics format.", so only the
# ConfidenceMetrics fields documented in classification_metrics_1.0.0.yaml are
# forwarded.
_CONFIDENCE_FLOAT_KEYS = (
    "confidenceThreshold",
    "recall",
    "precision",
    "falsePositiveRate",
    "f1Score",
    "f1ScoreMicro",
    "f1ScoreMacro",
    "recallAt1",
    "precisionAt1",
    "falsePositiveRateAt1",
    "f1ScoreAt1",
)
_CONFIDENCE_INT_KEYS = (
    "maxPredictions",
    "truePositiveCount",
    "falsePositiveCount",
    "falseNegativeCount",
    "trueNegativeCount",
)


def _finite_number(value: Any) -> Optional[float]:
    """Returns `value` as a finite float, or None for bools, non-numbers, NaN and inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _normalize_confidence_metrics(points: Any) -> list[Dict[str, Any]]:
    """Keeps only schema fields of each confidence point; counts are sent as integers."""
    normalized: list[Dict[str, Any]] = []
    if not isinstance(points, list):
        return normalized
    for point in points:
        if not isinstance(point, dict):
            continue
        clean: Dict[str, Any] = {}
        for key in _CONFIDENCE_FLOAT_KEYS:
            number = _finite_number(point.get(key))
            if number is not None:
                clean[key] = number
        for key in _CONFIDENCE_INT_KEYS:
            number = _finite_number(point.get(key))
            if number is not None:
                clean[key] = int(number)
        if "confidenceThreshold" in clean:
            normalized.append(clean)
    return normalized


def _normalize_confusion_matrix(matrix: Any) -> Optional[Dict[str, Any]]:
    """Returns the confusion matrix in the shape ImportModelEvaluation accepts.

    ImportModelEvaluation expects each row as an object: `[{"dataItemCounts": [118, 8]},
    ...]`. GetModelEvaluation (and the console) return the same rows as plain lists
    (`[[118, 8], ...]`). Sending that read shape back fails with "400 Invalid Metrics
    format." ("Expect message object but got: [118.0,8.0]"). Both shapes are accepted
    here. Returns None when the matrix is not square or its counts are not numbers.
    """
    if not isinstance(matrix, dict):
        return None
    specs_in = matrix.get("annotationSpecs")
    rows_in = matrix.get("rows")
    if not isinstance(specs_in, list) or not isinstance(rows_in, list) or not specs_in:
        return None
    specs: list[Dict[str, str]] = []
    for spec in specs_in:
        if not isinstance(spec, dict):
            return None
        specs.append(
            {k: str(spec[k]) for k in ("id", "displayName") if spec.get(k) is not None}
        )
    if len(rows_in) != len(specs):
        return None
    rows: list[Dict[str, list[int]]] = []
    for row in rows_in:
        counts = row.get("dataItemCounts") if isinstance(row, dict) else row
        if not isinstance(counts, list) or len(counts) != len(specs):
            return None
        numbers = [_finite_number(count) for count in counts]
        if any(number is None for number in numbers):
            return None
        rows.append({"dataItemCounts": [int(n) for n in numbers if n is not None]})
    return {"annotationSpecs": specs, "rows": rows}


def import_model_evaluation_to_vertex(
    model_resource_name: str,
    project_id: str,
    region: str,
    metrics: Dict[str, Any],
    display_name: str = "mdk-model-evaluation",
    pipeline_job_id: Optional[str] = None,
    feature_lineage: Optional[Dict[str, Any]] = None,
    confidence_metrics: Optional[list[Dict[str, Any]]] = None,
    confusion_matrix: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Imports evaluation metrics onto a Vertex AI Model Registry version.

    `metrics` follows the classification_metrics_1.0.0.yaml schema (auRoc, auPrc,
    logLoss, confidenceMetrics, confusionMatrix). Confidence points are reduced to
    schema fields and the confusion matrix is sent in the import row shape
    (`rows[i].dataItemCounts`); see `_normalize_confusion_matrix`.
    """
    _ = project_id
    from google.cloud import aiplatform_v1
    from google.protobuf import json_format, struct_pb2

    api_endpoint = f"{region}-aiplatform.googleapis.com"
    client = aiplatform_v1.ModelServiceClient(
        client_options={"api_endpoint": api_endpoint}
    )

    raw_metrics = dict(metrics or {})
    eval_payload: Dict[str, Any] = {}

    au_roc = _finite_number(raw_metrics.get("auRoc", raw_metrics.get("roc_auc")))
    if au_roc is not None:
        eval_payload["auRoc"] = au_roc

    au_prc = _finite_number(
        raw_metrics.get("auPrc", raw_metrics.get("au_prc", raw_metrics.get("pr_auc")))
    )
    if au_prc is not None:
        eval_payload["auPrc"] = au_prc

    log_loss_val = _finite_number(raw_metrics.get("logLoss", raw_metrics.get("log_loss")))
    if log_loss_val is not None:
        eval_payload["logLoss"] = log_loss_val

    resolved_conf = _normalize_confidence_metrics(
        confidence_metrics or raw_metrics.get("confidenceMetrics")
    )
    if resolved_conf:
        eval_payload["confidenceMetrics"] = resolved_conf
    else:
        single_point: Dict[str, Any] = {"confidenceThreshold": 0.5}
        prec = _finite_number(raw_metrics.get("precision"))
        rec = _finite_number(raw_metrics.get("recall"))
        f1_val = _finite_number(raw_metrics.get("f1Score", raw_metrics.get("f1")))
        if prec is not None:
            single_point["precision"] = prec
            single_point["precisionAt1"] = prec
        if rec is not None:
            single_point["recall"] = rec
            single_point["recallAt1"] = rec
        if f1_val is not None:
            single_point["f1Score"] = f1_val
            single_point["f1ScoreAt1"] = f1_val
        if len(single_point) > 1:
            eval_payload["confidenceMetrics"] = [single_point]

    raw_cm = confusion_matrix or raw_metrics.get("confusionMatrix")
    resolved_cm = _normalize_confusion_matrix(raw_cm)
    if resolved_cm is not None:
        eval_payload["confusionMatrix"] = resolved_cm
    elif raw_cm:
        logger.warning(
            "Confusion matrix omitted from ModelEvaluation: expected square "
            "annotationSpecs/rows with numeric counts."
        )

    eval_struct = struct_pb2.Struct()
    json_format.ParseDict(eval_payload, eval_struct)

    meta_payload: Dict[str, Any] = {
        "framework": "mdk-lightweight",
    }
    if pipeline_job_id:
        meta_payload["pipeline_job_id"] = str(pipeline_job_id)
    if feature_lineage:
        for k, v in feature_lineage.items():
            if isinstance(v, (int, float, str, bool)):
                meta_payload[str(k)] = v
    raw_scalars: Dict[str, Any] = {}
    for k, v in raw_metrics.items():
        if isinstance(v, (int, float, str, bool)):
            raw_scalars[str(k)] = v
    if raw_scalars:
        meta_payload["raw_metrics"] = raw_scalars

    metadata_struct = struct_pb2.Struct()
    json_format.ParseDict(meta_payload, metadata_struct)

    model_eval = aiplatform_v1.ModelEvaluation(
        display_name=display_name,
        metrics_schema_uri=(
            "gs://google-cloud-aiplatform/schema/modelevaluation/"
            "classification_metrics_1.0.0.yaml"
        ),
        metrics=struct_pb2.Value(struct_value=eval_struct),
        metadata=struct_pb2.Value(struct_value=metadata_struct),
    )
    response = client.import_model_evaluation(
        parent=model_resource_name,
        model_evaluation=model_eval,
    )
    logger.info(
        f"Imported ModelEvaluation '{response.name}' onto Vertex AI Model '{model_resource_name}'."
    )
    return response.name


def upload_model_card(
    artifact_folder_uri: str,
    model_name: str,
    model_resource_name: str,
    aliases: list[str],
    metrics: Dict[str, Any],
    feature_lineage: Optional[Dict[str, Any]] = None,
    pipeline_job_id: Optional[str] = None,
    git_commit: Optional[str] = None,
    git_branch: Optional[str] = None,
) -> str:
    """Uploads `model_card.json` alongside model artifacts in GCS."""
    import datetime
    import json
    import tempfile
    from pathlib import Path

    import mdk.util.storage

    card_payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_details": {
            "model_name": model_name,
            "vertex_model_resource_name": model_resource_name,
            "version_aliases": list(aliases),
            "artifact_folder_uri": artifact_folder_uri,
            "pipeline_job_id": pipeline_job_id or "",
            "git_commit": git_commit or "",
            "git_branch": git_branch or "",
        },
        "feature_store_lineage": feature_lineage or {},
        "evaluation_metrics": metrics or {},
    }

    dest_uri = f"{artifact_folder_uri.rstrip('/')}/model_card.json"
    with tempfile.TemporaryDirectory() as tmp_dir:
        local_card = Path(tmp_dir) / "model_card.json"
        local_card.write_text(
            json.dumps(card_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        mdk.util.storage.upload(str(local_card), dest_uri, mkdir=True)

    logger.info(f"Uploaded model card to {dest_uri}")
    return dest_uri


# Define what symbols are exposed when 'from mdk.model.registry import *' is used.
__all__ = [
    "RegistryAppConfig",
    "upload_model",
    "get_model_uri_for_inference",
    "get_emr_model_object",
    "get_vertex_ai_model_object_for_inference",
    "get_vertex_ai_model_resource_name_and_version_for_inference",
    "import_model_evaluation_to_vertex",
    "upload_model_card",
    "ExpandedModelRegistryClient",
]

# Optional: Set the version of your package.
__version__ = "0.1.0"
