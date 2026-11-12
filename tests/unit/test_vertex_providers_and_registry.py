"""Unit tests for Lite-Mode registry facade and storage utilities."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from mdk.config import GCPConfig
from mdk.model.registry import get_model_uri_for_inference, upload_model
from mdk.model.registry.models import (
    ExpandedModelRegistrySettings,
    ModelRegistryConfig,
    RegistryAppConfig,
    VertexAISettings,
)
from mdk.util import storage as mdk_storage


def test_registry_upload_and_inference_uri_facade_lite_mode():
    """Verifies upload_model and get_model_uri_for_inference wire through ProviderFactory in Lite Mode."""
    gcp_cfg = GCPConfig(
        project_id="fedex-mlops",
        region="us-central1",
        pipeline_service_account="sa@fedex-mlops.iam.gserviceaccount.com",
        data_bucket="fedex-mlops-dev-mdk-data",
        pipeline_staging_dir="gs://fedex-mlops-dev-mdk-data/staging",
        artifact_registry_repo="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
        experiment_name="exp",
        deployment_environment="dev",
    )
    reg_cfg = RegistryAppConfig(
        gcp=gcp_cfg,
        metadata=ModelRegistryConfig(
            vertex_ai_model_registry_settings=VertexAISettings(
                model_name="shipment-delay-predictor",
                serving_container_image_uri="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo/tabular-serving:latest",
                model_version_aliases=["champion"],
            ),
            expanded_model_registry_settings=ExpandedModelRegistrySettings(),
        ),
    )

    fake_provider = MagicMock()
    fake_provider.upload.return_value = "projects/111/locations/us-central1/models/555"
    fake_provider.get_model_uri_for_inference.return_value = "gs://fedex-mlops-dev-mdk-data/models/v1"

    with patch("mdk.model.registry.ProviderFactory.get_provider", return_value=fake_provider):
        res_name = upload_model(
            config=reg_cfg,
            artifact_folder_uri="gs://fedex-mlops-dev-mdk-data/models/v1",
            performance_metrics_summary={"roc_auc": 0.88},
            vertex_ai_pipeline_job_run_id="job-1",
        )
        uri = get_model_uri_for_inference(
            model_reference_config_data={
                "lite": True,
                "model_name": "shipment-delay-predictor",
                "model_inference_reference": "champion",
            },
            gcp_project_id="fedex-mlops",
            gcp_region="us-central1",
            expanded_model_registry_endpoint="",
        )

    assert res_name == "projects/111/locations/us-central1/models/555"
    assert uri == "gs://fedex-mlops-dev-mdk-data/models/v1"


def test_vertex_provider_upload_returns_versioned_resource_name_and_strict_eval_schema():
    """Verifies upload() returns models/{id}@{version_id} and import_model_evaluation_to_vertex obeys classification_metrics_1.0.0.yaml."""
    from google.protobuf import json_format

    from mdk.model.registry import import_model_evaluation_to_vertex
    from mdk.model.registry.providers.vertex import VertexAIModelRegistryProvider

    gcp_cfg = GCPConfig(
        project_id="fedex-mlops",
        region="us-central1",
        pipeline_service_account="sa@fedex-mlops.iam.gserviceaccount.com",
        data_bucket="fedex-mlops-dev-mdk-data",
        pipeline_staging_dir="gs://fedex-mlops-dev-mdk-data/staging",
        artifact_registry_repo="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
        experiment_name="exp",
        deployment_environment="dev",
    )
    reg_cfg = RegistryAppConfig(
        gcp=gcp_cfg,
        metadata=ModelRegistryConfig(
            vertex_ai_model_registry_settings=VertexAISettings(
                model_name="shipment-delay-predictor",
                serving_container_image_uri="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo/tabular-serving:latest",
                model_version_aliases=["champion"],
            ),
            expanded_model_registry_settings=ExpandedModelRegistrySettings(),
        ),
    )

    fake_uploaded = MagicMock()
    fake_uploaded.display_name = "shipment-delay-predictor"
    fake_uploaded.version_id = "7"
    fake_uploaded.resource_name = "projects/111/locations/us-central1/models/555"
    fake_uploaded.versioned_resource_name = "projects/111/locations/us-central1/models/555@7"

    with (
        patch("mdk.model.registry.providers.vertex.aiplatform.init"),
        patch(
            "mdk.model.registry.providers.vertex.aiplatform.Model.list",
            return_value=[],
        ),
        patch(
            "mdk.model.registry.providers.vertex.aiplatform.Model.upload",
            return_value=fake_uploaded,
        ),
    ):
        provider = VertexAIModelRegistryProvider(
            project_id="fedex-mlops",
            region="us-central1",
            expanded_model_registry_endpoint=None,
            app_config_for_upload=reg_cfg,
        )
        uploaded_name = provider.upload(
            artifact_folder_uri="gs://fedex-mlops-dev-mdk-data/models/v7",
            performance_metrics={"roc_auc": 0.912},
            pipeline_job_id="run-77",
        )

    assert uploaded_name == "projects/111/locations/us-central1/models/555@7"

    eval_resp = MagicMock()
    eval_resp.name = "projects/111/locations/us-central1/models/555/evaluations/999"
    fake_eval_client = MagicMock()
    fake_eval_client.import_model_evaluation.return_value = eval_resp
    with patch(
        "google.cloud.aiplatform_v1.ModelServiceClient",
        return_value=fake_eval_client,
    ):
        eval_name = import_model_evaluation_to_vertex(
            model_resource_name=uploaded_name,
            project_id="fedex-mlops",
            region="us-central1",
            metrics={
                "roc_auc": 0.912,
                "au_prc": 0.874,
                "log_loss": 0.289,
                "f1": 0.84,
                "precision": 0.86,
                "recall": 0.82,
                "champion_roc_auc": 0.881,
                "is_blessed": 1.0,
            },
            pipeline_job_id="run-77",
            feature_lineage={"feature_group_id": "fg_1"},
        )

    assert eval_name == "projects/111/locations/us-central1/models/555/evaluations/999"
    call_kwargs = fake_eval_client.import_model_evaluation.call_args.kwargs
    assert call_kwargs["parent"] == "projects/111/locations/us-central1/models/555@7"
    sent_eval = call_kwargs["model_evaluation"]
    metrics_dict = json_format.MessageToDict(sent_eval._pb.metrics.struct_value)
    metadata_dict = json_format.MessageToDict(sent_eval._pb.metadata.struct_value)

    allowed_schema_keys = {
        "auRoc",
        "auPrc",
        "logLoss",
        "confidenceMetrics",
        "confusionMatrix",
    }
    assert set(metrics_dict.keys()) <= allowed_schema_keys
    assert metrics_dict["auRoc"] == 0.912
    assert metrics_dict["auPrc"] == 0.874
    assert metrics_dict["logLoss"] == 0.289
    assert len(metrics_dict["confidenceMetrics"]) == 1
    assert metrics_dict["confidenceMetrics"][0]["f1Score"] == 0.84
    assert metadata_dict["raw_metrics"]["champion_roc_auc"] == 0.881
    assert metadata_dict["feature_group_id"] == "fg_1"


def test_storage_local_and_gcs_upload_download(tmp_path):
    """Verifies mdk.util.storage local copy and GCS upload/download helpers."""
    src_file = tmp_path / "source.txt"
    src_file.write_text("hello-mdk", encoding="utf-8")

    local_dest = tmp_path / "nested" / "dest.txt"
    mdk_storage.upload(str(src_file), str(local_dest), mkdir=True)
    assert local_dest.read_text(encoding="utf-8") == "hello-mdk"

    local_dl = tmp_path / "downloaded.txt"
    mdk_storage.download(str(local_dest), str(local_dl))
    assert local_dl.read_text(encoding="utf-8") == "hello-mdk"

    fake_blob = MagicMock()
    fake_bucket = MagicMock()
    fake_bucket.blob.return_value = fake_blob
    fake_client = MagicMock()
    fake_client.bucket.return_value = fake_bucket

    with patch("mdk.util.storage.google.cloud.storage.Client", return_value=fake_client):
        mdk_storage.upload(str(src_file), "gs://my-bucket/folder/obj.txt")
        mdk_storage.download("gs://my-bucket/folder/obj.txt", str(local_dl))

    fake_client.get_bucket.assert_not_called()
    fake_blob.upload_from_filename.assert_called_once_with(str(src_file))
    fake_blob.download_to_filename.assert_called_once_with(str(local_dl))


def test_vertex_monitoring_provider_query_takes_precedence_over_dataset_uri():
    """_build_monitoring_input must prioritize target_dataset_query over target_dataset_uri for windowed batch checks."""
    from mdk.model.monitoring.models import ModelMonitoringConfig, MonitoringAppConfig
    from mdk.model.monitoring.providers.vertex import VertexAIMonitoringProvider

    gcp_cfg = GCPConfig(
        project_id="fedex-mlops",
        region="us-central1",
        pipeline_service_account="sa@fedex-mlops.iam.gserviceaccount.com",
        data_bucket="fedex-mlops-dev-mdk-data",
        pipeline_staging_dir="gs://fedex-mlops-dev-mdk-data/staging",
        artifact_registry_repo="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
        experiment_name="exp",
        deployment_environment="dev",
    )
    mon_cfg = ModelMonitoringConfig(
        target_dataset_uri="bq://fedex-mlops.ml_dataset.canonical_predictions",
        target_dataset_query=(
            "SELECT * FROM `fedex-mlops.ml_dataset.canonical_predictions` "
            "WHERE batch_window_id = 'win-1'"
        ),
        feature_fields_schema_map={"f1": "float"},
    )
    app_cfg = MonitoringAppConfig(gcp=gcp_cfg, monitoring=mon_cfg, environment="dev")

    with patch("mdk.model.monitoring.providers.vertex.vertexai.init"):
        provider = VertexAIMonitoringProvider(config=app_cfg)
    mon_input = provider._build_monitoring_input(
        dataset_uri=mon_cfg.target_dataset_uri,
        query=mon_cfg.target_dataset_query,
    )
    assert getattr(mon_input, "query", None) == mon_cfg.target_dataset_query
    assert not getattr(mon_input, "table_uri", None)

