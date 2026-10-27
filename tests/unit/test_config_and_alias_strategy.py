"""Unit tests for GCPConfig Lite Mode defaults, ModelReferenceConfig, and AliasModelStrategy."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


def test_gcp_config_lite_mode_defaults(tmp_path):
    """GCPConfig should allow Lite Mode without requiring an Expanded Model Registry URL."""
    from mdk.config.shared_models import GCPConfig

    cfg_file = tmp_path / "dev.yml"
    cfg_file.write_text(
        "\n".join(
            [
                'project_id: "fedex-mlops"',
                'region: "us-central1"',
                'pipeline_service_account: "pipeline-sa@fedex-mlops.iam.gserviceaccount.com"',
                'data_bucket: "fedex-mlops-data"',
                'pipeline_staging_dir: "gs://fedex-mlops-data/staging"',
                'artifact_registry_repo: "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo"',
                'experiment_name: "shipment-delay-exp"',
            ]
        )
    )

    cfg = GCPConfig.from_yaml_file(str(cfg_file))
    assert cfg.project_id == "fedex-mlops"
    assert cfg.expanded_model_registry_endpoint == ""
    assert cfg.deployment_environment == "dev"
    assert cfg.bq_dataset_id == "ml_dataset"


def test_model_reference_config_accepts_champion_and_challenger_aliases():
    """ModelReferenceConfig must accept Vertex AI version aliases such as 'champion' and 'challenger'."""
    from mdk.config.shared_models import ModelReferenceConfig

    champion_cfg = ModelReferenceConfig(
        model_name="shipment-delay-predictor",
        model_inference_reference="champion",
        deployment_environment="dev",
    )
    assert champion_cfg.model_inference_reference == "champion"

    challenger_cfg = ModelReferenceConfig(
        model_name="shipment-delay-predictor",
        model_inference_reference="challenger-v2",
        deployment_environment="dev",
    )
    assert challenger_cfg.model_inference_reference == "challenger-v2"


def test_model_reference_config_rejects_invalid_alias():
    """Invalid alias formats (uppercase start, spaces, trailing hyphen) must be rejected."""
    from mdk.config.shared_models import ModelReferenceConfig

    with pytest.raises(ValueError, match="model_inference_reference"):
        ModelReferenceConfig(
            model_name="shipment-delay-predictor",
            model_inference_reference="Invalid Alias!",
            deployment_environment="dev",
        )


def test_alias_model_strategy_resolves_vertex_alias():
    """AliasModelStrategy should resolve 'champion' alias via Vertex AI ModelRegistry in Lite Mode."""
    from mdk.config.shared_models import ModelReferenceConfig
    from mdk.model.registry.providers.factory import ProviderFactory
    from mdk.model.registry.strategies import AliasModelStrategy

    ref_cfg = ModelReferenceConfig(
        model_name="shipment-delay-predictor",
        model_inference_reference="champion",
        deployment_environment="dev",
    )
    strategy = ProviderFactory.ModelRetrievalStrategyFactory.create_strategy(
        model_reference_config=ref_cfg,
        emr_client=None,
    )
    assert isinstance(strategy, AliasModelStrategy)

    fake_parent = MagicMock()
    fake_parent.resource_name = "projects/123/locations/us-central1/models/456"

    fake_version = MagicMock()
    fake_version.version_id = "2"

    fake_vertex_model = MagicMock()
    fake_vertex_model.uri = "gs://fedex-mlops-data/models/456/2"

    with (
        patch("mdk.model.registry.strategies.aiplatform.Model") as mock_model_cls,
        patch("mdk.model.registry.strategies.aiplatform.models.ModelRegistry") as mock_reg_cls,
    ):
        mock_model_cls.list.return_value = [fake_parent]
        mock_model_cls.return_value = fake_vertex_model
        mock_reg_cls.return_value.get_model.return_value = fake_version
        res_name, ver_id = strategy.retrieve_vertex_ai_resource_name_and_version()
        assert res_name == "projects/123/locations/us-central1/models/456"
        assert ver_id == "2"
        mock_reg_cls.return_value.get_model.assert_called_once_with(version="champion")
        assert strategy.retrieve_model_uri() == "gs://fedex-mlops-data/models/456/2"


def test_bigquery_table_identifier_validation_blocks_sql_injection():
    """getDataframeFromBigQuery must reject unvalidated SQL injection strings in table URIs."""
    from mdk.data.db import getDataframeFromBigQuery

    mock_client = MagicMock()
    with pytest.raises(ValueError, match="Invalid BigQuery table identifier"):
        getDataframeFromBigQuery(
            mock_client,
            "bq://fedex-mlops.ml_dataset.shipments` WHERE 1=1; DROP TABLE x; --",
        )
