"""Unit tests for Native Vertex AI Feature Store (`ADR-006`) and Governance & Lineage (`GOV-01`..`GOV-04`)."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import yaml


def _fake_kfp_artifact(path: str, metadata: dict | None = None) -> SimpleNamespace:
    meta = dict(metadata or {})

    def log_metric(k: str, v: float) -> None:
        meta[k] = float(v)

    def log_confusion_matrix(categories, matrix) -> None:
        meta["cm_logged"] = 1.0

    return SimpleNamespace(
        path=path,
        uri=path,
        metadata=meta,
        log_metric=log_metric,
        log_confusion_matrix=log_confusion_matrix,
    )


def test_feature_contract_from_general_and_features_config_and_sha256():
    """Verifies FeatureContract parsesshipment_delay_demo config.yml, computes deterministic SHA-256, and builds AS-OF SQL."""
    from mdk.data.feature_store import (
        FeatureContract,
        attach_kfp_dataset_lineage,
        build_point_in_time_sql,
        fetch_online_features,
        fetch_point_in_time_training_df,
        get_or_create_feature_group,
    )

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    raw_cfg = yaml.safe_load(
        (repo_root / "models" / "shipment_delay_demo" / "config" / "config.yml").read_text()
    )
    raw_cfg["preprocessing"]["source_bq_table"] = "fedex-mlops.ml_dataset.shipment_delays_train"
    raw_cfg["feature_store"]["source_bq_table"] = "fedex-mlops.ml_dataset.shipment_delays_train"

    contract = FeatureContract.from_general_config(
        raw_cfg,
        default_project_id="fedex-mlops",
        default_dataset_id="ml_dataset",
    )
    assert contract.feature_group_id == "shipment_delays_fg"
    assert contract.bq_uri == "bq://fedex-mlops.ml_dataset.shipment_delays_train"
    assert contract.entity_id_columns == ["shipment_id"]
    assert contract.feature_timestamp_column == "dispatch_timestamp"
    assert contract.target_column == "is_delayed"
    assert len(contract.features) == 7
    assert len(contract.contract_sha256()) == 64

    # Re-ordered feature specs must produce identical SHA-256 contract digest
    contract_alt = FeatureContract.from_features_config(
        {
            "feature_store": {
                "feature_group_id": "shipment_delays_fg",
                "source_bq_table": "shipment_delays_train",
                "entity_id_columns": ["shipment_id"],
                "feature_timestamp_column": "dispatch_timestamp",
                "target_column": "is_delayed",
            },
            "features": [f.model_dump() for f in reversed(contract.features)],
        },
        default_project_id="fedex-mlops",
        default_dataset_id="ml_dataset",
    )
    assert contract.contract_sha256() == contract_alt.contract_sha256()

    # Point-in-time AS OF SQL generation (both self-dedup and entity observation table join)
    sql_self = build_point_in_time_sql(contract, limit=500)
    assert "ROW_NUMBER() OVER" in sql_self
    assert "PARTITION BY f.`shipment_id`, f.`dispatch_timestamp`" in sql_self
    assert "LIMIT 500" in sql_self

    sql_asof = build_point_in_time_sql(
        contract,
        entity_observations_table="fedex-mlops.ml_dataset.shipment_events",
    )
    assert "INNER JOIN `fedex-mlops.ml_dataset.shipment_delays_train` AS f" in sql_asof
    assert "f.`dispatch_timestamp` <= e.`dispatch_timestamp`" in sql_asof
    assert "WHERE _pit_rn = 1" in sql_asof

    # Verify fetch_point_in_time_training_df sorts chronologically
    fake_bq = MagicMock()
    fake_bq.query.return_value.to_dataframe.return_value = pd.DataFrame(
        {
            "shipment_id": ["S2", "S1"],
            "dispatch_timestamp": pd.to_datetime(["2026-02-02T00:00:00Z", "2026-02-01T00:00:00Z"]),
            "distance_miles": [400.0, 200.0],
            "is_delayed": [1, 0],
        }
    )
    pit_df = fetch_point_in_time_training_df(fake_bq, contract)
    assert list(pit_df["shipment_id"]) == ["S1", "S2"]

    # Verify get_or_create_feature_group and fetch_online_features with mocked vertexai preview SDK
    fake_fg = MagicMock()
    fake_fg.resource_name = "projects/fedex-mlops/locations/us-central1/featureGroups/shipment_delays_fg"
    fake_fg.get_feature.side_effect = Exception("Feature not yet registered")

    fake_fv = MagicMock()
    fake_fv_resp = MagicMock()
    fake_fv_resp.to_dict.return_value = {
        "data": {
            "key_values": {
                "features": [
                    {"name": "distance_miles", "value": {"double_value": 512.5}},
                    {"name": "carrier_tier", "value": {"string_value": "EXPRESS"}},
                ]
            }
        }
    }
    fake_fv.read.return_value = fake_fv_resp

    fake_fs_mod = SimpleNamespace(
        FeatureGroup=MagicMock(side_effect=Exception("Not found")),
        FeatureView=MagicMock(return_value=fake_fv),
    )
    fake_fs_mod.FeatureGroup.create = MagicMock(return_value=fake_fg)

    with (
        patch("vertexai.init"),
        patch.dict(
            "sys.modules",
            {"vertexai.resources.preview": SimpleNamespace(feature_store=fake_fs_mod)},
        ),
    ):
        fg_summary = get_or_create_feature_group(
            contract=contract,
            project_id="fedex-mlops",
            region="us-central1",
        )
        online_rows = fetch_online_features(
            project_id="fedex-mlops",
            region="us-central1",
            online_store_name="mdk_shipment_online_store",
            feature_view_id="shipment_delays_fv",
            entity_keys=["SHP-00001"],
        )

    assert fg_summary["created"] is True
    assert fg_summary["feature_group_id"] == "shipment_delays_fg"
    assert len(fg_summary["registered_features"]) == 7
    assert fake_fg.create_feature.call_count == 7
    assert online_rows == [
        {
            "entity_id": "SHP-00001",
            "distance_miles": 512.5,
            "carrier_tier": "EXPRESS",
        }
    ]

    # Verify attach_kfp_dataset_lineage stamps GOV-01 & GOV-02 metadata
    art = _fake_kfp_artifact("/tmp/train.parquet")
    attach_kfp_dataset_lineage(art, contract, row_count=840, extra_metadata={"split": "train"})
    assert art.metadata["feature_group_id"] == "shipment_delays_fg"
    assert art.metadata["source_bq_uri"] == "bq://fedex-mlops.ml_dataset.shipment_delays_train"
    assert art.metadata["feature_contract_sha256"] == contract.contract_sha256()
    assert art.metadata["point_in_time_correct"] is True
    assert art.metadata["dataplex_lineage_enabled"] is True
    assert art.metadata["row_count"] == 840


def test_vertex_feature_store_preprocess_slot_and_governance_lineage_chain(tmp_path):
    """Verifies vertex_feature_store preprocess slot, evaluate Challenger staging, and serve Evaluation + Model Card."""
    from scripts.shipment_generator import generate_baseline_shipments
    from templates.evaluation.champion_challenger.component import evaluate
    from templates.preprocessing.vertex_feature_store.component import (
        preprocess as fs_preprocess,
    )
    from templates.serving.vertex_online_endpoint.component import serve
    from templates.training.xgboost_sklearn.component import train

    repo_root = pathlib.Path(__file__).resolve().parents[2]

    # Ensure vertex_feature_store preprocess slot satisfies mdk validate SLOT_CONTRACTS["preprocess"]
    import inspect

    from mdk.cli.validate import SLOT_CONTRACTS

    params = set(inspect.signature(fs_preprocess.python_func).parameters.keys())
    assert SLOT_CONTRACTS["preprocess"].issubset(params)

    gcp_cfg_path = tmp_path / "dev.yml"
    pipe_cfg_path = tmp_path / "pipeline_config.yml"
    gen_cfg_path = tmp_path / "config.yml"

    gcp_cfg_path.write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-dev-mdk-data",
                "pipeline_staging_dir": "gs://fedex-mlops-dev-mdk-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "shipment-delay-dev",
                "deployment_environment": "dev",
                "bq_dataset_id": "ml_dataset",
            }
        )
    )
    pipe_cfg_path.write_text(yaml.safe_dump({"lite": True, "components": {}}))

    demo_cfg = yaml.safe_load(
        (repo_root / "models" / "shipment_delay_demo" / "config" / "config.yml").read_text()
    )
    demo_cfg["feature_store"]["register_feature_group_on_run"] = True
    demo_cfg["evaluation"]["stage_challenger_in_registry"] = True
    gen_cfg_path.write_text(yaml.safe_dump(demo_cfg))

    raw_df = generate_baseline_shipments(n_rows=300, seed=21)
    train_art = _fake_kfp_artifact(str(tmp_path / "train.parquet"))
    val_art = _fake_kfp_artifact(str(tmp_path / "val.parquet"))
    test_art = _fake_kfp_artifact(str(tmp_path / "test.parquet"))
    baseline_uri_file = tmp_path / "baseline_uri.txt"

    mock_bq = MagicMock()
    mock_bq.query.return_value.to_dataframe.return_value = raw_df

    with (
        patch("google.cloud.bigquery.Client", return_value=mock_bq),
        patch(
            "templates.preprocessing.vertex_feature_store.component.get_or_create_feature_group",
            return_value={"feature_group_id": "shipment_delays_fg", "created": True},
        ) as mock_reg_fg,
    ):
        fs_preprocess.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(pipe_cfg_path),
            general_config_filename=str(gen_cfg_path),
            train_dataset=train_art,
            val_dataset=val_art,
            test_dataset=test_art,
            baseline_dataset_uri=str(baseline_uri_file),
        )

    mock_reg_fg.assert_called_once()
    assert train_art.metadata["feature_group_id"] == "shipment_delays_fg"
    assert train_art.metadata["slot_template"] == "vertex_feature_store"
    assert test_art.metadata["source_bq_uri"] == "bq://fedex-mlops.ml_dataset.shipment_delays_train"

    # Train model
    model_dir = tmp_path / "trained_model"
    model_dir.mkdir()
    model_art = _fake_kfp_artifact(str(model_dir))
    train.python_func(
        gcp_config_filename=str(gcp_cfg_path),
        pipeline_config_filename=str(pipe_cfg_path),
        general_config_filename=str(gen_cfg_path),
        train_dataset=train_art,
        val_dataset=val_art,
        trained_model=model_art,
        train_metrics=_fake_kfp_artifact(str(tmp_path / "tm.json")),
    )

    # Evaluate Challenger: verify lineage propagates to scalar_metrics & Challenger is staged with is_default_version=False
    scalar_art = _fake_kfp_artifact(str(tmp_path / "scalars.json"))
    cls_art = _fake_kfp_artifact(str(tmp_path / "cls.json"))
    blessed_file = tmp_path / "is_blessed.txt"
    staged_calls = []

    def fake_stage_upload(config, artifact_folder_uri, **kwargs):
        staged_calls.append(
            {
                "aliases": list(config.metadata.vertex_mr.model_version_aliases or []),
                "is_default_version": config.metadata.vertex_mr.is_default_version,
            }
        )
        return "projects/123/locations/us-central1/models/777@2"

    with (
        patch(
            "mdk.model.registry.get_model_uri_for_inference",
            side_effect=ValueError("Cold start"),
        ),
        patch("mdk.model.registry.upload_model", side_effect=fake_stage_upload),
    ):
        evaluate.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(pipe_cfg_path),
            general_config_filename=str(gen_cfg_path),
            trained_model=model_art,
            test_dataset=test_art,
            scalar_metrics=scalar_art,
            classification_metrics=cls_art,
            is_blessed=str(blessed_file),
        )

    assert blessed_file.read_text() == "true"
    assert scalar_art.metadata["feature_group_id"] == "shipment_delays_fg"
    assert scalar_art.metadata["source_bq_uri"] == "bq://fedex-mlops.ml_dataset.shipment_delays_train"
    assert staged_calls == [{"aliases": ["challenger"], "is_default_version": False}]
    assert scalar_art.metadata["staged_challenger_resource_name"] == "projects/123/locations/us-central1/models/777@2"

    # Serve blessed Challenger: verify GOV-03 ModelServiceClient.import_model_evaluation + GOV-04 model_card.json upload
    reg_model_art = _fake_kfp_artifact(str(tmp_path / "reg_model"))
    serving_target_art = _fake_kfp_artifact(str(tmp_path / "serving_target"))

    fake_eval_client = MagicMock()
    fake_eval_client.import_model_evaluation.return_value = SimpleNamespace(
        name="projects/123/locations/us-central1/models/777/evaluations/eval-901"
    )

    with (
        patch(
            "mdk.model.registry.upload_model",
            return_value="projects/123/locations/us-central1/models/777",
        ),
        patch(
            "mdk.model.deployment.deploy_model",
            return_value="projects/123/locations/us-central1/endpoints/888",
        ),
        patch(
            "google.cloud.aiplatform_v1.ModelServiceClient",
            return_value=fake_eval_client,
        ),
    ):
        serve.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(pipe_cfg_path),
            general_config_filename=str(gen_cfg_path),
            pipeline_job_name="shipment-delay-run-42",
            trained_model=model_art,
            scalar_metrics=scalar_art,
            registered_model=reg_model_art,
            serving_target=serving_target_art,
        )

    fake_eval_client.import_model_evaluation.assert_called_once()
    assert (
        reg_model_art.metadata["model_evaluation_resource_name"]
        == "projects/123/locations/us-central1/models/777/evaluations/eval-901"
    )
    card_path = model_dir / "model_card.json"
    assert card_path.is_file()
    card_doc = json.loads(card_path.read_text(encoding="utf-8"))
    assert card_doc["governance_controls"] == ["GOV-01", "GOV-02", "GOV-03", "GOV-04"]
    assert card_doc["model_details"]["pipeline_job_id"] == "shipment-delay-run-42"
    assert card_doc["model_details"]["version_aliases"] == ["champion"]
    assert card_doc["feature_store_lineage"]["feature_group_id"] == "shipment_delays_fg"
    assert "roc_auc" in card_doc["evaluation_metrics"]


def test_terraform_feature_store_resources_present():
    """Verifies infra/terraform-lite/feature_store.tf defines zero-copy FeatureGroup, Features, and OnlineStore."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    tf_dir = repo_root / "infra" / "terraform-lite"
    fs_tf = (tf_dir / "feature_store.tf").read_text(encoding="utf-8")
    locals_tf = (tf_dir / "locals.tf").read_text(encoding="utf-8")

    assert 'resource "google_vertex_ai_feature_group" "mdk_feature_group"' in fs_tf
    assert 'resource "google_vertex_ai_feature_group_feature" "mdk_features"' in fs_tf
    assert 'resource "google_vertex_ai_feature_online_store" "mdk_online_store"' in fs_tf
    assert 'resource "google_vertex_ai_feature_online_store_featureview" "mdk_feature_view"' in fs_tf
    assert "datalineage.googleapis.com" in locals_tf
    assert "dataplex.googleapis.com" in locals_tf
