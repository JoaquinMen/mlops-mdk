"""Unit tests for Feature Store contracts, lineage propagation, and Model Registry metadata."""

from __future__ import annotations

import inspect
import json
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import yaml


def _fake_kfp_artifact(path: str, metadata: dict | None = None) -> SimpleNamespace:
    meta = dict(metadata or {})

    def log_metric(k: str, v: float) -> None:
        meta[k] = float(v)

    def log_confusion_matrix(categories, matrix) -> None:
        _ = (categories, matrix)
        meta["cm_logged"] = 1.0

    return SimpleNamespace(
        path=path,
        uri=path,
        metadata=meta,
        log_metric=log_metric,
        log_confusion_matrix=log_confusion_matrix,
    )


def test_feature_contract_is_domain_agnostic_and_builds_point_in_time_sql():
    from mdk.data.feature_store import (
        FeatureContract,
        attach_kfp_dataset_lineage,
        build_point_in_time_sql,
        fetch_online_features,
        fetch_point_in_time_training_df,
        get_or_create_feature_group,
    )

    with pytest.raises(ValueError, match="source_bq_table"):
        FeatureContract.from_general_config({}, default_project_id="proj")
    with pytest.raises(ValueError, match="timestamp_column"):
        FeatureContract.from_general_config(
            {"preprocessing": {"source_bq_table": "proj.ds.tbl", "target_column": "y"}},
            default_project_id="proj",
        )
    with pytest.raises(ValueError, match="target_column"):
        FeatureContract.from_general_config(
            {"preprocessing": {"source_bq_table": "proj.ds.tbl", "timestamp_column": "ts"}},
            default_project_id="proj",
        )
    with pytest.raises(ValueError, match="feature_group_id"):
        FeatureContract.from_features_config(
            {"source_bq_table": "proj.ds.tbl"}, default_project_id="proj"
        )

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    raw_cfg = yaml.safe_load(
        (repo_root / "models" / "shipment_delay_demo" / "config" / "config.yml").read_text()
    )
    contract = FeatureContract.from_general_config(
        raw_cfg,
        default_project_id="fedex-mlops",
        default_dataset_id="ml_dataset",
    )
    assert contract.feature_group_id == "shipment_delay_demo_fg"
    assert contract.bq_uri == "bq://fedex-mlops.ml_dataset.shipment_delays_train"
    assert contract.entity_id_columns == ["shipment_id"]
    assert contract.feature_timestamp_column == "dispatch_timestamp"
    assert contract.target_column == "is_delayed"
    assert len(contract.features) == 7
    assert len(contract.contract_sha256()) == 64

    contract_alt = FeatureContract.from_features_config(
        {
            "feature_store": {
                "feature_group_id": "shipment_delay_demo_fg",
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

    sql_self = build_point_in_time_sql(contract, limit=500)
    assert "ROW_NUMBER() OVER" in sql_self
    assert "PARTITION BY f.`shipment_id`, f.`dispatch_timestamp`" in sql_self
    assert "LIMIT 500" in sql_self

    sql_asof = build_point_in_time_sql(
        contract,
        entity_observations_table="fedex-mlops.ml_dataset.shipment_events",
    )
    assert "INNER JOIN `fedex-mlops.ml_dataset.shipment_delays_train` AS f" in sql_asof
    assert "ON e.`shipment_id` = f.`shipment_id`" in sql_asof
    assert "AND f.`dispatch_timestamp` <= e.`dispatch_timestamp`" in sql_asof
    assert "WHERE _pit_rn = 1" in sql_asof

    no_entity_contract = contract.model_copy(update={"entity_id_columns": []})
    ds_art = _fake_kfp_artifact("/tmp/train.parquet")
    stamped = attach_kfp_dataset_lineage(ds_art, no_entity_contract, row_count=42)
    assert stamped["row_count"] == 42
    assert ds_art.metadata["feature_contract_sha256"] == no_entity_contract.contract_sha256()
    with pytest.raises(ValueError, match="entity_id_columns"):
        build_point_in_time_sql(no_entity_contract)
    with pytest.raises(ValueError, match="entity_id_columns"):
        get_or_create_feature_group(no_entity_contract, "fedex-mlops", "us-central1")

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

    from google.api_core import exceptions as api_exceptions

    fg_resource = "projects/fedex-mlops/locations/us-central1/featureGroups/shipment_delay_demo_fg"
    fake_fg = MagicMock(name=fg_resource)
    fake_fg.name = fg_resource

    fake_client = MagicMock()
    fake_client.get_feature_group.side_effect = api_exceptions.NotFound("Not found yet")
    fake_client.create_feature_group.return_value.result.return_value = fake_fg
    fake_client.get_feature.side_effect = api_exceptions.NotFound("Feature not yet registered")
    fake_client.create_feature.return_value.result.return_value = MagicMock()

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

    fake_vertex_fs = SimpleNamespace(
        FeatureView=MagicMock(return_value=fake_fv),
    )
    with (
        patch(
            "google.cloud.aiplatform_v1.FeatureRegistryServiceClient",
            return_value=fake_client,
        ),
        patch("vertexai.init"),
        patch.dict(
            "sys.modules",
            {"vertexai.resources.preview": SimpleNamespace(feature_store=fake_vertex_fs)},
        ),
    ):
        fg_res = get_or_create_feature_group(contract, "fedex-mlops", "us-central1")
        online_rows = fetch_online_features(
            project_id="fedex-mlops",
            region="us-central1",
            online_store_name="shipment_delay_demo_online_dev",
            feature_view_id="shipment_delay_demo_view",
            entity_keys=["SHP-1001"],
        )

    create_kwargs = fake_client.create_feature_group.call_args.kwargs
    assert (
        create_kwargs["feature_group"].big_query.time_series.timestamp_column
        == "dispatch_timestamp"
    )
    assert fg_res["feature_group_id"] == "shipment_delay_demo_fg"
    assert fg_res["feature_timestamp_column"] == "dispatch_timestamp"
    assert len(fg_res["registered_features"]) == 7
    assert online_rows == [
        {"entity_id": "SHP-1001", "distance_miles": 512.5, "carrier_tier": "EXPRESS"}
    ]


def test_vertex_feature_store_slot_and_end_to_end_governance_lineage(tmp_path):
    from mdk.util.framework import read_pipeline_slot_contracts
    from scripts.shipment_generator import generate_baseline_shipments
    from templates.evaluation.champion_challenger.component import evaluate
    from templates.preprocessing.vertex_feature_store.component import preprocess as fs_preprocess
    from templates.serving.vertex_online_endpoint.component import serve
    from templates.training.xgboost_sklearn.component import train

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    contracts = read_pipeline_slot_contracts(
        repo_root / "templates" / "pipelines" / "e2e_ct_pipeline" / "pipeline.py"
    )
    sig_params = set(inspect.signature(fs_preprocess.python_func).parameters.keys())
    assert sig_params == contracts["preprocess"]

    synth_df = generate_baseline_shipments(n_rows=320, seed=19)
    gcp_cfg_path = tmp_path / "dev.yml"
    pipe_cfg_path = tmp_path / "pipeline_config.yml"
    gen_cfg_path = tmp_path / "config.yml"

    gcp_cfg_path.write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-data",
                "pipeline_staging_dir": "gs://fedex-mlops-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "shipment-delay-exp",
                "deployment_environment": "dev",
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
                    "source_bq_table": "{project_id}.{bq_dataset_id}.shipment_delays_train",
                    "baseline_bq_table": "{project_id}.{bq_dataset_id}.shipment_delays_baseline",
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
                "feature_store": {
                    "enabled": True,
                    "feature_group_id": "shipment_delay_demo_fg",
                    "source_bq_table": "{project_id}.{bq_dataset_id}.shipment_delays_train",
                    "entity_id_columns": ["shipment_id"],
                    "feature_timestamp_column": "dispatch_timestamp",
                    "register_feature_group_on_run": True,
                },
                "training": {
                    "model_filename": "model.joblib",
                    "hyperparameters": {
                        "n_estimators": 30,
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
                    "stage_challenger_in_registry": True,
                },
                "model_registry": {
                    "serving_container_image_uri": "tabular-serving:latest",
                    "serving_container_ports": [8080],
                    "model_version_aliases": ["champion"],
                    "git_commit_hash": "602764b",
                    "git_branch": "main",
                },
                "deployment": {
                    "endpoint_name": "shipment-delay-endpoint",
                    "machine_type": "n1-standard-2",
                    "min_replica_count": 1,
                    "max_replica_count": 1,
                    "is_primary_deployment": True,
                },
            }
        )
    )

    train_art = _fake_kfp_artifact(str(tmp_path / "train.parquet"))
    val_art = _fake_kfp_artifact(str(tmp_path / "val.parquet"))
    test_art = _fake_kfp_artifact(str(tmp_path / "test.parquet"))
    baseline_file = tmp_path / "baseline_uri.txt"

    fake_bq = MagicMock()
    fake_bq.query.return_value.to_dataframe.return_value = synth_df

    with (
        patch(
            "templates.preprocessing.vertex_feature_store.component.bigquery.Client",
            return_value=fake_bq,
        ),
        patch(
            "templates.preprocessing.vertex_feature_store.component.get_or_create_feature_group",
            return_value={"feature_group_id": "shipment_delay_demo_fg", "created": False},
        ) as mock_sync_fg,
    ):
        fs_preprocess.python_func(
            gcp_config_filename=str(gcp_cfg_path),
            pipeline_config_filename=str(pipe_cfg_path),
            general_config_filename=str(gen_cfg_path),
            train_dataset=train_art,
            val_dataset=val_art,
            test_dataset=test_art,
            baseline_dataset_uri=str(baseline_file),
        )

    mock_sync_fg.assert_called_once()
    assert train_art.metadata["feature_group_id"] == "shipment_delay_demo_fg"
    assert train_art.metadata["source_bq_uri"] == "bq://fedex-mlops.ml_dataset.shipment_delays_train"
    assert train_art.metadata["slot_template"] == "vertex_feature_store"
    assert len(train_art.metadata["feature_contract_sha256"]) == 64

    model_dir = tmp_path / "model_out"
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

    scalar_art = _fake_kfp_artifact(str(tmp_path / "scalars.json"))
    cls_art = _fake_kfp_artifact(str(tmp_path / "cls.json"))
    blessed_file = tmp_path / "is_blessed.txt"
    staged_calls = []

    def fake_stage_upload(config, artifact_folder_uri, **kwargs):
        _ = (artifact_folder_uri, kwargs)
        staged_calls.append(
            {
                "aliases": list(config.metadata.vertex_mr.model_version_aliases or []),
                "is_default_version": config.metadata.vertex_mr.is_default_version,
            }
        )
        return "projects/123/locations/us-central1/models/777@2"

    fake_stage_eval_client = MagicMock()
    fake_stage_eval_client.import_model_evaluation.return_value = SimpleNamespace(
        name="projects/123/locations/us-central1/models/777/evaluations/eval-stage-2"
    )

    with (
        patch(
            "mdk.model.registry.get_model_uri_for_inference",
            side_effect=ValueError("Cold start"),
        ),
        patch("mdk.model.registry.upload_model", side_effect=fake_stage_upload),
        patch(
            "google.cloud.aiplatform_v1.ModelServiceClient",
            return_value=fake_stage_eval_client,
        ),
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
    assert scalar_art.metadata["feature_group_id"] == "shipment_delay_demo_fg"
    assert staged_calls == [{"aliases": ["challenger"], "is_default_version": False}]
    assert scalar_art.metadata["staged_challenger_resource_name"] == "projects/123/locations/us-central1/models/777@2"
    fake_stage_eval_client.import_model_evaluation.assert_called_once()
    stage_eval_kwargs = fake_stage_eval_client.import_model_evaluation.call_args.kwargs
    assert stage_eval_kwargs["parent"] == "projects/123/locations/us-central1/models/777@2"

    reg_model_art = _fake_kfp_artifact(str(tmp_path / "reg_model"))
    serving_target_art = _fake_kfp_artifact(str(tmp_path / "serving_target"))
    fake_eval_client = MagicMock()
    fake_eval_client.import_model_evaluation.return_value = SimpleNamespace(
        name="projects/123/locations/us-central1/models/777/evaluations/eval-901"
    )

    with (
        patch(
            "mdk.model.registry.upload_model",
            return_value="projects/123/locations/us-central1/models/777@3",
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

    from google.protobuf import json_format

    fake_eval_client.import_model_evaluation.assert_called_once()
    champ_eval_kwargs = fake_eval_client.import_model_evaluation.call_args.kwargs
    assert champ_eval_kwargs["parent"] == "projects/123/locations/us-central1/models/777@3"
    champ_metrics_dict = json_format.MessageToDict(
        champ_eval_kwargs["model_evaluation"]._pb.metrics.struct_value
    )
    assert set(champ_metrics_dict.keys()) == {
        "auRoc",
        "auPrc",
        "logLoss",
        "confidenceMetrics",
        "confusionMatrix",
    }
    assert len(champ_metrics_dict["confidenceMetrics"]) == 21
    assert len(champ_metrics_dict["confusionMatrix"]["rows"]) == 2
    # ImportModelEvaluation expects each row as {"dataItemCounts": [...]}.
    assert all(
        set(row) == {"dataItemCounts"} and len(row["dataItemCounts"]) == 2
        for row in champ_metrics_dict["confusionMatrix"]["rows"]
    )
    assert (
        reg_model_art.metadata["model_evaluation_resource_name"]
        == "projects/123/locations/us-central1/models/777/evaluations/eval-901"
    )
    card_path = model_dir / "model_card.json"
    assert card_path.is_file()
    card_doc = json.loads(card_path.read_text(encoding="utf-8"))
    assert card_doc["schema_version"] == "1.0.0"
    assert card_doc["model_details"]["pipeline_job_id"] == "shipment-delay-run-42"
    assert card_doc["model_details"]["git_branch"] == "main"
    assert card_doc["model_details"]["version_aliases"] == ["champion"]
    assert card_doc["feature_store_lineage"]["feature_group_id"] == "shipment_delay_demo_fg"
    assert "roc_auc" in card_doc["evaluation_metrics"]


def test_cli_clone_reroots_feature_store_ids_and_infra_derives_tf_var(tmp_path, monkeypatch):
    import shutil

    from mdk.cli.infra import build_feature_store_tf_var
    from mdk.cli.init import init

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    shutil.copytree(
        repo_root / "models" / "shipment_delay_demo",
        tmp_path / "models" / "shipment_delay_demo",
        ignore=shutil.ignore_patterns(".build", "__pycache__"),
    )
    monkeypatch.chdir(tmp_path)

    cloned_dir = init(model_name="customs_clearance_eta", from_model="shipment_delay_demo")
    cloned_cfg = yaml.safe_load((cloned_dir / "config" / "config.yml").read_text())
    assert cloned_cfg["feature_store"]["feature_group_id"] == "customs_clearance_eta_fg"
    assert cloned_cfg["feature_store"]["online_store_name"] == "customs_clearance_eta_online"
    assert cloned_cfg["feature_store"]["feature_view_id"] == "customs_clearance_eta_view"

    tf_var = build_feature_store_tf_var(
        model_dir=cloned_dir,
        project_id="fedex-mlops",
        dataset_id="ml_dataset",
        environment="dev",
    )
    assert tf_var is not None and tf_var.startswith("-var=feature_store_config=")
    parsed_tf = json.loads(tf_var.removeprefix("-var=feature_store_config="))
    assert parsed_tf["enabled"] is True
    assert parsed_tf["feature_group_id"] == "customs_clearance_eta_fg"
    assert parsed_tf["source_table_id"] == "shipment_delays_train"
    assert len(parsed_tf["features"]) == 7

    cloned_cfg["feature_store"]["enabled"] = False
    (cloned_dir / "config" / "config.yml").write_text(yaml.safe_dump(cloned_cfg))
    assert build_feature_store_tf_var(cloned_dir, project_id="fedex-mlops") is None

    tf_dir = repo_root / "infra" / "terraform-lite"
    fs_tf = (tf_dir / "feature_store.tf").read_text(encoding="utf-8")
    vars_tf = (tf_dir / "variables.tf").read_text(encoding="utf-8")
    locals_tf = (tf_dir / "locals.tf").read_text(encoding="utf-8")

    assert 'resource "google_vertex_ai_feature_group" "mdk_feature_group"' in fs_tf
    assert 'resource "google_vertex_ai_feature_group_feature" "mdk_features"' in fs_tf
    assert 'resource "google_vertex_ai_feature_online_store" "mdk_online_store"' in fs_tf
    assert 'resource "google_vertex_ai_feature_online_store_featureview" "mdk_feature_view"' in fs_tf
    assert "datalineage.googleapis.com" in locals_tf
    assert "dataplex.googleapis.com" in locals_tf
    for forbidden_demo_token in ("shipment_id", "is_delayed", "carrier_tier", "shipment_delays_fg"):
        assert forbidden_demo_token not in fs_tf
        assert forbidden_demo_token not in vars_tf
