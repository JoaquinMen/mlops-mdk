"""Unit tests for the Plug-and-Play BQ-Native MLOps Level 2 Recipe."""
import copy
import pathlib
import pytest
import yaml

import sys

RECIPE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(RECIPE_ROOT) not in sys.path:
  sys.path.insert(0, str(RECIPE_ROOT))

import bqml_recipe  # noqa: E402


def test_default_config_validates_and_renders():
  cfg = bqml_recipe.load_and_validate_config(RECIPE_ROOT / "config.yaml")
  rendered = bqml_recipe.render_sql_files(cfg)
  assert "01_mlops_tables.sql" in rendered
  assert "02_procedures.sql" in rendered
  assert "sp_run_training_pipeline" in rendered["02_procedures.sql"]
  assert "sp_monitor_and_continuous_train" in rendered["02_procedures.sql"]
  assert "ML.VALIDATE_DATA_SKEW" in rendered["02_procedures.sql"]
  assert "ML.VALIDATE_DATA_DRIFT" in rendered["02_procedures.sql"]
  assert "MODEL_REGISTRY = 'VERTEX_AI'" in rendered["02_procedures.sql"]


def test_global_location_rejected(tmp_path):
  cfg = yaml.safe_load((RECIPE_ROOT / "config.yaml").read_text(encoding="utf-8"))
  bad = copy.deepcopy(cfg)
  bad["environment"]["location"] = "global"
  bad_file = tmp_path / "bad_config.yaml"
  bad_file.write_text(yaml.safe_dump(bad), encoding="utf-8")
  with pytest.raises(bqml_recipe.RecipeConfigError, match="never 'global'"):
    bqml_recipe.load_and_validate_config(bad_file)


def test_sql_injection_identifier_rejected(tmp_path):
  cfg = yaml.safe_load((RECIPE_ROOT / "config.yaml").read_text(encoding="utf-8"))
  bad = copy.deepcopy(cfg)
  bad["model"]["name"] = "model`; DROP TABLE x; --"
  bad_file = tmp_path / "bad_ident.yaml"
  bad_file.write_text(yaml.safe_dump(bad), encoding="utf-8")
  with pytest.raises(bqml_recipe.RecipeConfigError, match="Invalid SQL/resource identifier"):
    bqml_recipe.load_and_validate_config(bad_file)


def test_detect_exported_artifact_format():
  tf_clean = [
      "prefix/model/saved_model.pb",
      "prefix/model/variables/variables.index",
      "prefix/model/assets/origin_hub.txt",
  ]
  assert bqml_recipe.detect_exported_artifact_format(tf_clean) == ("TENSORFLOW", False)

  tf_split = tf_clean + ["prefix/model/transform/saved_model.pb"]
  assert bqml_recipe.detect_exported_artifact_format(tf_split) == ("TENSORFLOW", True)

  xgb_clean = ["prefix/model/model.bst", "prefix/model/xgboost_model_config.json"]
  assert bqml_recipe.detect_exported_artifact_format(xgb_clean) == ("XGBOOST", False)

  onnx_clean = ["prefix/model/classifier.onnx"]
  assert bqml_recipe.detect_exported_artifact_format(onnx_clean) == ("ONNX", False)


def test_normalized_scoring_view_handles_native_tf_and_xgboost():
  native_sql = bqml_recipe.build_normalized_scoring_view_sql(
      project_id="p",
      dataset_id="d",
      view_name="vw_champ",
      model_fqn="p.d.m_champion",
      source_table_fqn="p.d.serving",
      id_col="shipment_id",
      feature_cols=["f1", "f2"],
      target_col="is_delayed",
      scoring_mode="NATIVE",
  )
  assert "UNNEST(predicted_is_delayed_probs)" in native_sql

  imported_tf_sql = bqml_recipe.build_normalized_scoring_view_sql(
      project_id="p",
      dataset_id="d",
      view_name="vw_imp_tf",
      model_fqn="p.d.m_imported_tf",
      source_table_fqn="p.d.serving",
      id_col="shipment_id",
      feature_cols=["f1", "f2"],
      target_col="is_delayed",
      scoring_mode="TENSORFLOW",
  )
  assert "UNNEST(is_delayed_values)" in imported_tf_sql
  assert "SAFE_CAST(predicted_is_delayed AS INT64)" in imported_tf_sql

  imported_xgb_sql = bqml_recipe.build_normalized_scoring_view_sql(
      project_id="p",
      dataset_id="d",
      view_name="vw_imp_xgb",
      model_fqn="p.d.m_imported_xgb",
      source_table_fqn="p.d.serving",
      id_col="shipment_id",
      feature_cols=["f1", "f2"],
      target_col="is_delayed",
      scoring_mode="XGBOOST",
      xgb_pos_class_index=0,
  )
  assert "raw_xgb_probs[OFFSET(0)]" in imported_xgb_sql
  assert "CAST(f1 AS FLOAT64)" in imported_xgb_sql


def test_import_cli_parser_supports_custom_scoring_source_and_parity_ref():
  parser = bqml_recipe.build_parser()
  args = parser.parse_args([
      "import",
      "--gcs-uri",
      "gs://my-bucket/bqml-artifacts/m/exp_1",
      "--scoring-source-table",
      "proj.ds.vw_numeric_serving",
      "--reference-score-view",
      "proj.ds.vw_score_xgb_native",
      "--verify-parity",
  ])
  assert args.scoring_source_table == "proj.ds.vw_numeric_serving"
  assert args.reference_score_view == "proj.ds.vw_score_xgb_native"
  assert args.verify_parity is True


def test_dts_update_transfer_config_request_marshals_field_mask():
  from google.cloud import bigquery_datatransfer_v1
  from google.protobuf import field_mask_pb2

  req = bigquery_datatransfer_v1.UpdateTransferConfigRequest({
      "transfer_config": bigquery_datatransfer_v1.TransferConfig(name="projects/p/locations/us-east4/transferConfigs/1"),
      "update_mask": field_mask_pb2.FieldMask(paths=["params", "schedule", "disabled", "schedule_options"]),
      "service_account_name": "runner@p.iam.gserviceaccount.com",
  })
  assert list(req.update_mask.paths) == ["params", "schedule", "disabled", "schedule_options"]


def test_resolve_credentials_omits_quota_project_id_for_wif(monkeypatch):
  called = {}

  def fake_default(**kwargs):
    called.update(kwargs)
    return ("fake-creds", "fedex-mlops")

  monkeypatch.delenv("BQML_GCLOUD_ACCOUNT", raising=False)
  monkeypatch.setattr(bqml_recipe.google.auth, "default", fake_default)
  creds = bqml_recipe.resolve_credentials("fedex-mlops")
  assert creds == "fake-creds"
  assert "quota_project_id" not in called



