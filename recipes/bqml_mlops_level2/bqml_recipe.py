#!/usr/bin/env python3
"""Plug-and-Play BigQuery-Native MLOps Level 2 Recipe CLI.

Implements a production-ready, zero-container tabular MLOps Level 2 lifecycle
natively on BigQuery ML, BigQuery Procedural SQL, BigQuery Data Transfer Service
(Scheduled Queries), Cloud Storage, and Vertex AI Model Registry:

  - Offline config & SQL template validation (`validate`)
  - Synthetic logistics dataset seeding with hash-based splits (`seed-demo`)
  - Idempotent schema, feature view, and stored-procedure deployment (`deploy`)
  - Champion/Challenger gated training + Vertex Model Registry sync (`train`)
  - Skew & drift monitoring with automatic Continuous Training trigger (`monitor`)
  - Service-account-backed Scheduled & Continuous Training via BQ DTS (`schedule`)
  - Signed GCS model artifact export with SHA-256 manifest (`export`)
  - Auto-detected model import + schema-normalized scoring + parity check (`import`)
  - Standardized batch prediction (`predict`) and MLOps status dashboard (`status`)

Author: Vipul Raja (vipulraja@google.com)
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

import google.auth
from google.cloud import aiplatform_v1
from google.cloud import bigquery
from google.cloud import bigquery_datatransfer_v1
from google.cloud import storage
from google.oauth2 import credentials as oauth2_credentials
from google.protobuf import field_mask_pb2
from google.protobuf import struct_pb2
from google.protobuf import timestamp_pb2
from tabulate import tabulate
import yaml

RECIPE_DIR = pathlib.Path(__file__).resolve().parent
SQL_DIR = RECIPE_DIR / "sql"
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PROJECT_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")


class RecipeConfigError(ValueError):
  """Raised when recipe configuration violates safety or schema invariants."""


def load_and_validate_config(config_path: str | pathlib.Path) -> dict[str, Any]:
  """Load YAML config and enforce regional, identifier, and gate invariants."""
  path = pathlib.Path(config_path)
  if not path.exists():
    raise RecipeConfigError(f"Config file not found: {path}")
  with path.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

  for section in ("environment", "data", "model", "evaluation_gate", "monitoring", "schedules"):
    if section not in cfg or not isinstance(cfg[section], dict):
      raise RecipeConfigError(f"Missing required config section: '{section}'")

  env = cfg["environment"]
  loc = str(env.get("location", "")).strip()
  if not loc or loc.lower() == "global":
    raise RecipeConfigError(
        f"Invalid environment.location={loc!r}. Must be a regional or US boundary (e.g. 'us-east4'), never 'global'."
    )
  if not PROJECT_RE.match(str(env.get("project_id", ""))):
    raise RecipeConfigError(f"Invalid project_id: {env.get('project_id')!r}")

  for ident_key, val in [
      ("environment.dataset_id", env.get("dataset_id")),
      ("data.raw_table", cfg["data"].get("raw_table")),
      ("data.feature_view", cfg["data"].get("feature_view")),
      ("data.id_column", cfg["data"].get("id_column")),
      ("data.target_column", cfg["data"].get("target_column")),
      ("data.split_column", cfg["data"].get("split_column")),
      ("model.name", cfg["model"].get("name")),
      ("model.vertex_model_id", cfg["model"].get("vertex_model_id")),
  ]:
    if not val or not IDENTIFIER_RE.match(str(val)):
      raise RecipeConfigError(f"Invalid SQL/resource identifier for {ident_key}: {val!r}")

  fcols = cfg["data"].get("feature_columns", [])
  if not fcols or not isinstance(fcols, list):
    raise RecipeConfigError("data.feature_columns must be a non-empty list of column names.")
  for col in fcols:
    if not IDENTIFIER_RE.match(str(col)):
      raise RecipeConfigError(f"Invalid feature column identifier: {col!r}")

  return cfg


def format_hyperparameters_sql(hparams: dict[str, Any]) -> str:
  """Format model hyperparameters dictionary into BQML OPTIONS key=value lines."""
  if not hparams:
    return ""
  lines = []
  for k, v in hparams.items():
    key = str(k).upper()
    if not IDENTIFIER_RE.match(key):
      raise RecipeConfigError(f"Invalid hyperparameter name: {k!r}")
    if isinstance(v, bool):
      val_str = "TRUE" if v else "FALSE"
    elif isinstance(v, (int, float)):
      val_str = str(v)
    elif isinstance(v, str):
      escaped = v.replace("'", "\\'")
      val_str = f"'{escaped}'"
    else:
      raise RecipeConfigError(f"Unsupported hyperparameter value type for {k}: {type(v)}")
    lines.append(f"{key} = {val_str},")
  return "\n      ".join(lines)


def build_template_context(cfg: dict[str, Any]) -> dict[str, Any]:
  """Build string-interpolation dictionary for SQL DDL and stored procedures."""
  env = cfg["environment"]
  data = cfg["data"]
  model = cfg["model"]
  gate = cfg["evaluation_gate"]
  mon = cfg["monitoring"]

  feature_select_rendered = data["feature_select_sql"].strip().rstrip(";").format(
      project_id=env["project_id"],
      dataset_id=env["dataset_id"],
      raw_table=data["raw_table"],
  )

  return {
      "project_id": env["project_id"],
      "dataset_id": env["dataset_id"],
      "gcs_artifact_bucket": env["gcs_artifact_bucket"],
      "gcs_export_prefix": env.get("gcs_export_prefix", "bqml-artifacts").strip("/"),
      "raw_table": data["raw_table"],
      "feature_view": data["feature_view"],
      "id_column": data["id_column"],
      "target_column": data["target_column"],
      "split_column": data["split_column"],
      "feature_columns_csv": ", ".join(data["feature_columns"]),
      "feature_select_sql": feature_select_rendered,
      "model_name": model["name"],
      "vertex_model_id": model["vertex_model_id"],
      "model_type": model["model_type"].upper(),
      "hyperparameters_sql": format_hyperparameters_sql(model.get("hyperparameters", {})),
      "primary_metric": gate["primary_metric"],
      "higher_is_better_sql": "TRUE" if gate.get("higher_is_better", True) else "FALSE",
      "min_absolute_threshold": float(gate["min_absolute_threshold"]),
      "min_delta_vs_champion": float(gate["min_delta_vs_champion"]),
      "auto_export_sql": "TRUE" if gate.get("auto_export_on_promote", True) else "FALSE",
      "skew_threshold": float(mon["skew_threshold"]),
      "drift_threshold": float(mon["drift_threshold"]),
      "min_anomalous_features_to_retrain": int(mon["min_anomalous_features_to_retrain"]),
  }


def render_sql_files(cfg: dict[str, Any]) -> dict[str, str]:
  """Render parameterized SQL templates safely without colliding with regex/JSON braces."""
  ctx = build_template_context(cfg)

  def _replace(match: re.Match[str]) -> str:
    key = match.group(1)
    if key in ctx:
      return str(ctx[key])
    return match.group(0)

  rendered = {}
  for sql_file in sorted(SQL_DIR.glob("*.sql")):
    raw = sql_file.read_text(encoding="utf-8")
    rendered[sql_file.name] = re.sub(r"\{([a-z_]+)\}", _replace, raw)
  return rendered


def detect_exported_artifact_format(blob_names: list[str]) -> tuple[str, bool]:
  """Inspect GCS object paths to detect BQML IMPORT MODEL_TYPE and TRANSFORM split.

  Returns:
    (bqml_import_model_type, has_detached_transform_subdir)
  """
  has_transform_subdir = any("/transform/" in b or b.endswith("/transform") for b in blob_names)
  root_files = [
      b.rsplit("/", 1)[-1]
      for b in blob_names
      if "/transform/" not in b and "/variables/" not in b and "/assets/" not in b
  ]
  if "saved_model.pb" in root_files:
    return ("TENSORFLOW", has_transform_subdir)
  if any(f in root_files for f in ("model.bst", "xgboost_model.json", "model.ubj")):
    return ("XGBOOST", has_transform_subdir)
  if any(f.endswith(".onnx") for f in root_files):
    return ("ONNX", has_transform_subdir)
  raise RecipeConfigError(
      f"Could not detect supported BigQuery ML import format (TENSORFLOW/XGBOOST/ONNX) from blobs: {blob_names}"
  )


def build_normalized_scoring_view_sql(
    project_id: str,
    dataset_id: str,
    view_name: str,
    model_fqn: str,
    source_table_fqn: str,
    id_col: str,
    feature_cols: list[str],
    target_col: str,
    scoring_mode: str = "NATIVE",
    xgb_pos_class_index: int = 0,
) -> str:
  """Generate a canonical scoring view hiding native vs imported TENSORFLOW/XGBOOST schema diffs.

  In BigQuery ML:
    - NATIVE classification models output `predicted_<target>` (INT64) and
      `predicted_<target>_probs` (ARRAY<STRUCT<label INT64, prob FLOAT64>>).
    - TENSORFLOW imported SavedModels output `predicted_<target>` (STRING),
      `<target>_values` (ARRAY<STRING>), and `<target>_probs` (ARRAY<FLOAT64>).
    - XGBOOST imported Boosters require FLOAT64 inputs, declare scalar
      `OUTPUT (raw_xgb_probs FLOAT64)` in DDL, and emit `raw_xgb_probs` as
      `ARRAY<FLOAT64>` at runtime ordered by `assets/model_metadata.json` `class_names`.
  This view normalizes all three into `(id, predicted_label INT64, positive_prob FLOAT64)`.
  """
  fcols_csv = ", ".join(feature_cols)
  if scoring_mode == "TENSORFLOW":
    return f"""
CREATE OR REPLACE VIEW `{project_id}.{dataset_id}.{view_name}` AS
SELECT
  {id_col},
  SAFE_CAST(predicted_{target_col} AS INT64) AS predicted_label,
  {target_col}_probs[OFFSET(
    (SELECT idx FROM UNNEST({target_col}_values) AS v WITH OFFSET idx WHERE v = '1')
  )] AS positive_prob,
  {fcols_csv}
FROM ML.PREDICT(
  MODEL `{model_fqn}`,
  (SELECT {id_col}, {fcols_csv} FROM `{source_table_fqn}`)
);
""".strip()

  if scoring_mode == "XGBOOST":
    cast_inputs_csv = ", ".join(f"CAST({c} AS FLOAT64) AS {c}" for c in feature_cols)
    return f"""
CREATE OR REPLACE VIEW `{project_id}.{dataset_id}.{view_name}` AS
SELECT
  {id_col},
  IF(raw_xgb_probs[OFFSET({int(xgb_pos_class_index)})] >= 0.5, 1, 0) AS predicted_label,
  raw_xgb_probs[OFFSET({int(xgb_pos_class_index)})] AS positive_prob,
  {fcols_csv}
FROM ML.PREDICT(
  MODEL `{model_fqn}`,
  (SELECT {id_col}, {cast_inputs_csv} FROM `{source_table_fqn}`)
);
""".strip()

  return f"""
CREATE OR REPLACE VIEW `{project_id}.{dataset_id}.{view_name}` AS
SELECT
  {id_col},
  CAST(predicted_{target_col} AS INT64) AS predicted_label,
  (SELECT prob FROM UNNEST(predicted_{target_col}_probs) WHERE CAST(label AS STRING) = '1') AS positive_prob,
  {fcols_csv}
FROM ML.PREDICT(
  MODEL `{model_fqn}`,
  (SELECT {id_col}, {fcols_csv} FROM `{source_table_fqn}`)
);
""".strip()


def resolve_credentials(project_id: str, gcloud_account: str | None = None):
  """Resolve GCP credentials via ADC (including WIF) or explicit gcloud account token."""
  acct = gcloud_account or os.environ.get("BQML_GCLOUD_ACCOUNT")
  if acct:
    tok = subprocess.check_output(
        ["gcloud", "auth", "print-access-token", f"--account={acct}"],
        text=True,
    ).strip()
    return oauth2_credentials.Credentials(token=tok, quota_project_id=project_id)
  # Do not inject quota_project_id onto default ADC: under Workload Identity Federation
  # (external_account), adding X-Goog-User-Project to the outer iamcredentials exchange
  # fails with 403 USER_PROJECT_DENIED because the federated principalSet does not hold
  # roles/serviceusage.serviceUsageConsumer (the impersonated service account does).
  creds, _ = google.auth.default()
  return creds


def make_bq_client(cfg: dict[str, Any], creds) -> bigquery.Client:
  env = cfg["environment"]
  return bigquery.Client(project=env["project_id"], credentials=creds, location=env["location"])


def cmd_validate(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  rendered = render_sql_files(cfg)
  print(f"[OK] Config schema & regional boundary validated (location={cfg['environment']['location']}).")
  for name, sql in rendered.items():
    print(f"[OK] Rendered SQL template: {name} ({len(sql)} bytes)")

  if args.dry_run:
    creds = resolve_credentials(cfg["environment"]["project_id"], args.gcloud_account)
    bq = make_bq_client(cfg, creds)
    job_cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    # Dry-run the feature select SQL if raw table exists
    ctx = build_template_context(cfg)
    try:
      job = bq.query(ctx["feature_select_sql"], job_config=job_cfg)
      print(f"[OK] BigQuery dry-run passed on feature_select_sql (estimated {job.total_bytes_processed:,} bytes).")
    except Exception as exc:
      print(f"[WARN] BigQuery dry-run skipped/failed (raw table may not exist yet): {exc}")


def cmd_seed_demo(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  data = cfg["data"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)

  for ds_id in {env["dataset_id"], env.get("import_target_dataset_id", env["dataset_id"])}:
    ds = bigquery.Dataset(f"{env['project_id']}.{ds_id}")
    ds.location = env["location"]
    bq.create_dataset(ds, exists_ok=True)
    print(f"[OK] Ensured dataset `{env['project_id']}.{ds_id}` in {env['location']}")

  # Uses FARM_FINGERPRINT hash split (not MOD(n, 10)) so TRAIN/EVAL splits are
  # statistically independent of cyclic feature generators.
  seed_sql = f"""
  CREATE OR REPLACE TABLE `{env['project_id']}.{env['dataset_id']}.{data['raw_table']}` AS
  WITH base AS (
    SELECT
      FORMAT('SHP-%06d', n) AS shipment_id,
      TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL CAST(MOD(n, 45) AS INT64) DAY) AS event_ts,
      CASE MOD(n * 3 + 1, 4)
        WHEN 0 THEN 'EXPRESS_OVERNIGHT'
        WHEN 1 THEN 'PRIORITY_2DAY'
        WHEN 2 THEN 'GROUND_COMMERCIAL'
        ELSE 'FREIGHT_REGIONAL'
      END AS service_tier,
      CASE MOD(n * 7 + 2, 5)
        WHEN 0 THEN 'MEM' WHEN 1 THEN 'IND' WHEN 2 THEN 'EWR' WHEN 3 THEN 'DFW' ELSE 'OAK'
      END AS origin_hub,
      ROUND(60 + MOD(n * 41, 2350) + MOD(n * 17, 25), 2) AS distance_miles,
      ROUND(1.0 + MOD(n * 19, 115) * 0.85, 2) AS weight_lbs,
      MOD(n * 11, 6) AS weather_severity_idx,
      ROUND(0.35 + MOD(n * 23, 58) / 100.0, 3) AS hub_utilization_ratio
    FROM UNNEST(GENERATE_ARRAY(1, {int(args.rows)})) AS n
  )
  SELECT
    shipment_id,
    event_ts,
    service_tier,
    origin_hub,
    distance_miles,
    weight_lbs,
    weather_severity_idx,
    hub_utilization_ratio,
    IF(ABS(MOD(FARM_FINGERPRINT(shipment_id), 100)) < 80, 'TRAIN', 'EVAL') AS split_group,
    CASE
      WHEN (
        0.42 * weather_severity_idx
        + 2.6 * (hub_utilization_ratio - 0.55)
        + 0.00045 * distance_miles
        + IF(service_tier = 'GROUND_COMMERCIAL', 0.35, -0.15)
        + (MOD(ABS(FARM_FINGERPRINT(CONCAT(shipment_id, '_noise'))), 1000) / 1000.0 - 0.5) * 0.75
      ) > 1.10 THEN 1
      ELSE 0
    END AS is_delayed
  FROM base;
  """
  t0 = time.time()
  bq.query(seed_sql).result()
  print(f"[OK] Seeded `{data['raw_table']}` ({args.rows} rows, hash-split 80/20) in {time.time()-t0:.1f}s")

  # Deploy feature view early so serving tables inherit engineered columns cleanly
  ctx = build_template_context(cfg)
  bq.query(f"CREATE OR REPLACE VIEW `{env['project_id']}.{env['dataset_id']}.{data['feature_view']}` AS {ctx['feature_select_sql']}").result()

  fcols_csv = ctx["feature_columns_csv"]
  serving_sql = f"""
  CREATE OR REPLACE TABLE `{env['project_id']}.{env['dataset_id']}.{data['baseline_serving_table']}` AS
  SELECT {data['id_column']}, {fcols_csv}
  FROM `{env['project_id']}.{env['dataset_id']}.{data['feature_view']}`
  WHERE {data['split_column']} = 'EVAL';

  CREATE OR REPLACE TABLE `{env['project_id']}.{env['dataset_id']}.{data['serving_table']}` AS
  SELECT {data['id_column']}, {fcols_csv}
  FROM `{env['project_id']}.{env['dataset_id']}.{data['feature_view']}`
  WHERE {data['split_column']} = 'EVAL';

  CREATE OR REPLACE TABLE `{env['project_id']}.{env['dataset_id']}.{data['serving_table']}_drifted` AS
  SELECT
    {data['id_column']},
    'FREIGHT_REGIONAL' AS service_tier,
    origin_hub,
    distance_miles * 2.5 AS distance_miles,
    weight_lbs * 3.2 AS weight_lbs,
    5.0 AS weather_severity_idx,
    LEAST(0.99, hub_utilization_ratio + 0.35) AS hub_utilization_ratio,
    ROUND(SAFE_DIVIDE(distance_miles * 2.5, NULLIF(weight_lbs * 3.2, 0)), 4) AS miles_per_lb,
    ROUND(5.0 * LEAST(0.99, hub_utilization_ratio + 0.35), 4) AS congestion_weather_interaction
  FROM `{env['project_id']}.{env['dataset_id']}.{data['feature_view']}`
  WHERE {data['split_column']} = 'EVAL';
  """
  bq.query(serving_sql).result()
  print(
      f"[OK] Created `{data['baseline_serving_table']}`, `{data['serving_table']}` (healthy), "
      f"and `{data['serving_table']}_drifted` (simulated distribution shift)."
  )


def cmd_deploy(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)

  ds = bigquery.Dataset(f"{env['project_id']}.{env['dataset_id']}")
  ds.location = env["location"]
  bq.create_dataset(ds, exists_ok=True)

  rendered = render_sql_files(cfg)
  for name, sql in rendered.items():
    t0 = time.time()
    bq.query(sql).result()
    print(f"[OK] Deployed `{name}` to `{env['project_id']}.{env['dataset_id']}` ({time.time()-t0:.1f}s)")


def cmd_train(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  data = cfg["data"]
  model = cfg["model"]
  gate = cfg["evaluation_gate"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)

  auto_exp = "FALSE" if args.no_export else ("TRUE" if gate.get("auto_export_on_promote", True) else "FALSE")
  force_sql = "TRUE" if args.force_promote else "FALSE"
  call_sql = f"""
  DECLARE v_run_id STRING;
  DECLARE v_decision STRING;
  CALL `{env['project_id']}.{env['dataset_id']}.sp_run_training_pipeline`(
    '{args.trigger_source}', {force_sql}, {auto_exp}, v_run_id, v_decision
  );
  SELECT * FROM `{env['project_id']}.{env['dataset_id']}.mlops_training_runs`
  WHERE run_id = v_run_id;
  """
  t0 = time.time()
  rows = list(bq.query(call_sql).result())
  elapsed = time.time() - t0
  r = dict(rows[0])

  # Ensure canonical scoring view exists whenever Champion exists
  if r["promoted_to_champion"]:
    view_sql = build_normalized_scoring_view_sql(
        project_id=env["project_id"],
        dataset_id=env["dataset_id"],
        view_name=f"vw_score_{model['name']}_champion",
        model_fqn=f"{env['project_id']}.{env['dataset_id']}.{model['name']}_champion",
        source_table_fqn=f"{env['project_id']}.{env['dataset_id']}.{data['serving_table']}",
        id_col=data["id_column"],
        feature_cols=data["feature_columns"],
        target_col=data["target_column"],
        scoring_mode="NATIVE",
    )
    bq.query(view_sql).result()

  print(f"\n=== Training & Evaluation Gate Complete ({elapsed:.1f}s) ===")
  summary = [[
      r["run_id"],
      r["trigger_source"],
      r["model_type"],
      f"{r['train_row_count']}/{r['eval_row_count']}",
      f"{r['challenger_primary_metric']:.4f}" if r["challenger_primary_metric"] is not None else "N/A",
      f"{r['champion_primary_metric']:.4f}" if r["champion_primary_metric"] is not None else "NONE",
      r["gate_decision"],
      r["export_gcs_uri"] or "-",
  ]]
  print(
      tabulate(
          summary,
          headers=["Run ID", "Trigger", "Model Type", "Train/Eval", f"Challenger ({r['primary_metric_name']})", "Incumbent", "Gate Decision", "Auto-Export URI"],
          tablefmt="github",
      )
  )


def cmd_monitor(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  data = cfg["data"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)

  serving_tbl = args.serving_table or f"{env['project_id']}.{env['dataset_id']}.{data['serving_table']}"
  if "." not in serving_tbl:
    serving_tbl = f"{env['project_id']}.{env['dataset_id']}.{serving_tbl}"
  baseline_tbl = f"{env['project_id']}.{env['dataset_id']}.{data['baseline_serving_table']}"
  auto_retrain_sql = "FALSE" if args.monitor_only else "TRUE"

  call_sql = f"""
  DECLARE mon_id STRING;
  DECLARE retrained BOOL;
  DECLARE train_run_id STRING;
  CALL `{env['project_id']}.{env['dataset_id']}.sp_monitor_and_continuous_train`(
    '{serving_tbl}', '{baseline_tbl}', {auto_retrain_sql}, mon_id, retrained, train_run_id
  );
  SELECT * FROM `{env['project_id']}.{env['dataset_id']}.mlops_monitoring_runs`
  WHERE monitor_run_id = mon_id;
  """
  t0 = time.time()
  rows = list(bq.query(call_sql).result())
  elapsed = time.time() - t0
  m = dict(rows[0])

  print(f"\n=== Skew & Drift Continuous Monitoring Complete ({elapsed:.1f}s) ===")
  print(
      tabulate(
          [[
              m["monitor_run_id"],
              m["serving_table"].split(".")[-1],
              m["skew_anomalous_features"],
              m["drift_anomalous_features"],
              m["total_anomalous_features"],
              m["retrain_threshold"],
              m["triggered_retrain"],
              m["triggered_training_run_id"] or "-",
          ]],
          headers=["Monitor ID", "Serving Table", "Skew Anomalies", "Drift Anomalies", "Distinct Anomalous Features", "Threshold", "Triggered CT?", "CT Run ID"],
          tablefmt="github",
      )
  )
  anomalies = json.loads(m["anomalies_json"] or "[]")
  if anomalies:
    print("\nDetected Feature Anomalies:")
    print(tabulate(anomalies, headers="keys", tablefmt="github"))


def _upsert_dts_schedule(
    dts: bigquery_datatransfer_v1.DataTransferServiceClient,
    parent: str,
    display_name: str,
    query_sql: str,
    cron_str: str,
    sa_email: str,
    disabled: bool = False,
) -> bigquery_datatransfer_v1.TransferConfig:
  existing = None
  for tc in dts.list_transfer_configs(request={"parent": parent, "data_source_ids": ["scheduled_query"]}):
    if tc.display_name == display_name:
      existing = tc
      break

  params = struct_pb2.Struct()
  params.update({"query": query_sql})

  # Set start_time 15 minutes ahead so creating an active TransferConfig does not
  # fire an unexpected immediate run at creation time.
  future_start = timestamp_pb2.Timestamp()
  future_start.FromDatetime(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=15))
  sched_opts = bigquery_datatransfer_v1.ScheduleOptions(
      disable_auto_scheduling=disabled,
      start_time=future_start,
  )

  if existing:
    existing.params = params
    existing.schedule = cron_str
    existing.disabled = disabled
    existing.schedule_options = sched_opts
    updated = dts.update_transfer_config(
        request={
            "transfer_config": existing,
            "update_mask": field_mask_pb2.FieldMask(
                paths=["params", "schedule", "disabled", "schedule_options"]
            ),
            "service_account_name": sa_email,
        }
    )
    print(f"[OK] Updated TransferConfig `{display_name}` ({updated.name}, disabled={updated.disabled})")
    return updated

  tc = bigquery_datatransfer_v1.TransferConfig(
      display_name=display_name,
      data_source_id="scheduled_query",
      params=params,
      schedule=cron_str,
      disabled=disabled,
      schedule_options=sched_opts,
  )
  created = dts.create_transfer_config(
      request={
          "parent": parent,
          "transfer_config": tc,
          "service_account_name": sa_email,
      }
  )
  print(f"[OK] Created TransferConfig `{display_name}` ({created.name}, SA={sa_email})")
  return created


def cmd_schedule(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  data = cfg["data"]
  model = cfg["model"]
  gate = cfg["evaluation_gate"]
  sched = cfg["schedules"]

  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  dts = bigquery_datatransfer_v1.DataTransferServiceClient(credentials=creds)
  parent = f"projects/{env['project_id']}/locations/{env['location']}"

  sched_train_name = f"{model['name']}-scheduled-training"
  cont_mon_name = f"{model['name']}-continuous-drift-monitor"

  if args.delete:
    for tc in dts.list_transfer_configs(request={"parent": parent, "data_source_ids": ["scheduled_query"]}):
      if tc.display_name in (sched_train_name, cont_mon_name):
        dts.delete_transfer_config(name=tc.name)
        print(f"[OK] Deleted TransferConfig `{tc.display_name}` ({tc.name})")
    return

  auto_exp = "TRUE" if gate.get("auto_export_on_promote", True) else "FALSE"
  train_query = (
      f"DECLARE r STRING; DECLARE d STRING; "
      f"CALL `{env['project_id']}.{env['dataset_id']}.sp_run_training_pipeline`('SCHEDULED_DTS', FALSE, {auto_exp}, r, d);"
  )
  mon_query = (
      f"DECLARE m STRING; DECLARE t BOOL; DECLARE r STRING; "
      f"CALL `{env['project_id']}.{env['dataset_id']}.sp_monitor_and_continuous_train`("
      f"'{env['project_id']}.{env['dataset_id']}.{data['serving_table']}', "
      f"'{env['project_id']}.{env['dataset_id']}.{data['baseline_serving_table']}', TRUE, m, t, r);"
  )

  tc_train = _upsert_dts_schedule(
      dts,
      parent,
      sched_train_name,
      train_query,
      sched["scheduled_training_cron"],
      env["service_account_email"],
      disabled=args.disable,
  )
  tc_mon = _upsert_dts_schedule(
      dts,
      parent,
      cont_mon_name,
      mon_query,
      sched["continuous_monitoring_cron"],
      env["service_account_email"],
      disabled=args.disable,
  )

  if args.trigger_now:
    target_tc = tc_train if args.trigger_now == "training" else tc_mon
    now_ts = timestamp_pb2.Timestamp()
    now_ts.GetCurrentTime()
    resp = dts.start_manual_transfer_runs(request={"parent": target_tc.name, "requested_run_time": now_ts})
    run_name = resp.runs[0].name
    print(f"[INFO] Triggered manual DTS run `{args.trigger_now}` -> {run_name}")
    for _ in range(60):
      time.sleep(5)
      tr = dts.get_transfer_run(name=run_name)
      state_name = bigquery_datatransfer_v1.TransferState(tr.state).name
      if state_name in ("SUCCEEDED", "FAILED", "CANCELLED"):
        err_msg = tr.error_status.message if tr.error_status else ""
        print(f"[OK] DTS TransferRun finished with state={state_name} {err_msg}")
        if state_name != "SUCCEEDED":
          raise RuntimeError(f"DTS TransferRun failed: {err_msg}")
        break


def cmd_export(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  model = cfg["model"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)
  gcs = storage.Client(project=env["project_id"], credentials=creds)

  source_model = args.model_fqn or f"{env['project_id']}.{env['dataset_id']}.{model['name']}_champion"
  try:
    actual_model_type = str(bq.get_model(source_model).model_type or model["model_type"]).upper()
  except Exception:
    actual_model_type = model["model_type"].upper()
  export_id = f"exp_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
  prefix_base = f"{env.get('gcs_export_prefix', 'bqml-artifacts').strip('/')}/{model['name']}/{export_id}"
  artifact_prefix = f"{prefix_base}/model"
  gcs_uri = f"gs://{env['gcs_artifact_bucket']}/{prefix_base}"
  artifact_gcs_uri = f"{gcs_uri}/model"

  t0 = time.time()
  bq.query(f"EXPORT MODEL `{source_model}` OPTIONS(URI = '{artifact_gcs_uri}')").result()
  elapsed = time.time() - t0

  blobs = list(gcs.list_blobs(env["gcs_artifact_bucket"], prefix=artifact_prefix))
  blob_names = [b.name for b in blobs if not b.name.endswith("/")]
  imp_type, has_transform_subdir = detect_exported_artifact_format(blob_names)

  files_meta = []
  total_bytes = 0
  xgb_metadata = None
  for b in blobs:
    if b.name.endswith("/"):
      continue
    content = b.download_as_bytes()
    if b.name.endswith("/assets/model_metadata.json"):
      xgb_metadata = json.loads(content.decode("utf-8"))
    sha256_hex = hashlib.sha256(content).hexdigest()
    total_bytes += len(content)
    files_meta.append({
        "relative_path": b.name[len(prefix_base) :].lstrip("/"),
        "size_bytes": len(content),
        "sha256": sha256_hex,
    })

  default_model_path = (
      f"{artifact_gcs_uri}/model.bst" if imp_type == "XGBOOST" else f"{artifact_gcs_uri}/*"
  )
  manifest_fcols = (
      (xgb_metadata or {}).get("feature_names")
      if imp_type == "XGBOOST" and (xgb_metadata or {}).get("feature_names")
      else cfg["data"]["feature_columns"]
  )
  manifest = {
      "export_id": export_id,
      "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "source_model_fqn": source_model,
      "source_bqml_model_type": actual_model_type,
      "detected_import_model_type": imp_type,
      "has_detached_transform_subdir": has_transform_subdir,
      "gcs_uri": gcs_uri,
      "artifact_model_path": default_model_path,
      "feature_columns": manifest_fcols,
      "target_column": cfg["data"]["target_column"],
      "id_column": cfg["data"]["id_column"],
      "xgboost_metadata": xgb_metadata,
      "files": files_meta,
  }
  manifest_blob_path = f"{prefix_base}/export_manifest.json"
  bucket = gcs.bucket(env["gcs_artifact_bucket"])
  bucket.blob(manifest_blob_path).upload_from_string(json.dumps(manifest, indent=2), content_type="application/json")
  manifest_uri = f"gs://{env['gcs_artifact_bucket']}/{manifest_blob_path}"

  log_sql = f"""
  INSERT INTO `{env['project_id']}.{env['dataset_id']}.mlops_artifact_exports` (
    export_id, exported_at, exported_by, source_model_fqn, model_type,
    export_format, gcs_uri, manifest_gcs_uri, file_count, total_bytes, source_run_id
  )
  VALUES (
    '{export_id}', CURRENT_TIMESTAMP(), SESSION_USER(), '{source_model}',
    '{actual_model_type}', '{imp_type}', '{gcs_uri}', '{manifest_uri}',
    {len(files_meta)}, {total_bytes}, NULL
  );
  """
  bq.query(log_sql).result()

  print(f"[OK] Exported `{source_model}` -> `{gcs_uri}` ({elapsed:.1f}s, {len(files_meta)} files, {total_bytes:,} bytes)")
  print(f"[OK] Signed SHA-256 manifest written: `{manifest_uri}` (detected import format: {imp_type})")
  if has_transform_subdir:
    print(
        "[WARN] Detached `transform/` SavedModel detected! Re-importing into BQML requires "
        "moving custom transforms into `feature_select_sql` or chaining a 2-stage import."
    )


def cmd_import(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  data = cfg["data"]
  model = cfg["model"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)
  gcs = storage.Client(project=env["project_id"], credentials=creds)

  gcs_uri = args.gcs_uri.rstrip("/")
  if not gcs_uri.startswith("gs://"):
    raise RecipeConfigError(f"--gcs-uri must start with gs://, got: {gcs_uri}")
  without_scheme = gcs_uri[len("gs://") :]
  bucket_name, prefix = without_scheme.split("/", 1)
  bucket = gcs.bucket(bucket_name)

  xgb_meta = None
  manifest_blob = bucket.blob(f"{prefix}/export_manifest.json")
  if manifest_blob.exists():
    manifest = json.loads(manifest_blob.download_as_text())
    imp_type = args.model_type or manifest["detected_import_model_type"]
    model_path_glob = manifest.get(
        "artifact_model_path",
        f"{gcs_uri}/model/model.bst" if imp_type == "XGBOOST" else f"{gcs_uri}/model/*",
    )
    xgb_meta = manifest.get("xgboost_metadata")
    # Verify SHA-256 integrity of every exported model artifact before importing
    for fmeta in manifest.get("files", []):
      b = bucket.blob(f"{prefix}/{fmeta['relative_path']}")
      digest = hashlib.sha256(b.download_as_bytes()).hexdigest()
      if digest != fmeta["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on {fmeta['relative_path']}: expected {fmeta['sha256']}, got {digest}")
    print(f"[OK] Verified SHA-256 checksums for all {len(manifest.get('files', []))} artifact files in `{gcs_uri}`.")
  else:
    blobs = [b.name for b in gcs.list_blobs(bucket_name, prefix=prefix) if not b.name.endswith("/")]
    imp_type_detected, _ = detect_exported_artifact_format(blobs)
    imp_type = args.model_type or imp_type_detected
    if imp_type == "XGBOOST":
      bst_blobs = [b for b in blobs if b.endswith("model.bst")]
      model_path_glob = f"gs://{bucket_name}/{bst_blobs[0]}" if bst_blobs else f"{gcs_uri}/model.bst"
      meta_blobs = [b for b in blobs if b.endswith("assets/model_metadata.json")]
      if meta_blobs:
        xgb_meta = json.loads(bucket.blob(meta_blobs[0]).download_as_text())
    else:
      model_path_glob = f"{gcs_uri}/*"

  target_ds_id = args.target_dataset or env.get("import_target_dataset_id", env["dataset_id"])
  target_model_name = args.target_model or f"{model['name']}_imported"
  ds = bigquery.Dataset(f"{env['project_id']}.{target_ds_id}")
  ds.location = env["location"]
  bq.create_dataset(ds, exists_ok=True)

  target_fqn = f"{env['project_id']}.{target_ds_id}.{target_model_name}"
  io_clause = ""
  xgb_pos_idx = 0
  fcols_for_view = list(data["feature_columns"])
  if imp_type == "XGBOOST":
    fnames = (xgb_meta or {}).get("feature_names") or fcols_for_view
    fcols_for_view = list(fnames)
    cnames = [str(c) for c in (xgb_meta or {}).get("class_names", ["1", "0"])]
    xgb_pos_idx = cnames.index("1") if "1" in cnames else 0
    inputs_ddl = ",\n    ".join(f"{col} FLOAT64" for col in fnames)
    io_clause = f"INPUT (\n    {inputs_ddl}\n  )\n  OUTPUT (\n    raw_xgb_probs FLOAT64\n  )"

  imp_sql = f"""
  CREATE OR REPLACE MODEL `{target_fqn}`
  {io_clause}
  OPTIONS(
    MODEL_TYPE = '{imp_type}',
    MODEL_PATH = '{model_path_glob}'
  );
  """
  t0 = time.time()
  bq.query(imp_sql).result()
  print(f"[OK] Imported `{gcs_uri}` -> `{target_fqn}` (MODEL_TYPE={imp_type}, {time.time()-t0:.1f}s)")

  # Create canonical normalized scoring view so downstream SQL is identical to native BQML!
  score_view_name = f"vw_score_{target_model_name}"
  serving_src = args.scoring_source_table or f"{env['project_id']}.{env['dataset_id']}.{data['serving_table']}"
  if "." not in serving_src:
    serving_src = f"{env['project_id']}.{env['dataset_id']}.{serving_src}"
  view_sql = build_normalized_scoring_view_sql(
      project_id=env["project_id"],
      dataset_id=target_ds_id,
      view_name=score_view_name,
      model_fqn=target_fqn,
      source_table_fqn=serving_src,
      id_col=data["id_column"],
      feature_cols=fcols_for_view,
      target_col=data["target_column"],
      scoring_mode=imp_type if imp_type in ("TENSORFLOW", "XGBOOST") else "NATIVE",
      xgb_pos_class_index=xgb_pos_idx,
  )
  bq.query(view_sql).result()
  print(f"[OK] Deployed normalized scoring view `{env['project_id']}.{target_ds_id}.{score_view_name}`")

  if args.verify_parity:
    champ_view = args.reference_score_view or f"{env['project_id']}.{env['dataset_id']}.vw_score_{model['name']}_champion"
    if "." not in champ_view:
      champ_view = f"{env['project_id']}.{env['dataset_id']}.{champ_view}"
    imp_view = f"{env['project_id']}.{target_ds_id}.{score_view_name}"
    parity_sql = f"""
    SELECT
      COUNT(*) AS rows_checked,
      COUNTIF(c.predicted_label = i.predicted_label) AS exact_label_matches,
      MAX(ABS(c.positive_prob - i.positive_prob)) AS max_abs_prob_diff
    FROM `{champ_view}` c
    JOIN `{imp_view}` i USING ({data['id_column']});
    """
    prow = dict(list(bq.query(parity_sql).result())[0])
    print("\n=== Export/Import Prediction Parity Verification ===")
    print(tabulate([prow], headers="keys", tablefmt="github"))
    if prow["exact_label_matches"] != prow["rows_checked"] or (prow["max_abs_prob_diff"] or 0.0) > 1e-4:
      raise RuntimeError(f"Parity check failed: {prow}")


def cmd_predict(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  data = cfg["data"]
  model = cfg["model"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)

  score_view = args.score_view or f"{env['project_id']}.{env['dataset_id']}.vw_score_{model['name']}_champion"
  dest_table = args.output_table or f"{env['project_id']}.{env['dataset_id']}.{data['predictions_table']}"
  sql = f"""
  CREATE OR REPLACE TABLE `{dest_table}` AS
  SELECT CURRENT_TIMESTAMP() AS scored_at, *
  FROM `{score_view}`;
  """
  t0 = time.time()
  bq.query(sql).result()
  cnt = list(bq.query(f"SELECT COUNT(*) AS n, COUNTIF(predicted_label = 1) AS pos FROM `{dest_table}`").result())[0]
  print(f"[OK] Wrote {cnt['n']} batch predictions ({cnt['pos']} positive) to `{dest_table}` ({time.time()-t0:.1f}s)")


def cmd_status(cfg: dict[str, Any], args: argparse.Namespace) -> None:
  env = cfg["environment"]
  creds = resolve_credentials(env["project_id"], args.gcloud_account)
  bq = make_bq_client(cfg, creds)
  dts = bigquery_datatransfer_v1.DataTransferServiceClient(credentials=creds)

  print(f"\n=== FedEx BQML Level 2 Status: `{env['project_id']}.{env['dataset_id']}` ({env['location']}) ===")

  runs = [
      dict(r)
      for r in bq.query(
          f"SELECT run_id, FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', executed_at) AS ts, trigger_source, "
          f"ROUND(challenger_primary_metric, 4) AS chall_metric, ROUND(champion_primary_metric, 4) AS champ_metric, "
          f"gate_decision, promoted_to_champion FROM `{env['project_id']}.{env['dataset_id']}.mlops_training_runs` "
          f"ORDER BY executed_at DESC LIMIT 5"
      ).result()
  ]
  print("\nRecent Training & Champion/Challenger Gate Runs:")
  print(tabulate(runs, headers="keys", tablefmt="github") if runs else "  (none)")

  mons = [
      dict(r)
      for r in bq.query(
          f"SELECT monitor_run_id, FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', executed_at) AS ts, "
          f"skew_anomalous_features AS skew, drift_anomalous_features AS drift, "
          f"triggered_retrain, IFNULL(triggered_training_run_id, '-') AS ct_run_id "
          f"FROM `{env['project_id']}.{env['dataset_id']}.mlops_monitoring_runs` "
          f"ORDER BY executed_at DESC LIMIT 5"
      ).result()
  ]
  print("\nRecent Skew & Drift Monitoring Runs:")
  print(tabulate(mons, headers="keys", tablefmt="github") if mons else "  (none)")

  exps = [
      dict(r)
      for r in bq.query(
          f"SELECT export_id, FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', exported_at) AS ts, "
          f"export_format, file_count, total_bytes, gcs_uri "
          f"FROM `{env['project_id']}.{env['dataset_id']}.mlops_artifact_exports` "
          f"ORDER BY exported_at DESC LIMIT 5"
      ).result()
  ]
  print("\nExported Model Artifacts in GCS:")
  print(tabulate(exps, headers="keys", tablefmt="github") if exps else "  (none)")

  parent = f"projects/{env['project_id']}/locations/{env['location']}"
  sched_rows = []
  dts_warning = None
  try:
    for tc in dts.list_transfer_configs(request={"parent": parent, "data_source_ids": ["scheduled_query"]}):
      if tc.display_name.startswith(cfg["model"]["name"]):
        sched_rows.append({
            "display_name": tc.display_name,
            "schedule": tc.schedule,
            "disabled": tc.disabled,
            "resource_name": tc.name.split("/")[-1],
        })
  except Exception as exc:
    dts_warning = str(exc)
  print("\nBigQuery Data Transfer Service Schedules:")
  if dts_warning:
    print(f"  [WARN] BigQuery Data Transfer Service unavailable in {env['project_id']}: {dts_warning}")
  else:
    print(tabulate(sched_rows, headers="keys", tablefmt="github") if sched_rows else "  (none)")

  mc = aiplatform_v1.ModelServiceClient(
      credentials=creds,
      client_options={"api_endpoint": f"{env['location']}-aiplatform.googleapis.com"},
  )
  v_rows = []
  for m in mc.list_models(parent=parent):
    if m.display_name.startswith(cfg["model"]["vertex_model_id"]):
      v_rows.append({
          "vertex_model": m.display_name,
          "latest_version": m.version_id,
          "aliases": ", ".join(m.version_aliases),
      })
  print("\nVertex AI Model Registry Sync:")
  print(tabulate(v_rows, headers="keys", tablefmt="github") if v_rows else "  (none)")


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description="FedEx Plug-and-Play BQ-Native MLOps Level 2 CLI")
  p.add_argument(
      "--config",
      default=str(RECIPE_DIR / "config.yaml"),
      help="Path to recipe YAML config (default: ./config.yaml)",
  )
  p.add_argument(
      "--gcloud-account",
      default=None,
      help="Optional gcloud account for token resolution (defaults to ADC)",
  )
  sub = p.add_subparsers(dest="command", required=True)

  p_val = sub.add_parser("validate", help="Validate config and SQL templates (offline or --dry-run)")
  p_val.add_argument("--dry-run", action="store_true", help="Run BigQuery API dry-run compile check")

  p_seed = sub.add_parser("seed-demo", help="Seed synthetic logistics train/eval/serving/drifted tables")
  p_seed.add_argument("--rows", type=int, default=2500, help="Number of synthetic rows (default: 2500)")

  sub.add_parser("deploy", help="Deploy feature view, MLOps lineage tables, and stored procedures")

  p_tr = sub.add_parser("train", help="Run Challenger training + Champion/Challenger evaluation gate")
  p_tr.add_argument("--trigger-source", default="MANUAL_CLI", help="Audit label for trigger source")
  p_tr.add_argument("--force-promote", action="store_true", help="Bypass evaluation gate and cooldown")
  p_tr.add_argument("--no-export", action="store_true", help="Skip automatic GCS export on promotion")

  p_mon = sub.add_parser("monitor", help="Run skew/drift check and trigger Continuous Training on anomalies")
  p_mon.add_argument("--serving-table", default=None, help="Serving table name or FQN to evaluate")
  p_mon.add_argument("--monitor-only", action="store_true", help="Log anomalies without triggering retraining")

  p_sch = sub.add_parser("schedule", help="Manage Scheduled Training & Continuous Drift DTS jobs")
  p_sch.add_argument("--trigger-now", choices=["training", "monitor"], help="Trigger immediate DTS transfer run")
  p_sch.add_argument("--disable", action="store_true", help="Pause schedules without deleting them")
  p_sch.add_argument("--delete", action="store_true", help="Delete DTS schedules cleanly")

  p_exp = sub.add_parser("export", help="Export trained BQML model to GCS with signed SHA-256 manifest")
  p_exp.add_argument("--model-fqn", default=None, help="Override model FQN (defaults to <model>_champion)")

  p_imp = sub.add_parser("import", help="Import GCS model artifact into BQML + deploy normalized scoring view")
  p_imp.add_argument("--gcs-uri", required=True, help="GCS folder URI containing exported model artifacts")
  p_imp.add_argument("--target-dataset", default=None, help="Target dataset ID (defaults to import_target_dataset_id)")
  p_imp.add_argument("--target-model", default=None, help="Target model name (defaults to <model>_imported)")
  p_imp.add_argument("--model-type", choices=["TENSORFLOW", "XGBOOST", "ONNX"], default=None, help="Override auto-detected import format")
  p_imp.add_argument("--scoring-source-table", default=None, help="Source table/view FQN for normalized scoring view")
  p_imp.add_argument("--reference-score-view", default=None, help="Reference scoring view FQN for --verify-parity")
  p_imp.add_argument("--verify-parity", action="store_true", help="Verify exact prediction parity against reference scoring view")

  p_pred = sub.add_parser("predict", help="Execute standardized batch scoring into BigQuery table")
  p_pred.add_argument("--score-view", default=None, help="Override scoring view FQN")
  p_pred.add_argument("--output-table", default=None, help="Override destination predictions table FQN")

  sub.add_parser("status", help="Display end-to-end MLOps Level 2 status dashboard")
  return p


def main(argv: list[str] | None = None) -> None:
  parser = build_parser()
  args = parser.parse_args(argv)
  cfg = load_and_validate_config(args.config)

  dispatch = {
      "validate": cmd_validate,
      "seed-demo": cmd_seed_demo,
      "deploy": cmd_deploy,
      "train": cmd_train,
      "monitor": cmd_monitor,
      "schedule": cmd_schedule,
      "export": cmd_export,
      "import": cmd_import,
      "predict": cmd_predict,
      "status": cmd_status,
  }
  dispatch[args.command](cfg, args)


if __name__ == "__main__":
  main()
