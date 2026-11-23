-- ============================================================================
-- FedEx AI Foundations: BQ-Native MLOps Level 2 Metadata & Lineage Tables
-- Parameterized template rendered by `bqml_recipe.py deploy`.
-- Partitioned by execution date for BigQuery cost governance.
-- ============================================================================

CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.mlops_training_runs` (
  run_id STRING NOT NULL,
  executed_at TIMESTAMP NOT NULL,
  executed_by STRING NOT NULL,
  trigger_source STRING NOT NULL,
  model_name STRING NOT NULL,
  model_type STRING NOT NULL,
  train_row_count INT64,
  eval_row_count INT64,
  challenger_primary_metric FLOAT64,
  champion_primary_metric FLOAT64,
  primary_metric_name STRING,
  challenger_metrics_json STRING,
  champion_metrics_json STRING,
  gate_min_threshold FLOAT64,
  gate_min_delta FLOAT64,
  gate_decision STRING NOT NULL,  -- BOOTSTRAP_CHAMPION | PROMOTED | REJECTED_BY_GATE | SKIPPED_COOLDOWN
  promoted_to_champion BOOL NOT NULL,
  vertex_model_id STRING,
  export_gcs_uri STRING,
  notes STRING
)
PARTITION BY DATE(executed_at)
CLUSTER BY model_name, gate_decision;

CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.mlops_monitoring_runs` (
  monitor_run_id STRING NOT NULL,
  executed_at TIMESTAMP NOT NULL,
  executed_by STRING NOT NULL,
  model_name STRING NOT NULL,
  serving_table STRING NOT NULL,
  baseline_table STRING NOT NULL,
  skew_anomalous_features INT64 NOT NULL,
  drift_anomalous_features INT64 NOT NULL,
  total_anomalous_features INT64 NOT NULL,
  retrain_threshold INT64 NOT NULL,
  triggered_retrain BOOL NOT NULL,
  triggered_training_run_id STRING,
  anomalies_json STRING
)
PARTITION BY DATE(executed_at)
CLUSTER BY model_name, triggered_retrain;

CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.mlops_artifact_exports` (
  export_id STRING NOT NULL,
  exported_at TIMESTAMP NOT NULL,
  exported_by STRING NOT NULL,
  source_model_fqn STRING NOT NULL,
  model_type STRING NOT NULL,
  export_format STRING NOT NULL,  -- TENSORFLOW_SAVED_MODEL | XGBOOST_BOOSTER
  gcs_uri STRING NOT NULL,
  manifest_gcs_uri STRING NOT NULL,
  file_count INT64 NOT NULL,
  total_bytes INT64 NOT NULL,
  source_run_id STRING
)
PARTITION BY DATE(exported_at)
CLUSTER BY source_model_fqn;

CREATE OR REPLACE VIEW `{project_id}.{dataset_id}.{feature_view}` AS
{feature_select_sql};
