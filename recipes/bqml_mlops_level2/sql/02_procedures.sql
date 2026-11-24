-- ============================================================================
-- FedEx AI Foundations: BQ-Native MLOps Level 2 Stored Procedures
-- Implements:
--   1. sp_run_training_pipeline: Challenger training, holdout ML.EVALUATE,
--      Champion/Challenger quality gate, Vertex AI Model Registry sync,
--      optional GCS artifact export, and immutable audit logging.
--   2. sp_monitor_and_continuous_train: ML.VALIDATE_DATA_SKEW +
--      ML.VALIDATE_DATA_DRIFT monitoring with automatic retraining trigger.
-- ============================================================================

CREATE OR REPLACE PROCEDURE `{project_id}.{dataset_id}.sp_run_training_pipeline`(
  trigger_source STRING,
  force_promote BOOL,
  auto_export BOOL,
  OUT out_run_id STRING,
  OUT out_gate_decision STRING
)
BEGIN
  DECLARE champion_exists BOOL DEFAULT FALSE;
  DECLARE challenger_metric FLOAT64 DEFAULT NULL;
  DECLARE champion_metric FLOAT64 DEFAULT NULL;
  DECLARE challenger_json STRING DEFAULT NULL;
  DECLARE champion_json STRING DEFAULT NULL;
  DECLARE train_rows INT64 DEFAULT 0;
  DECLARE eval_rows INT64 DEFAULT 0;
  DECLARE recent_runs INT64 DEFAULT 0;
  DECLARE should_promote BOOL DEFAULT FALSE;
  DECLARE export_uri STRING DEFAULT NULL;
  DECLARE ddl_sql STRING;
  DECLARE eval_sql STRING;

  -- Vertex AI version aliases must match [a-z][a-z0-9_-]{0,62}
  SET out_run_id = CONCAT(
    'r_',
    FORMAT_TIMESTAMP('%Y%m%d_%H%M%S', CURRENT_TIMESTAMP()),
    '_',
    LOWER(SUBSTR(REPLACE(GENERATE_UUID(), '-', ''), 1, 6))
  );

  -- Idempotency guard against duplicate scheduled-transfer bursts (e.g. DTS creation + manual run)
  IF NOT force_promote THEN
    SET recent_runs = (
      SELECT COUNT(*)
      FROM `{project_id}.{dataset_id}.mlops_training_runs`
      WHERE model_name = '{model_name}'
        AND gate_decision IN ('BOOTSTRAP_CHAMPION', 'PROMOTED')
        AND executed_at > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 45 SECOND)
    );
    IF recent_runs > 0 THEN
      SET out_gate_decision = 'SKIPPED_COOLDOWN';
      INSERT INTO `{project_id}.{dataset_id}.mlops_training_runs` (
        run_id, executed_at, executed_by, trigger_source, model_name, model_type,
        gate_min_threshold, gate_min_delta, gate_decision, promoted_to_champion, notes
      )
      VALUES (
        out_run_id, CURRENT_TIMESTAMP(), SESSION_USER(), trigger_source, '{model_name}', '{model_type}',
        {min_absolute_threshold}, {min_delta_vs_champion}, out_gate_decision, FALSE,
        'Skipped duplicate trigger within 45s cooldown window.'
      );
      RETURN;
    END IF;
  END IF;

  -- Count TRAIN and EVAL splits
  EXECUTE IMMEDIATE """
    SELECT
      COUNTIF({split_column} = 'TRAIN'),
      COUNTIF({split_column} = 'EVAL')
    FROM `{project_id}.{dataset_id}.{feature_view}`
  """ INTO train_rows, eval_rows;

  -- 1. Train Challenger model and register candidate lineage in Vertex AI Model Registry
  SET ddl_sql = FORMAT("""
    CREATE OR REPLACE MODEL `{project_id}.{dataset_id}.{model_name}_challenger`
    OPTIONS(
      MODEL_TYPE = '{model_type}',
      INPUT_LABEL_COLS = ['{target_column}'],
      DATA_SPLIT_METHOD = 'NO_SPLIT',
      {hyperparameters_sql}
      MODEL_REGISTRY = 'VERTEX_AI',
      VERTEX_AI_MODEL_ID = '{vertex_model_id}_candidates',
      VERTEX_AI_MODEL_VERSION_ALIASES = ['latest_challenger', '%s']
    ) AS
    SELECT {feature_columns_csv}, {target_column}
    FROM `{project_id}.{dataset_id}.{feature_view}`
    WHERE {split_column} = 'TRAIN'
  """, out_run_id);
  EXECUTE IMMEDIATE ddl_sql;

  -- 2. Evaluate Challenger on strict holdout EVAL split
  SET eval_sql = """
    SELECT
      CAST(t.{primary_metric} AS FLOAT64),
      TO_JSON_STRING(t)
    FROM ML.EVALUATE(
      MODEL `{project_id}.{dataset_id}.{model_name}_challenger`,
      (
        SELECT {feature_columns_csv}, {target_column}
        FROM `{project_id}.{dataset_id}.{feature_view}`
        WHERE {split_column} = 'EVAL'
      )
    ) AS t
  """;
  EXECUTE IMMEDIATE eval_sql INTO challenger_metric, challenger_json;

  -- 3. Evaluate incumbent Champion on the identical EVAL split (if Champion exists)
  BEGIN
    EXECUTE IMMEDIATE """
      SELECT
        CAST(t.{primary_metric} AS FLOAT64),
        TO_JSON_STRING(t)
      FROM ML.EVALUATE(
        MODEL `{project_id}.{dataset_id}.{model_name}_champion`,
        (
          SELECT {feature_columns_csv}, {target_column}
          FROM `{project_id}.{dataset_id}.{feature_view}`
          WHERE {split_column} = 'EVAL'
        )
      ) AS t
    """ INTO champion_metric, champion_json;
    SET champion_exists = TRUE;
  EXCEPTION WHEN ERROR THEN
    SET champion_exists = FALSE;
  END;

  -- 4. Champion / Challenger Evaluation Gate
  IF force_promote THEN
    SET should_promote = TRUE;
    SET out_gate_decision = IF(champion_exists, 'PROMOTED', 'BOOTSTRAP_CHAMPION');
  ELSEIF {higher_is_better_sql} THEN
    IF challenger_metric < {min_absolute_threshold} THEN
      SET should_promote = FALSE;
      SET out_gate_decision = 'REJECTED_BY_GATE';
    ELSEIF NOT champion_exists THEN
      SET should_promote = TRUE;
      SET out_gate_decision = 'BOOTSTRAP_CHAMPION';
    ELSEIF (challenger_metric - champion_metric) >= {min_delta_vs_champion} THEN
      SET should_promote = TRUE;
      SET out_gate_decision = 'PROMOTED';
    ELSE
      SET should_promote = FALSE;
      SET out_gate_decision = 'REJECTED_BY_GATE';
    END IF;
  ELSE
    -- Lower-is-better metric (e.g. mean_absolute_error, log_loss)
    IF challenger_metric > {min_absolute_threshold} THEN
      SET should_promote = FALSE;
      SET out_gate_decision = 'REJECTED_BY_GATE';
    ELSEIF NOT champion_exists THEN
      SET should_promote = TRUE;
      SET out_gate_decision = 'BOOTSTRAP_CHAMPION';
    ELSEIF (champion_metric - challenger_metric) >= {min_delta_vs_champion} THEN
      SET should_promote = TRUE;
      SET out_gate_decision = 'PROMOTED';
    ELSE
      SET should_promote = FALSE;
      SET out_gate_decision = 'REJECTED_BY_GATE';
    END IF;
  END IF;

  -- 5. Promote approved Challenger -> Champion + sync Vertex AI Model Registry 'champion' alias
  IF should_promote THEN
    SET ddl_sql = FORMAT("""
      CREATE OR REPLACE MODEL `{project_id}.{dataset_id}.{model_name}_champion`
      OPTIONS(
        MODEL_TYPE = '{model_type}',
        INPUT_LABEL_COLS = ['{target_column}'],
        DATA_SPLIT_METHOD = 'NO_SPLIT',
        {hyperparameters_sql}
        MODEL_REGISTRY = 'VERTEX_AI',
        VERTEX_AI_MODEL_ID = '{vertex_model_id}',
        VERTEX_AI_MODEL_VERSION_ALIASES = ['champion', '%s']
      ) AS
      SELECT {feature_columns_csv}, {target_column}
      FROM `{project_id}.{dataset_id}.{feature_view}`
      WHERE {split_column} = 'TRAIN'
    """, out_run_id);
    EXECUTE IMMEDIATE ddl_sql;

    IF auto_export THEN
      SET export_uri = FORMAT(
        'gs://{gcs_artifact_bucket}/{gcs_export_prefix}/{model_name}/%s',
        out_run_id
      );
      EXECUTE IMMEDIATE FORMAT("""
        EXPORT MODEL `{project_id}.{dataset_id}.{model_name}_champion`
        OPTIONS(URI = '%s')
      """, export_uri);
    END IF;
  END IF;

  -- 6. Write immutable MLOps Level 2 lineage record
  INSERT INTO `{project_id}.{dataset_id}.mlops_training_runs` (
    run_id, executed_at, executed_by, trigger_source, model_name, model_type,
    train_row_count, eval_row_count, challenger_primary_metric, champion_primary_metric,
    primary_metric_name, challenger_metrics_json, champion_metrics_json,
    gate_min_threshold, gate_min_delta, gate_decision, promoted_to_champion,
    vertex_model_id, export_gcs_uri, notes
  )
  VALUES (
    out_run_id, CURRENT_TIMESTAMP(), SESSION_USER(), trigger_source, '{model_name}', '{model_type}',
    train_rows, eval_rows, challenger_metric, champion_metric,
    '{primary_metric}', challenger_json, champion_json,
    {min_absolute_threshold}, {min_delta_vs_champion}, out_gate_decision, should_promote,
    IF(should_promote, '{vertex_model_id}', '{vertex_model_id}_candidates'),
    export_uri,
    FORMAT('Challenger %s=%.5f vs Champion=%s', '{primary_metric}', challenger_metric, IFNULL(FORMAT('%.5f', champion_metric), 'NONE'))
  );
END;

CREATE OR REPLACE PROCEDURE `{project_id}.{dataset_id}.sp_monitor_and_continuous_train`(
  serving_table_fqn STRING,
  baseline_table_fqn STRING,
  auto_retrain BOOL,
  OUT out_monitor_id STRING,
  OUT out_triggered_retrain BOOL,
  OUT out_training_run_id STRING
)
BEGIN
  DECLARE skew_count INT64 DEFAULT 0;
  DECLARE drift_count INT64 DEFAULT 0;
  DECLARE total_anomalies INT64 DEFAULT 0;
  DECLARE anomalies_payload STRING DEFAULT '[]';
  DECLARE gate_out STRING DEFAULT NULL;
  DECLARE mon_sql STRING;

  SET out_monitor_id = CONCAT(
    'mon_',
    FORMAT_TIMESTAMP('%Y%m%d_%H%M%S', CURRENT_TIMESTAMP()),
    '_',
    LOWER(SUBSTR(REPLACE(GENERATE_UUID(), '-', ''), 1, 6))
  );
  SET out_triggered_retrain = FALSE;
  SET out_training_run_id = NULL;

  -- Compute both Training-Serving Skew (vs Champion's stored training stats) and
  -- Serving-Window Drift (current serving window vs baseline serving window)
  SET mon_sql = FORMAT("""
    WITH skew AS (
      SELECT
        input AS feature_name,
        'SKEW' AS check_type,
        metric,
        value,
        (value > {skew_threshold}) AS exceeded
      FROM ML.VALIDATE_DATA_SKEW(
        MODEL `{project_id}.{dataset_id}.{model_name}_champion`,
        (SELECT {feature_columns_csv} FROM `%s`)
      )
    ),
    drift AS (
      SELECT
        input AS feature_name,
        'DRIFT' AS check_type,
        metric,
        value,
        (value > {drift_threshold}) AS exceeded
      FROM ML.VALIDATE_DATA_DRIFT(
        (SELECT {feature_columns_csv} FROM `%s`),
        (SELECT {feature_columns_csv} FROM `%s`)
      )
    ),
    combined AS (
      SELECT * FROM skew
      UNION ALL
      SELECT * FROM drift
    )
    SELECT
      COUNTIF(check_type = 'SKEW' AND exceeded),
      COUNTIF(check_type = 'DRIFT' AND exceeded),
      COUNT(DISTINCT IF(exceeded, feature_name, NULL)),
      IFNULL(
        TO_JSON_STRING(ARRAY_AGG(
          IF(exceeded, STRUCT(feature_name, check_type, metric, ROUND(value, 4) AS score), NULL)
          IGNORE NULLS
        )),
        '[]'
      )
    FROM combined
  """, serving_table_fqn, baseline_table_fqn, serving_table_fqn);

  EXECUTE IMMEDIATE mon_sql INTO skew_count, drift_count, total_anomalies, anomalies_payload;

  IF auto_retrain AND total_anomalies >= {min_anomalous_features_to_retrain} THEN
    SET out_triggered_retrain = TRUE;
    CALL `{project_id}.{dataset_id}.sp_run_training_pipeline`(
      'CONTINUOUS_DRIFT_TRIGGER',
      FALSE,
      {auto_export_sql},
      out_training_run_id,
      gate_out
    );
  END IF;

  INSERT INTO `{project_id}.{dataset_id}.mlops_monitoring_runs` (
    monitor_run_id, executed_at, executed_by, model_name,
    serving_table, baseline_table, skew_anomalous_features, drift_anomalous_features,
    total_anomalous_features, retrain_threshold, triggered_retrain,
    triggered_training_run_id, anomalies_json
  )
  VALUES (
    out_monitor_id, CURRENT_TIMESTAMP(), SESSION_USER(), '{model_name}',
    serving_table_fqn, baseline_table_fqn, skew_count, drift_count,
    total_anomalies, {min_anomalous_features_to_retrain}, out_triggered_retrain,
    out_training_run_id, anomalies_payload
  );
END;
