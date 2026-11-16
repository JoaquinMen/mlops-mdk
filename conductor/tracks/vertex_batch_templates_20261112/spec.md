# Specification: `vertex_batch_templates`

> **Full Design Document**: See [`design_doc.md`](./design_doc.md) for architectural trade-offs, Mermaid sequence diagrams, rejected alternatives, and file-by-file contracts.

## 1. Problem Statement
`fedex-mlops` currently couples model registration and serving inside [`vertex_online_endpoint/component.py`](../../../templates/serving/vertex_online_endpoint/component.py) and couples training, serving, and monitoring inside [`e2e_ct_pipeline/pipeline.py`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py). Batch workloads that score scheduled BigQuery or GCS tables do not need a 24/7 online `Vertex AI Endpoint` (~$70–$95/month idle per `n1-standard-2` replica), cannot retrain on every scoring run, cannot skip scoring when a Challenger fails blessing, and outgrow upstream `mdk-lightweight`'s single-pod in-memory `pandas` batch script at ~1,000,000 rows.

## 2. Functional Requirements
- **FR-1 Decoupled KFP v2 Pipelines & Endpoint-Free Registration (`templates/`)**:
  - Add `templates/registration/vertex_model_registry/component.py` (`register` slot) promoting blessed models to `@champion` in Vertex AI Model Registry with `serving_container_image_uri`, schema-valid `ModelEvaluation`, and GCS `model_card.json`—without provisioning an online `Endpoint`.
  - Add `templates/pipelines/ct_training_pipeline/pipeline.py` (`preprocess -> train -> evaluate -> dsl.If(is_blessed == True): register`) and `templates/pipelines/batch_inference_pipeline/pipeline.py` (`batch_predict -> dsl.If(run_monitoring == True): monitor`), bundled together in `templates/pipelines/batch_inference_pipeline/scaffold/` while leaving `e2e_ct_pipeline` and existing online models untouched.
- **FR-2 1M-Row Managed `BatchPredictionJob` & Partitioned BigQuery Consolidation (`src/mdk/model/batch/`, `templates/serving/vertex_batch_prediction/`)**:
  - Resolve `@champion` via `get_vertex_ai_model_object_for_inference` and execute `model.batch_predict(...)` with explicit `starting_replica_count`, `max_replica_count=starting_replica_count` (since custom containers do not autoscale), `batch_size` (`manual_batch_tuning_parameters`, default `1000`, `<= 5000`), and optional `excluded_fields`.
  - Verify failed row ratio on `predictions_<timestamp>` `<= max_error_rate` (default `0.0`), dynamically inspect `bq_client.get_table(temp_table).schema` to preserve all passthrough columns with zero hardcoded domain column names, execute a parameterized transaction (`DELETE` + `INSERT` by `@window_date` and `@batch_window_id`) into a canonical table partitioned by `DATE(prediction_timestamp)` and clustered by `batch_window_id` (plus optional `clustering_columns` from YAML), and drop the temporary `predictions_<timestamp>` table.
- **FR-3 Domain-Agnostic Serving Container Passthrough & Concurrency (`templates/images/serving/`)**:
  - Raise `PredictRequest.instances` `max_length` from `1000` to `5000` in [`serving/app/main.py`](../../../templates/images/serving/app/main.py).
  - Resolve expected features dynamically from `model.feature_names_in_` (with `feature_columns.json` fallback), validate required features (`HTTP 422` when missing), and slice `df = df[expected_features]` so arbitrary entity primary keys (`shipment_id`, `customer_id`, composite keys, timestamps) are ignored during inference and preserved in BigQuery output.
  - Enable multi-worker `uvicorn` (`--workers ${WEB_CONCURRENCY:-2}`) in [`serving/Dockerfile`](../../../templates/images/serving/Dockerfile).
- **FR-4 Inline Windowed Drift Monitoring & Sibling Spec Sync (`src/mdk/`, `templates/monitoring/`)**:
  - Fix [`VertexAIMonitoringProvider._build_monitoring_input`](../../../src/mdk/model/monitoring/providers/vertex.py) so `query` takes precedence over `dataset_uri`, and wire `serving_target.metadata["target_dataset_query"]` through [`vertex_drift_monitor/component.py`](../../../templates/monitoring/vertex_drift_monitor/component.py) so drift checks evaluate only the active `batch_window_id` slice.
  - Compile and upload sibling pipeline YAML specs (`<model>_training.yml`) during `mdk run` so `ct-submission-service` always triggers an up-to-date `ct_training_pipeline` spec when batch drift fires.
- **FR-5 Template-Agnostic Multi-Pipeline Scheduling & Cloning (`src/mdk/cli/`)**:
  - Support per-pipeline `schedules.<pipeline_name>` in `config.yml` (`max_concurrent_run_count=1` on `PipelineJobSchedule`, fallback to `training.cron_schedule` for single-pipeline models) and re-key `schedules` + `batch_prediction.output_uri` in `mdk init --from`.
- **FR-6 Batch Showcase Model, Demo Utilities, & `README_BATCH_JOB.md`**:
  - Add config-only `models/shipment_delay_batch/`, extend `scripts/{seed_data,simulate_drift}.py` for unlabeled batch inputs, and author `README_BATCH_JOB.md` covering MDK alignment, architectural differences vs. online endpoints, 1M-row tuning, batch cadence selection, and a copy-paste end-to-end lifecycle runbook.

## 3. Acceptance Criteria
1. `test_core_mdk_package_never_references_concrete_templates_or_demo_names` and domain-column agnosticism checks confirm zero concrete template names, demo model names, or domain column names (`shipment_id`, `dispatch_timestamp`, etc.) appear in `src/mdk/` or `templates/`.
2. `test_every_pipeline_scaffold_initializes_a_valid_model` and `uv run mdk validate` pass across `shipment_delay_demo`, `shipment_delay_rf`, `shipment_delay_knn`, `shipment_delay_batch`, and newly initialized batch scaffolds.
3. Full test suite (`CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`) and `uv run ruff check src templates services scripts tests` pass cleanly.
4. Live 6,000-row GCP smoke test in `fedex-mlops` (`us-central1`) succeeds across `shipment_delay_batch_training` and `shipment_delay_batch_inference` (verified `BatchPredictionJob`, partitioned canonical BigQuery consolidation, temp-table cleanup, and inline windowed `ModelMonitor`), followed by complete teardown of billable resources while preserving IAM Service Accounts and Workload Identity Federation.
