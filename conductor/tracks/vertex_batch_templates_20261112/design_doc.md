# Vertex AI Batch Inference & Decoupled Continuous Training in MDK

*   **Author:** joaquinmen@google.com
*   **Status:** Approved
*   **Date:** 2026-11-12

--------------------------------------------------------------------------------

## Overview

This design adds managed **Vertex AI Batch Inference** (`BatchPredictionJob`) to the MLOps Development Kit (`fedex-mlops`) as a first-class alternative to always-on online `Vertex AI Endpoints`. Models that score scheduled tabular workloads in BigQuery or Cloud Storage (GCS) do not require sub-second HTTP serving; keeping a 24/7 `Endpoint` replica running for hourly or daily scoring wastes compute budget (~$70–$95/month idle per `n1-standard-2` replica).

To support batch inference without breaking MDK's declarative YAML-only model design or existing online models, this feature introduces two decoupled Kubeflow Pipelines v2 (KFP) templates—a training-and-registration pipeline (`ct_training_pipeline`) and a scheduled batch-scoring-and-monitoring pipeline (`batch_inference_pipeline`)—alongside a standalone Model Registry promotion slot, a 1M-row-capable `BatchPredictionJob` slot with canonical BigQuery table consolidation, domain-agnostic serving container key passthrough, per-pipeline schedule management, a batch showcase model (`models/shipment_delay_batch/`), and an end-to-end lifecycle runbook (`README_BATCH_JOB.md`).

---

## The Problem

Today, [`e2e_ct_pipeline/pipeline.py`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py) assumes every model serves real-time traffic through an online `Vertex AI Endpoint`:

1. **Coupled Registration and Endpoint Provisioning:** [`vertex_online_endpoint/component.py`](../../../templates/serving/vertex_online_endpoint/component.py) bundles Vertex AI Model Registry upload (`@champion` promotion, `ModelEvaluation` import, and `model_card.json` export) together with `Endpoint` deployment in a single `serve` slot. A model cannot register a blessed `@champion` artifact for batch scoring without also spinning up an online `Endpoint`.
2. **Coupled Training and Scoring Lifecycles:** Placing a batch prediction job inside `e2e_ct_pipeline` behind `dsl.If(is_blessed == True)` breaks production batch operations in two ways:
   *   Every hourly or daily scoring run would execute full `preprocess -> train -> evaluate` first.
   *   Whenever a Challenger fails to beat the `@champion` metric threshold, `is_blessed` evaluates to `False` and production batch scoring is skipped altogether.
3. **Upstream `mdk-lightweight` Batch Limitations:** Upstream [`batch_predict.py`](https://github.com/GoogleCloudPlatform/mdk-lightweight/blob/main/templates/src/model_workflow/batch_predict.py) loads the entire BigQuery input table into a single KFP pod's memory (`pandas.DataFrame`), downloads raw `model.pkl`, bypasses the serving container, scores `"latest"` instead of `@champion`, and matches cron schedules via brittle `"inference" in display_name` substring checks in [`execute_pipeline.py`](https://github.com/GoogleCloudPlatform/mdk-lightweight/blob/main/src/mdk/pipeline_tools/execute_pipeline.py). That approach runs out of memory on large tables, loses serving-container parity, and creates duplicate schedules.
4. **Platform Limits on 1M-Row Custom-Container `BatchPredictionJob` Runs:** Managed Vertex AI `BatchPredictionJob` enforces a 1.5 MB per-HTTP-request payload cap, ignores `max_replica_count` autoscaling on custom containers, writes a new temporary `predictions_<timestamp>` BigQuery table on every run rather than updating a fixed table, and passes primary-key columns inside `/predict` JSON instances—which currently fails strict feature checks or hits single-worker `uvicorn` bottlenecks in [`serving/app/main.py`](../../../templates/images/serving/app/main.py) and [`serving/Dockerfile`](../../../templates/images/serving/Dockerfile).

```mermaid
flowchart LR
    subgraph Current["Current Online-Only Coupling (e2e_ct_pipeline)"]
        direction LR
        C1["preprocess -> train -> evaluate"] -->|"is_blessed == True"| C2["serve slot:\nRegistry Upload +\n24/7 Online Endpoint"]
        C2 --> C3["monitor slot:\nEndpoint Request Logs"]
    end

    subgraph Target["Target Batch Capability (Decoupled Lifecycle)"]
        direction TB
        T1["ct_training_pipeline:\npreprocess -> train -> evaluate -> register (@champion)"]
        T2["batch_inference_pipeline (Scheduled):\nbatch_predict (BatchPredictionJob -> Canonical BQ) -> monitor (Latest Window)"]
        T1 -.->|"Model Registry @champion"| T2
        T2 -.->|"Drift Alert -> Pub/Sub -> Cloud Run"| T1
    end
```

---

## Goals

*   **Managed Batch Scoring Without Online Endpoints:** Enable models to execute managed Vertex AI `BatchPredictionJob` runs against the registered `@champion` model and serving container image, writing consolidated predictions to a single partitioned BigQuery table (`DATE(prediction_timestamp)`) and dropping temporary `predictions_<timestamp>` tables.
*   **Decoupled Training and Batch Inference Cadences:** Provide separate KFP templates for training/registration (`ct_training_pipeline`) and batch scoring/monitoring (`batch_inference_pipeline`), scaffolded together via `mdk init`, with independent per-pipeline `PipelineJobSchedule` cron settings (`schedules.<pipeline_name>`, `max_concurrent_run_count=1`).
*   **1,000,000-Row Throughput & Payload Safety:** Support ~1M-row tabular batches within the 1.5 MB HTTP request cap by raising container `max_length` to `5000`, tuning `manual_batch_tuning_parameters.batch_size` (`500`–`1000` default), exposing `starting_replica_count` horizontal scaling, enabling multi-worker `uvicorn` (`WEB_CONCURRENCY`), and executing partition-pruned `batch_window_id` overwrites (`DELETE` + `INSERT`) instead of full-table `MERGE` scans.
*   **100% Domain- and Template-Agnostic Platform Core:** Project incoming prediction DataFrames onto `model.feature_names_in_` dynamically in [`serving/app/main.py`](../../../templates/images/serving/app/main.py) and copy BigQuery passthrough schemas dynamically so arbitrary model primary keys (`shipment_id`, `customer_id`, composite keys) pass through to BigQuery with zero hardcoded column, template, or model names in `src/mdk/` or `templates/`.
*   **Windowed Drift Monitoring & Closed-Loop Retraining:** Execute [`vertex_drift_monitor`](../../../templates/monitoring/vertex_drift_monitor/component.py) inline after each batch job over only the latest `batch_window_id` slice (preventing historical rows from diluting drift), routing anomalies through Pub/Sub and [`ct_submission_service`](../../../services/ct_submission_service/main.py) to trigger `ct_training_pipeline` so the next scheduled batch run picks up any newly promoted `@champion`.
*   **Zero Regression & Complete Runbook Documentation:** Leave [`e2e_ct_pipeline`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py) and all existing online models (`shipment_delay_demo`, `shipment_delay_rf`, `shipment_delay_knn`) unchanged, ship a `models/shipment_delay_batch/` showcase, verify both offline and via a live 6,000-row GCP smoke test (followed by billable resource teardown preserving SAs/WIF), and document the full architecture and lifecycle in `README_BATCH_JOB.md`.

---

## Non-Goals

*   **Sub-15-Minute or Real-Time Batch Scoring:** Because KFP pod startup plus `BatchPredictionJob` VM provisioning takes ~5–12 minutes per run, workloads requiring sub-15-minute latency remain on `vertex_online_endpoint`.
*   **Modifying `e2e_ct_pipeline` or Existing Online Models:** Existing online endpoint templates and model configurations will not be refactored or migrated.
*   **Provisioning External Schedulers in Terraform:** Recurring runs use native Vertex AI `PipelineJobSchedule`; no per-model `Cloud Scheduler` or `Eventarc` Terraform modules will be added to [`infra/terraform-lite/`](../../../infra/terraform-lite/continuous_training.tf).
*   **Arrow / BigQuery Storage Read API `CustomJob` or BigQuery ML `ML.PREDICT` Engines:** Bypassing HTTP JSON serialization for >20M–50M-row ultra-scale batches is deferred as a future drop-in `batch_predict` slot implementation.
*   **Immediate Out-of-Band Re-Scoring After Retraining:** Promoting a new `@champion` during drift-triggered retraining will not fire an unscheduled `batch_inference_pipeline` run mid-window; the new `@champion` takes effect on the next scheduled batch run.

---

## Open Questions

None. All requirements regarding execution engine, BigQuery input/output consolidation, 1M-row scaling, domain-agnostic primary-key passthrough, schedule configuration, windowed drift monitoring, documentation (`README_BATCH_JOB.md`), and offline + live 6k-row GCP smoke-test verification were resolved during architecture alignment.

---

## Critical User Journeys (CUJs)

### CUJ 1: Onboarding & Validating a Declarative Batch Model
*   **Given**: A developer or data scientist has an initialized MDK workspace with existing preprocessing and training slot templates (`bq_tabular` or `vertex_feature_store`, `xgboost_sklearn` / `random_forest_sklearn` / `knn_sklearn`).
*   **When**: They scaffold a new batch model via `uv run mdk init <model> --pipeline batch_inference_pipeline` (or inspect `models/shipment_delay_batch/`), configure their BigQuery input URI, canonical output table, and optional `clustering_columns` in `config/config.yml`, and run `uv run mdk validate --model <model>`.
*   **Then**: `mdk init` creates pure YAML config files wiring both `<model>_training` and `<model>_batch_inference` pipelines with zero Python boilerplate per model, and `mdk validate` verifies all `SLOT_CONTRACTS` (`preprocess`, `train`, `evaluate`, `register`, `batch_predict`, `monitor`) and compiles both KFP v2 pipeline YAML specs offline with $0 cloud spend.

### CUJ 2: Initial Training & Endpoint-Free `@champion` Registration
*   **Given**: Infrastructure and baseline training data exist in BigQuery, and no Vertex AI `Endpoint` is provisioned for the batch model.
*   **When**: The user or schedule executes `uv run mdk run <model>_training --env dev --wait`.
*   **Then**: `ct_training_pipeline` runs `preprocess -> train -> evaluate`, blesses the model, and executes `vertex_model_registry` (`register` slot) to upload the artifact and serving container URI to Vertex AI Model Registry with the `@champion` alias, attach schema-valid `ModelEvaluation` metrics, and export `model_card.json` to GCS—without creating an online `Endpoint` or running premature drift monitoring against a non-existent predictions table.

### CUJ 3: Scheduled High-Volume Batch Scoring & Idempotent Consolidation
*   **Given**: A blessed `@champion` version exists in Vertex AI Model Registry, and an unlabeled BigQuery table or view (from 6,000 demo rows up to ~1,000,000 production rows with arbitrary business primary keys) is ready for scoring.
*   **When**: `batch_inference_pipeline` triggers via `uv run mdk run <model>_batch_inference` or its configured `PipelineJobSchedule` (`schedules.<model>_batch_inference`).
*   **Then**: `vertex_batch_prediction` launches a managed `BatchPredictionJob` across `starting_replica_count` multi-worker `uvicorn` containers (`batch_size=500–1000`, `<1.5 MB`/request), dynamically ignores non-feature primary keys inside `/predict` while preserving them in BigQuery output, verifies row error rate `<= max_error_rate`, performs a partition-pruned `DELETE` + `INSERT` by `batch_window_id` into the canonical `DATE(prediction_timestamp)`-partitioned output table, and drops Vertex AI's temporary `predictions_<timestamp>` table.

### CUJ 4: Inline Windowed Drift Detection & Closed-Loop Retraining
*   **Given**: A `batch_inference_pipeline` run writes a new `batch_window_id` slice whose feature or prediction distributions exceed configured drift thresholds.
*   **When**: Inline `vertex_drift_monitor` executes an on-demand `ModelMonitor` job scoped via `target_dataset_query` strictly to that `batch_window_id`.
*   **Then**: `ModelMonitor` logs `totalAnomaliesCount > 0` without historical-row dilution; Cloud Monitoring's log alert publishes to Pub/Sub; `ct-submission-service` submits `ct_training_pipeline`; if the retrained Challenger beats `@champion`, it promotes the new `@champion` in Model Registry so the next scheduled `batch_inference_pipeline` run automatically scores with the updated model.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

### 1. System Topology & Decoupled Pipeline Contracts

Batch models split training/governance and scoring/monitoring into two KFP v2 pipelines bound inside a single `models/<model>/config/pipeline_config.yml`. Existing [`e2e_ct_pipeline/pipeline.py`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py) stays unchanged for online models.

```mermaid
flowchart TB
    subgraph ModelYAML["Declarative Model Instance: models/<model>/config/"]
        PC["pipeline_config.yml\n(pipelines + 6 component slots)"]
        GC["config.yml\n(schedules, batch_prediction, model_monitoring)"]
    end

    subgraph TrainDAG["Pipeline 1: ct_training_pipeline"]
        P1["preprocess\n(bq_tabular | vertex_feature_store)"] --> P2["train\n(xgboost | rf | knn)"]
        P2 --> P3["evaluate\n(champion_challenger)"]
        P3 -->|"dsl.If(is_blessed == True)"| P4["register\n(vertex_model_registry)"]
    end

    P4 -->|"Uploads artifact + serving image URI\nPromotes @champion + ModelEvaluation + Model Card"| MR[("Vertex AI\nModel Registry")]

    subgraph BatchDAG["Pipeline 2: batch_inference_pipeline"]
        S1["PipelineJobSchedule\n(schedules.<model>_batch_inference,\nmax_concurrent_run_count=1)"] --> B1["batch_predict\n(vertex_batch_prediction)"]
        MR -.->|"get_vertex_ai_model_object_for_inference\n(@champion)"| B1
        BQSrc[("BigQuery Table/View\nor GCS Source")] --> B1
        B1 -->|"1. BatchPredictionJob -> temp predictions_<ts>\n2. Error-rate gate\n3. Partitioned DELETE+INSERT by batch_window_id\n4. DROP temp table"| BQSink[("Canonical Partitioned BQ Table\nPARTITION BY DATE(prediction_timestamp)\nCLUSTER BY batch_window_id")]
        B1 -->|"dsl.If(run_monitoring == True)\nserving_target + target_dataset_query"| B2["monitor\n(vertex_drift_monitor)"]
        BQSink -.->|"SELECT ... WHERE batch_window_id = '<id>'"| B2
    end

    B2 -->|"totalAnomaliesCount > 0"| Alert["Cloud Monitoring Log Alert\n-> Pub/Sub mdk-ct-triggers-<env>"]
    Alert --> CT["ct-submission-service (Cloud Run)\nReads monitor-<ID>/retraining_config.yml"]
    CT -->|"Submits compiled ct_training_pipeline spec"| P1
```

#### Pipeline Slot Contracts (`SLOT_CONTRACTS`)

[`validate.py`](../../../src/mdk/cli/validate.py) already collects the union of `SLOT_CONTRACTS` across every pipeline declared in `pipeline_config.yml` and statically inspects bound `@dsl.component` signatures before compiling KFP YAML.

| Pipeline Template | Slot Key | Required KFP Component Parameters | Default Bound Template |
| :--- | :--- | :--- | :--- |
| `ct_training_pipeline` | `preprocess` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `train_dataset`, `val_dataset`, `test_dataset`, `baseline_dataset_uri` | `templates/preprocessing/bq_tabular/component.py` |
| `ct_training_pipeline` | `train` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `train_dataset`, `val_dataset`, `trained_model`, `train_metrics` | `templates/training/xgboost_sklearn/component.py` |
| `ct_training_pipeline` | `evaluate` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `trained_model`, `test_dataset`, `scalar_metrics`, `classification_metrics`, `is_blessed` | `templates/evaluation/champion_challenger/component.py` |
| `ct_training_pipeline` | `register` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `pipeline_job_name`, `trained_model`, `scalar_metrics`, `registered_model` | `templates/registration/vertex_model_registry/component.py` |
| `batch_inference_pipeline` | `batch_predict` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `pipeline_job_name`, `batch_job_artifact`, `serving_target`, `run_monitoring` | `templates/serving/vertex_batch_prediction/component.py` |
| `batch_inference_pipeline` | `monitor` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `serving_target`, `baseline_dataset_uri`, `monitoring_job`, `monitoring_schedule` | `templates/monitoring/vertex_drift_monitor/component.py` |

> [!NOTE]
> Keeping `baseline_dataset_uri: str = ""` on `monitor` preserves 100% signature compatibility with [`e2e_ct_pipeline`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py). `batch_inference_pipeline` passes `baseline_dataset_uri=""`, causing [`vertex_drift_monitor`](../../../templates/monitoring/vertex_drift_monitor/component.py) to resolve `model_monitoring.baseline_dataset_uri` from `config.yml` (interpolating `{project_id}`).

---

### 2. Endpoint-Free Model Registration (`register` Slot)

`templates/registration/vertex_model_registry/component.py` extracts the Model Registry and governance logic currently embedded in [`vertex_online_endpoint/component.py`](../../../templates/serving/vertex_online_endpoint/component.py) without provisioning an `Endpoint`:

1. **Serving Image Resolution:** Resolves relative `serving_container_image_uri` (e.g., `tabular-serving:latest`) against `gcp.artifact_registry_repo` so the registered Vertex AI `Model` holds the exact custom container URI needed by `BatchPredictionJob`.
2. **`@champion` Promotion:** Calls [`mdk.model.registry.upload_model`](../../../src/mdk/model/registry/__init__.py) with `model_version_aliases=["champion"]` (unless overridden in YAML).
3. **Governance Parity:** Imports schema-valid `ModelEvaluation` (`classification_metrics_1.0.0.yaml`) onto the versioned `models/{id}@{version_id}` resource and exports `model_card.json` (with `serving_mode: "batch"`, `endpoint_resource_name: None`, and Feature Store lineage metadata) to GCS.

---

### 3. Managed `BatchPredictionJob` Execution & 1M-Row Consolidation (`src/mdk/model/batch/` + `batch_predict` Slot)

A new domain-agnostic SDK package `src/mdk/model/batch/` encapsulates Pydantic configuration validation, `BatchPredictionJob` execution, error-rate verification, and BigQuery table consolidation, invoked by the thin KFP wrapper `templates/serving/vertex_batch_prediction/component.py`.

#### Declarative `batch_prediction` Configuration Contract (`config.yml`)

```yaml
batch_prediction:
  input_uri: "bq://{project_id}.ml_dataset.shipment_delays_unlabeled"
  output_uri: "bq://{project_id}.ml_dataset.shipment_delay_batch_predictions"
  instances_format: "bigquery"      # "bigquery" | "jsonl" | "csv"
  predictions_format: "bigquery"    # "bigquery" | "jsonl"
  machine_type: "n1-standard-2"     # Overridden to e.g. "n1-standard-4" in prod
  starting_replica_count: 1         # Overridden to e.g. 4 in prod for ~1M rows
  batch_size: 1000                  # manual_batch_tuning_parameters.batch_size (<= 5000)
  excluded_fields: []               # Optional non-key wide columns excluded from HTTP payload
  clustering_columns:               # Optional model-specific BQ clustering keys (never hardcoded in SDK)
    - "shipment_id"
  batch_window_id: null             # Optional explicit window key; defaults to deterministic date/run key
  max_error_rate: 0.0               # Fail pipeline if failed_rows / total_rows > max_error_rate
  run_monitoring: true
```

#### Step-by-Step Batch Execution & Consolidation Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Task as vertex_batch_prediction (KFP)
    participant Reg as Vertex Model Registry
    participant VBP as Vertex BatchPredictionJob
    participant Srv as Serving Container (Uvicorn x N workers)
    participant BQ as BigQuery

    Task->>Reg: get_vertex_ai_model_object_for_inference (@champion)
    Reg-->>Task: aiplatform.Model (version_id, serving_container_image_uri)
    Task->>VBP: model.batch_predict(bigquery_source, bigquery_destination_prefix,<br/>machine_type, starting_replica_count, max_replica_count=starting_replica_count,<br/>batch_size=1000, service_account, sync=True)
    Note over VBP: Partitions source table across starting_replica_count VMs<br/>(custom containers do not autoscale)
    loop Concurrent localhost POST /predict (<=1000 rows, <1.5 MB)
        VBP->>Srv: {"instances": [{arbitrary keys..., model features...}]}
        Srv->>Srv: Verify required model.feature_names_in_ present;<br/>slice df = df[expected_features]
        Srv-->>VBP: {"predictions": [float, ...]}
    end
    VBP->>BQ: Write temp table <dataset>.predictions_<timestamp>
    VBP-->>Task: batch_job.output_info.bigquery_output_table
    Task->>BQ: Check error count in predictions_<timestamp> <= max_error_rate
    Task->>BQ: Inspect temp table schema dynamically via get_table()
    Task->>BQ: CREATE TABLE IF NOT EXISTS <canonical> PARTITION BY DATE(prediction_timestamp)<br/>CLUSTER BY batch_window_id, <clustering_columns>
    Task->>BQ: Transaction: DELETE WHERE DATE(prediction_timestamp)=@pdate AND batch_window_id=@wid;<br/>INSERT passthrough cols + prediction + prediction_timestamp + batch_window_id + model_version_id
    Task->>BQ: DROP TABLE <dataset>.predictions_<timestamp>
```

Key design details for 1M-row scale and retry safety:
*   **Horizontal & Vertical Parallelism:** Because Vertex AI ignores `max_replica_count` for custom containers and partitions data once at startup, `run_batch_prediction` passes `starting_replica_count=cfg.starting_replica_count` and `max_replica_count=cfg.starting_replica_count` alongside `batch_size=cfg.batch_size` (`manual_batch_tuning_parameters`).
*   **Error-Rate Gate:** Vertex AI BigQuery batch output includes a `prediction_errors` column (array/string of row errors). Before touching the canonical output table, the consolidator runs a metadata/count check (`COUNTIF(prediction_errors IS NOT NULL AND ...)`), aborting while leaving the canonical table untouched if `error_rate > max_error_rate` (default `0.0`).
*   **Dynamic Schema Extraction & Scalar Extraction:** Depending on container response framing, Vertex AI writes `prediction` as a `FLOAT64`, `JSON`, or `RECORD`. The consolidator inspects `bq_client.get_table(temp_table).schema` at runtime to copy all passthrough source columns dynamically (`SELECT * EXCEPT(prediction, prediction_errors)`), normalizes `prediction_score` (`FLOAT64`) alongside raw `prediction`, and appends three generic MLOps audit columns: `prediction_timestamp` (`TIMESTAMP`), `batch_window_id` (`STRING`), and `model_version_id` (`STRING`).
*   **Partition-Pruned Window Overwrite (No Full-Table `MERGE`):** Executing a multi-statement BigQuery transaction (`BEGIN TRANSACTION; DELETE FROM canonical WHERE DATE(prediction_timestamp) = @window_date AND batch_window_id = @batch_window_id; INSERT INTO canonical ...; COMMIT TRANSACTION;`) guarantees idempotent retries on the same `batch_window_id` while scanning only a single partition rather than joining against tens of millions of historical rows. Finally, `bq_client.delete_table(temp_table, not_found_ok=True)` removes the temporary `predictions_<timestamp>` table.

---

### 4. Domain-Agnostic Serving Container Updates (`templates/images/serving/`)

To serve both low-latency online `Endpoint` requests and 1M-row `BatchPredictionJob` mini-batches from the exact same container image without hardcoding column names:

1. **Mini-Batch Ceiling (`max_length=5000`):** Update `PredictRequest.instances` in [`serving/app/main.py`](../../../templates/images/serving/app/main.py) from `max_length=1000` to `max_length=5000` so `batch_size: 1000` (or up to `5000` on narrow schemas) passes Pydantic validation while staying well under Vertex AI's 1.5 MB HTTP body limit.
2. **Dynamic `feature_names_in_` Projection:**
   *   During model load (`lifespan`), extract `expected_features: list[str] | None` from `getattr(model, "feature_names_in_", None)` (falling back to an optional `feature_columns.json` file in the artifact directory if a custom estimator lacks `feature_names_in_`).
   *   In `/predict`, construct `df = pd.DataFrame(request.instances)`. If `expected_features` is resolved:
       1. Compute `missing = [col for col in expected_features if col not in df.columns]`; if non-empty, return `HTTP 422` listing the missing feature names.
       2. Slice `df = df[expected_features]`, discarding any arbitrary passthrough keys (`shipment_id`, `customer_id`, composite keys, timestamps) dynamically by column-name complement.
3. **Multi-Worker `uvicorn` Concurrency:** Update [`serving/Dockerfile`](../../../templates/images/serving/Dockerfile) to invoke `uvicorn app.main:create_app --factory --host 0.0.0.0 --port ${AIP_HTTP_PORT:-8080} --workers ${WEB_CONCURRENCY:-2}` so concurrent HTTP requests from Vertex AI's batch dispatcher execute across multiple worker processes instead of blocking on a single Python GIL.

---

### 5. Windowed Drift Monitoring & Closed-Loop Retraining Fixes

Inspection of [`VertexAIMonitoringProvider._build_monitoring_input`](../../../src/mdk/model/monitoring/providers/vertex.py) revealed a precedence bug: `if dataset_uri and dataset_uri.startswith("bq://"):` is evaluated *before* `elif query:`, which silently ignores `target_dataset_query` whenever `target_dataset_uri` is also populated.

To run inline windowed drift detection without historical-row dilution:
1. **Artifact Metadata Handoff:** `vertex_batch_prediction` populates:
   *   `serving_target.uri = canonical_output_uri` (`bq://<project>.<dataset>.<table>`)
   *   `serving_target.metadata["inference_type"] = "batch"`
   *   `serving_target.metadata["batch_window_id"] = batch_window_id`
   *   `serving_target.metadata["target_dataset_query"] = "SELECT * FROM \`<project>.<dataset>.<table>\` WHERE DATE(prediction_timestamp) = '<YYYY-MM-DD>' AND batch_window_id = '<batch_window_id>'"`
2. **Query Precedence in Monitoring Slot & Provider:**
   *   In [`vertex_drift_monitor/component.py`](../../../templates/monitoring/vertex_drift_monitor/component.py), if `serving_target.metadata.get("target_dataset_query")` is non-empty, set `monitoring_data["target_dataset_query"]` to that query and clear `monitoring_data["target_dataset_uri"] = None` and `monitoring_data["target_endpoint"] = None`. Also interpolate `{project_id}` in `monitoring_data["baseline_dataset_uri"]` when the component's `baseline_dataset_uri` input parameter is `""`.
   *   In [`VertexAIMonitoringProvider._build_monitoring_input`](../../../src/mdk/model/monitoring/providers/vertex.py), evaluate `if query: return ml_monitoring.spec.MonitoringInput(query=query)` **first** before checking `dataset_uri`.
3. **Sibling Spec Upload for Auto-Retraining:** When [`auto_retraining.py`](../../../src/mdk/util/auto_retraining.py) writes `retraining-configs/monitor-<MONITOR_ID>/retraining_config.yml` during `batch_inference_pipeline`, it points `training_pipeline_spec_uri` to `gs://<bucket>/pipelines/<model>/<training_pipeline_name>.yml`. Updating [`run.py`](../../../src/mdk/cli/run.py) / [`execute_pipeline.py`](../../../src/mdk/pipeline_tools/execute_pipeline.py) to compile and upload all pipelines declared in the active model's `pipeline_config.yml` ensures `<model>_training.yml` is always up-to-date on GCS even if `batch_inference` is submitted after a config edit.

---

### 6. Template-Agnostic Per-Pipeline Scheduling & CLI Updates (`src/mdk/`)

To schedule `<model>_training` and `<model>_batch_inference` independently while keeping `src/mdk/` 100% template-agnostic:

1. **Per-Pipeline `schedules` Map (`config.yml`):**
   ```yaml
   schedules:
     shipment_delay_batch_training: null          # e.g. "0 2 * * 0" (weekly) in prod
     shipment_delay_batch_inference: null         # e.g. "0 * * * *" (hourly) in prod
   ```
2. **Schedule Resolution Order in [`execute_pipeline.py`](../../../src/mdk/pipeline_tools/execute_pipeline.py):**
   *   If `"schedules"` is present in merged `general_config` and contains `pipeline_name`, use `general_config["schedules"][pipeline_name]` (`None` disables/pauses any existing schedule for that pipeline).
   *   Otherwise, if the model's `pipeline_config.yml` declares **only one** pipeline, fall back to `general_config.get("training", {}).get("cron_schedule")` for 100% backward compatibility with existing single-pipeline models.
   *   Pass `max_concurrent_run_count=1` to `job.create_schedule(...)` in `_sync_pipeline_schedule` so slow batch runs never overlap.
3. **Dual-Pipeline Scaffolding & Cloning in [`init.py`](../../../src/mdk/cli/init.py):**
   *   `templates/pipelines/batch_inference_pipeline/scaffold/` defines both `<model>_training` (bound to `templates/pipelines/ct_training_pipeline/pipeline.py`) and `<model>_batch_inference` (bound to `templates/pipelines/batch_inference_pipeline/pipeline.py`).
   *   Update `_clone_from_existing_model` in [`init.py`](../../../src/mdk/cli/init.py) to re-key `schedules` across `config.yml` and `environments.<env>.schedules` via `key_map`.

--------------------------------------------------------------------------------

## Alternatives Considered

| Alternative | Summary | Primary Reason Rejected |
| :--- | :--- | :--- |
| **A. Swap `serve` inside `e2e_ct_pipeline`** | Single coupled pipeline (`preprocess -> train -> evaluate -> batch_predict`) | Retrains from scratch on every scoring run and skips batch scoring whenever `is_blessed == False`. |
| **B. Upstream `mdk-lightweight` In-Pod `pandas` Scoring** | Download `model.pkl` inside KFP pod, load BQ into `DataFrame`, write via `pandas_gbq` | OOMs single pod RAM at ~1M+ rows, bypasses serving container parity, and scores unblessed `"latest"`. |
| **C. Reuse `e2e_ct_pipeline` for Batch Training** | Swap `serve` to registry-only inside `e2e_ct_pipeline` + add `batch_inference_pipeline` | `e2e_ct_pipeline` runs `monitor_task` immediately after `serve`, failing with BQ `NotFound` before any batch runs. |
| **D. Row-Level BigQuery `MERGE` on Entity Keys** | `MERGE INTO canonical USING temp ON entity_id` on every batch | Full-table scan across multi-million-row history without partition filters; requires mandatory entity keys. |
| **E. Strip Keys via `excluded_fields` + Post-Job SQL Join** | Exclude primary keys from `BatchPredictionJob` payload and re-join afterward | Distributed `BatchPredictionJob` workers do not preserve input row order, making post-job joins unreliable. |
| **F. Standalone `ModelMonitor` Cron Schedule** | Separate `model_monitoring.cron_schedule` over full canonical BQ table | Races with delayed batch jobs (`No data detected`) and dilutes recent drift against historical baseline rows. |
| **G. Terraform `Cloud Scheduler` per Pipeline** | Provision `google_cloud_scheduler_job` resources in `infra/terraform-lite/` | Violates MDK's rule that onboarding a new model (`mdk init`) must not require running `terraform apply`. |

### Alternative A: Swap `serve` Slot Inside Single `e2e_ct_pipeline`
*   **Pros**: Requires zero new pipeline templates; keeps one pipeline per model in `pipeline_config.yml`.
*   **Cons**: Couples hourly/daily batch scoring to full model retraining; places `batch_predict` inside `dsl.If(evaluate_task.outputs["is_blessed"] == True)`.
*   **Reason for Rejection**: Production batch inference must execute reliably on schedule using the existing `@champion` model even when no retraining is needed or when a Challenger fails blessing.

### Alternative B: Upstream `mdk-lightweight` In-Container `pandas` / `pandas_gbq` Scoring
*   **Pros**: Avoids `BatchPredictionJob` VM cold starts (~5–12 minutes) and avoids the 1.5 MB HTTP request cap.
*   **Cons**: [`templates/src/model_workflow/batch_predict.py`](https://github.com/GoogleCloudPlatform/mdk-lightweight/blob/main/templates/src/model_workflow/batch_predict.py) pulls the entire BigQuery table into one KFP pod's memory, bypasses [`templates/images/serving/`](../../../templates/images/serving/app/main.py), and defaults to `"latest"` rather than `@champion`.
*   **Reason for Rejection**: Exhausts container memory on ~1M+ row tables, forfeits Vertex AI `BatchPredictionJob` horizontal worker scaling and job lineage, and risks train/serve preprocessing drift between online and batch models.

### Alternative C: Reuse `e2e_ct_pipeline` for Batch Training Only
*   **Pros**: Avoids adding `ct_training_pipeline/pipeline.py` by binding `vertex_model_registry` into `e2e_ct_pipeline`'s `serve` slot.
*   **Cons**: [`e2e_ct_pipeline/pipeline.py`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py) unconditionally invokes `monitor_task` after `serve_task` inside `dsl.If(is_blessed == True)`, while modifying `e2e_ct_pipeline` globally alters existing online models.
*   **Reason for Rejection**: On the initial training run, the canonical batch predictions table does not exist yet, causing `monitor_task` to fail with `NotFound`. Adding a dedicated 4-slot `ct_training_pipeline` (`preprocess -> train -> evaluate -> register`) avoids premature monitoring and keeps all three existing online models untouched.

### Alternative D: Row-Level BigQuery `MERGE` on Entity Keys
*   **Pros**: Deduplicates individual primary keys across arbitrary overlapping windows.
*   **Cons**: Merging 1,000,000 rows into a 50M–100M-row historical table by `entity_id` alone forces BigQuery to scan every historical partition on each run and requires every model to declare primary-key columns.
*   **Reason for Rejection**: Transactional `DELETE` + `INSERT` scoped to `DATE(prediction_timestamp)` and `batch_window_id` achieves retry idempotency while pruning BigQuery scans to a single date partition and remaining 100% domain-agnostic when no primary key is configured.

### Alternative E: Strip Primary Keys via `excluded_fields` + Post-Job SQL Join
*   **Pros**: Leaves [`serving/app/main.py`](../../../templates/images/serving/app/main.py) unchanged and trims a few bytes per HTTP row.
*   **Cons**: Vertex AI `BatchPredictionJob` partitions rows across parallel workers without preserving row order, and `excluded_fields` omits excluded columns from the temporary BigQuery output table as well.
*   **Reason for Rejection**: Without primary keys carried through per row, predictions cannot be joined back to business entities whenever feature combinations are non-unique. Dynamic `model.feature_names_in_` projection in `serving/app/main.py` preserves arbitrary keys end-to-end.

### Alternative F: Standalone Recurring `ModelMonitor` Cron Schedule
*   **Pros**: Decouples drift evaluation runtime from `batch_inference_pipeline`.
*   **Cons**: Runs asynchronously from `BatchPredictionJob` completion and evaluates the full `target_dataset_uri` unless manually rewritten per window.
*   **Reason for Rejection**: Triggers `JOB_STATE_FAILED` (`No data detected`) if a batch job runs late and dilutes recent drift against cumulative historical predictions. Inline `ModelMonitor` execution scoped to the active `batch_window_id` eliminates both failure modes.

### Alternative G: Terraform-Provisioned `Cloud Scheduler` Jobs per Pipeline
*   **Pros**: Centralizes cron definitions in HCL alongside IAM resources.
*   **Cons**: Requires running `terraform apply` whenever a data scientist scaffolds or renames a model via `mdk init`.
*   **Reason for Rejection**: Native Vertex AI `PipelineJobSchedule` managed idempotently by `_sync_pipeline_schedule` (`max_concurrent_run_count=1`) keeps model onboarding pure YAML + `mdk run`.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security, IAM, & SQL Injection Prevention:**
    *   Reuses the existing least-privilege pipeline runner service account (`mdk-pipeline-<env>-sa`) provisioned in [`infra/terraform-lite/`](../../../infra/terraform-lite/continuous_training.tf)—no broader IAM roles or public endpoints are created.
    *   All BigQuery table identifiers pass [`validate_bq_table_identifier`](../../../src/mdk/data/db.py), and `batch_window_id` / `@window_date` values in consolidation queries use `bigquery.ScalarQueryParameter` via `QueryJobConfig` rather than unvalidated string interpolation.
*   **Performance, Scale, & Cost:**
    *   **Latency & Throughput:** ~5–12 minutes worker VM provisioning overhead plus ~20–40 seconds of parallel inference for 1,000,000 narrow tabular rows across `4` × `n1-standard-4` replicas (`batch_size=1000`, `WEB_CONCURRENCY=2`).
    *   **Payload Safety:** `batch_size=1000` keeps narrow tabular HTTP batches at ~300–500 KB (<35% of Vertex AI's 1.5 MB HTTP cap and 5x below `max_length=5000`); wide-feature models lower `batch_size` in YAML without rebuilding containers.
    *   **Cost:** Reduces idle compute from ~$70–$95/month (24/7 `n1-standard-2` Endpoint) to ~$0.02/run in `dev` (`n1-standard-2` × `1` replica for ~10 minutes) and $0 when unscheduled; BigQuery partitioning + clustering restricts consolidation and drift scans to the active batch window.
*   **Backward Compatibility & Rollback:**
    *   Zero changes to [`e2e_ct_pipeline`](../../../templates/pipelines/e2e_ct_pipeline/pipeline.py) or existing online models (`shipment_delay_demo`, `shipment_delay_rf`, `shipment_delay_knn`).
    *   [`serving/app/main.py`](../../../templates/images/serving/app/main.py) remains 100% compatible with existing online `/predict` feature-only payloads.
    *   Rolling back a faulty batch model requires only reassigning the `@champion` alias in Vertex AI Model Registry to the previous version ID; the next scheduled `batch_inference_pipeline` run resolves `@champion` dynamically without recompiling pipelines or rebuilding images.

--------------------------------------------------------------------------------

### Additional Resources

*   [GoogleCloudPlatform/mdk-lightweight (`batch_inference_pipeline`)](https://github.com/GoogleCloudPlatform/mdk-lightweight/blob/main/templates/model_products/main_product/pipelines/batch_inference_pipeline/pipeline.py) — Upstream MDK-Lightweight batch pipeline reference.
*   [README_KNN_FEATURE_STORE_DEMO.md](../../../docs/demo/README_KNN_FEATURE_STORE_DEMO.md) — Reference structure and tone for `docs/demo/README_BATCH_JOB.md` and `docs/demo/README_BATCH_JOB_DEMO.md`.

### Future Improvements

*   **Columnar Ultra-Scale `batch_predict` Slot (>20M–50M Rows):** Add an optional `templates/serving/bq_storage_arrow_batch/` (or BigQuery ML `ML.PREDICT`) component implementing the exact same `batch_predict` `SLOT_CONTRACTS` interface to eliminate JSON-over-HTTP overhead when batch volumes grow into tens of millions of rows.
*   **Dynamic `batch_size` Auto-Estimation:** Inspect `table.num_bytes / table.num_rows` metadata on materialized BigQuery tables (falling back to configured `batch_size` on Views) to auto-bound HTTP request payloads below 1 MB for wide schemas.
*   **Event-Driven Batch Triggering:** Add an optional Eventarc BigQuery table-load trigger routing into `ct-submission-service` for upstream ETL pipelines with variable completion times.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `src/mdk/model/batch/__init__.py` ([Create])
*   **Type / Scope**: Python SDK Package Init (`src/mdk/`)
*   **Rationale**: Exposes a clean, domain-agnostic public interface for batch prediction configuration and execution matching the structure of [`src/mdk/model/deployment/__init__.py`](../../../src/mdk/model/deployment/__init__.py).
*   **Proposed Changes**: Re-export `BatchPredictionConfig`, `BatchPredictionAppConfig`, `BatchPredictionResult`, and `run_batch_prediction_and_consolidate`.

#### 2. `src/mdk/model/batch/models.py` ([Create])
*   **Type / Scope**: Pydantic v2 Configuration Schemas (`src/mdk/`)
*   **Rationale**: Validates `batch_prediction:` YAML blocks offline during `mdk validate` and at runtime with zero hardcoded domain/template identifiers.
*   **Proposed Changes**:
    *   Define `BatchPredictionConfig(BaseModel)` (`input_uri`, `output_uri`, `instances_format`, `predictions_format`, `machine_type`, `starting_replica_count`, `batch_size <= 5000`, `excluded_fields`, `clustering_columns` safe SQL identifier validation `<= 3`, `batch_window_id`, `max_error_rate`, `run_monitoring`, `model_reference_config`).
    *   Define `BatchPredictionAppConfig(BaseModel)` with `from_yaml_files(gcp_config_path, general_config_path)`.
    *   Define `BatchPredictionResult(BaseModel)` holding `batch_job_resource_name`, `model_resource_name`, `model_version_id`, `canonical_output_uri`, `batch_window_id`, `window_date`, `rows_written`, `error_rate`, and `target_dataset_query`.

#### 3. `src/mdk/model/batch/runner.py` ([Create])
*   **Type / Scope**: Managed `BatchPredictionJob` & BigQuery Consolidation Engine (`src/mdk/`)
*   **Rationale**: Encapsulates Vertex AI SDK orchestration, error-rate gating, dynamic BigQuery passthrough schema discovery, and transactional partition-pruned `batch_window_id` consolidation so KFP components stay thin and unit-testable offline.
*   **Proposed Changes**:
    *   Implement `run_batch_prediction_and_consolidate(config: BatchPredictionAppConfig, default_window_id: str) -> BatchPredictionResult`:
        1. Resolve `@champion` `aiplatform.Model` via [`get_vertex_ai_model_object_for_inference`](../../../src/mdk/model/registry/__init__.py).
        2. Format `input_uri` and `output_uri` placeholders; validate BigQuery identifiers with [`validate_bq_table_identifier`](../../../src/mdk/data/db.py).
        3. Invoke `model.batch_predict(...)` with `starting_replica_count`, `max_replica_count=starting_replica_count`, `batch_size=cfg.batch_size`, `service_account=gcp.pipeline_service_account`, `sync=True`.
        4. Verify failed row rate on `predictions_<timestamp>` `<= max_error_rate`; inspect `bq_client.get_table(temp_table_fqn).schema` dynamically to copy passthrough columns (`* EXCEPT(prediction, prediction_errors)`), normalize `prediction_score` (`FLOAT64`), run `CREATE TABLE IF NOT EXISTS` (`PARTITION BY DATE(prediction_timestamp) CLUSTER BY batch_window_id[, <clustering_columns>]`), execute parameterized `DELETE` + `INSERT` transaction scoped to `@window_date` and `@batch_window_id`, drop `temp_table_fqn`, and return `target_dataset_query` scoped to that `batch_window_id`.

#### 4. `templates/registration/vertex_model_registry/__init__.py` & `templates/registration/vertex_model_registry/component.py` ([Create])
*   **Type / Scope**: KFP v2 `register` Slot Template (`templates/`)
*   **Rationale**: Decouples `@champion` Model Registry promotion, `ModelEvaluation` import, and `model_card.json` governance export from online `Endpoint` deployment.
*   **Proposed Changes**: Omit `from __future__ import annotations`; implement `@dsl.component def register(...)` calling `upload_model` (`model_version_aliases=["champion"]`), `import_model_evaluation_to_vertex`, and `upload_model_card` (`endpoint_resource_name=None`, `serving_mode="batch"`).

#### 5. `templates/serving/vertex_batch_prediction/__init__.py` & `templates/serving/vertex_batch_prediction/component.py` ([Create])
*   **Type / Scope**: KFP v2 `batch_predict` Slot Template (`templates/`)
*   **Rationale**: Runs managed `BatchPredictionJob`, consolidates BigQuery results, and passes windowed monitoring metadata downstream to `vertex_drift_monitor`.
*   **Proposed Changes**: Omit `from __future__ import annotations`; implement `@dsl.component def batch_predict(...)` invoking `run_batch_prediction_and_consolidate`, populating `serving_target.uri` and `serving_target.metadata["target_dataset_query"]`, and writing lowercase `"true"` / `"false"` to `run_monitoring`.

#### 6. `templates/pipelines/ct_training_pipeline/__init__.py` & `templates/pipelines/ct_training_pipeline/pipeline.py` ([Create])
*   **Type / Scope**: KFP v2 Training + Governance Pipeline Template (`templates/pipelines/`)
*   **Rationale**: Runs `preprocess -> train -> evaluate -> dsl.If(is_blessed == True): register` without invoking `monitor` before batch predictions exist.
*   **Proposed Changes**: Declare literal `SLOT_CONTRACTS` for `preprocess`, `train`, `evaluate`, and `register`; compile tasks dynamically via `loadComponentSpec` and `apply_resource_settings_to_task`.

#### 7. `templates/pipelines/batch_inference_pipeline/__init__.py` & `templates/pipelines/batch_inference_pipeline/pipeline.py` ([Create])
*   **Type / Scope**: KFP v2 Batch Inference + Inline Monitoring Pipeline Template (`templates/pipelines/`)
*   **Rationale**: Executes `batch_predict` followed conditionally (`dsl.If(batch_predict_task.outputs["run_monitoring"] == True)`) by inline windowed `monitor`.
*   **Proposed Changes**: Declare literal `SLOT_CONTRACTS` for `batch_predict` and `monitor`; pass `serving_target=batch_predict_task.outputs["serving_target"]` and `baseline_dataset_uri=""` into `monitor`.

#### 8. `templates/pipelines/batch_inference_pipeline/scaffold/config/pipeline_config.yml` & `templates/pipelines/batch_inference_pipeline/scaffold/config/config.yml` ([Create])
*   **Type / Scope**: Declarative Scaffold for `mdk init <model> --pipeline batch_inference_pipeline`
*   **Rationale**: Enables 1-command initialization of a pure-YAML batch model containing both `${model_name}_training` and `${model_name}_batch_inference` pipelines.
*   **Proposed Changes**: Define `images`, dual `pipelines`, 6 `components`, `schedules`, `batch_prediction`, `model_registry`, `model_monitoring`, and `additional_pipeline_labels`.

#### 9. [`templates/images/serving/app/main.py`](../../../templates/images/serving/app/main.py) ([Modify])
*   **Type / Scope**: FastAPI Custom Serving Application
*   **Rationale**: Supports `batch_size` up to `5000` and dynamically strips arbitrary passthrough primary keys without hardcoding column names.
*   **Proposed Changes**: Raise `PredictRequest.instances` `max_length` to `5000`; resolve `expected_features` from `model.feature_names_in_` (with `feature_columns.json` fallback); validate required features (`HTTP 422` if missing) and slice `df = df[expected_features]`.

#### 10. [`templates/images/serving/Dockerfile`](../../../templates/images/serving/Dockerfile) ([Modify])
*   **Type / Scope**: Custom Serving Container Dockerfile
*   **Rationale**: Prevents single-process Python GIL serialization when Vertex AI's batch dispatcher sends concurrent HTTP mini-batches per replica.
*   **Proposed Changes**: Pass `--workers ${WEB_CONCURRENCY:-2}` to `uvicorn app.main:create_app --factory`.

#### 11. [`templates/monitoring/vertex_drift_monitor/component.py`](../../../templates/monitoring/vertex_drift_monitor/component.py) ([Modify])
*   **Type / Scope**: KFP v2 `monitor` Slot Template
*   **Rationale**: Allows `batch_inference_pipeline` to omit `preprocess` (`baseline_dataset_uri=""`) and enforces latest-window drift scoping (`target_dataset_query`).
*   **Proposed Changes**: Default `baseline_dataset_uri: str = ""`; interpolate `{project_id}` / `{bq_dataset_id}` on config `baseline_dataset_uri` when input is empty; bind `serving_target.metadata.get("target_dataset_query")` while clearing `target_dataset_uri` and `target_endpoint`.

#### 12. [`src/mdk/model/monitoring/providers/vertex.py`](../../../src/mdk/model/monitoring/providers/vertex.py) ([Modify])
*   **Type / Scope**: Vertex AI Model Monitoring v2 Provider (`src/mdk/`)
*   **Rationale**: Fixes query-shadowing bug in `_build_monitoring_input` where `dataset_uri.startswith("bq://")` took precedence over `query`.
*   **Proposed Changes**: Evaluate `if query: return ml_monitoring.spec.MonitoringInput(query=query)` **first** in `_build_monitoring_input`.

#### 13. [`src/mdk/cli/run.py`](../../../src/mdk/cli/run.py) & [`src/mdk/pipeline_tools/execute_pipeline.py`](../../../src/mdk/pipeline_tools/execute_pipeline.py) ([Modify])
*   **Type / Scope**: Pipeline Compilation, Sibling Spec Upload, & Agnostic Schedule Sync (`src/mdk/`)
*   **Rationale**: Enables independent per-pipeline schedules (`schedules.<pipeline_name>`), prevents overlapping batch runs (`max_concurrent_run_count=1`), and guarantees `ct-submission-service` always finds a compiled `<training_pipeline>.yml` spec on GCS.
*   **Proposed Changes**: Compile and upload sibling pipeline YAML specs during `mdk run`; resolve `cron_schedule` from `general_config["schedules"][pipeline_name]` (pausing/deleting existing schedule if `None`, falling back to `training.cron_schedule` only when `len(pipelines) == 1`); pass `max_concurrent_run_count=1` to `job.create_schedule(...)`.

#### 14. [`src/mdk/cli/init.py`](../../../src/mdk/cli/init.py) ([Modify])
*   **Type / Scope**: Template-Agnostic Model Scaffolder & Cloner (`src/mdk/`)
*   **Rationale**: Ensures `mdk init <new_model> --from shipment_delay_batch` re-keys multi-pipeline `schedules:` entries and batch output table names without collisions.
*   **Proposed Changes**: Rebase `batch_prediction.output_uri` table suffix and re-key `schedules` (plus `environments.<env>.schedules`) via `key_map`.

#### 15. `models/shipment_delay_batch/config/pipeline_config.yml` & `models/shipment_delay_batch/config/config.yml` ([Create])
*   **Type / Scope**: Declarative Batch Showcase Model Instance (`models/`)
*   **Rationale**: Provides a ready-to-validate and ready-to-run config-only batch model instance.
*   **Proposed Changes**: Configure `shipment_delay_batch_training` + `shipment_delay_batch_inference` with `n1-standard-2` × `1` replica in `dev`, `batch_size: 1000`, `clustering_columns: ["shipment_id"]`, inline drift monitoring, and auto-retraining.

#### 16. [`scripts/seed_data.py`](../../../scripts/seed_data.py) & [`scripts/simulate_drift.py`](../../../scripts/simulate_drift.py) ([Modify])
*   **Type / Scope**: Isolated Demo Data Seeding & Drift Simulation Utilities (`scripts/`)
*   **Rationale**: Seeds unlabeled batch inference rows (`shipment_delays_unlabeled`) and injects winter-storm batch drift without touching core `src/mdk/` or `templates/`.
*   **Proposed Changes**: Populate `batch_prediction.input_uri` (`df.drop(columns=["is_delayed"])`) in `seed_data.py` when configured; support batch input drift injection in `simulate_drift.py`.

#### 17. `README_BATCH_JOB.md` ([Create]) & [`README.md`](../../../README.md) ([Modify])
*   **Type / Scope**: Architecture & End-to-End Lifecycle Documentation
*   **Rationale**: Explains MDK alignment, architectural divergence vs. `vertex_online_endpoint`, 1M-row scaling, batch frequency selection, and the copy-paste lifecycle runbook.
*   **Proposed Changes**: Create `README_BATCH_JOB.md` and link it from `README.md`.

#### 18. `tests/unit/test_batch_prediction_and_consolidation.py` ([Create]), [`tests/unit/test_templates_and_serving.py`](../../../tests/unit/test_templates_and_serving.py) ([Modify]), [`tests/unit/test_framework_compiler_and_cli.py`](../../../tests/unit/test_framework_compiler_and_cli.py) ([Modify]), & [`tests/unit/test_vertex_providers_and_registry.py`](../../../tests/unit/test_vertex_providers_and_registry.py) ([Modify])
*   **Type / Scope**: Offline Unit, Slot Contract, Agnosticism, & Compilation Test Suite (`tests/unit/`)
*   **Rationale**: Verifies every failure mode, SQL consolidation contract, serving container projection rule, CLI command, and domain-agnostic guardrail offline before cloud submission.
*   **Proposed Changes**: Add unit tests for `src/mdk/model/batch/`, `serving/app/main.py` (`max_length=5000` + arbitrary primary-key projection), `vertex_model_registry`, `vertex_drift_monitor` query precedence, multi-pipeline `schedules` + `mdk init --from`, and zero-domain-column-name AST/string guardrails across `src/mdk/` and `templates/`.

---

### Verification Plan

1.  **Offline Static Analysis, Unit Tests, & KFP Compilation ($0 GCP Spend):**
    *   **Linting & Type Checks**: `uv run ruff check src/ templates/ scripts/ tests/`
    *   **Unit & Contract Suite**: `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`
    *   **Offline Model & Slot Contract Validation**: `uv run mdk list` and `uv run mdk validate` across all models (`shipment_delay_demo`, `shipment_delay_rf`, `shipment_delay_knn`, `shipment_delay_batch`).
2.  **Live GCP End-to-End Smoke Test & Clean Teardown (`fedex-mlops` / `us-central1`):**
    *   Provision infra (`uv run mdk infra up --model shipment_delay_batch --env dev --auto-approve`), seed 6,000 rows (`seed_data.py`), run `shipment_delay_batch_training` (verifying `@champion` + `ModelEvaluation` + `model_card.json` with zero `Endpoints`), and run `shipment_delay_batch_inference` (verifying `BatchPredictionJob`, partitioned canonical BigQuery consolidation, temp-table cleanup, and inline windowed `ModelMonitor` completion).
    *   Tear down all billable runtime GCP resources afterward while **strictly preserving IAM Service Accounts (`mdk-pipeline-dev-sa`, `mdk-ct-runner-dev-sa`, `mdk-ct-trigger-dev-sa`) and GitHub Actions Workload Identity Federation (`github-actions-dev-pool` / `github-oidc`)**.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with go/egm-plugin*
