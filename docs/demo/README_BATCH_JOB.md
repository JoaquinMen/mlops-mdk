# Architecture & Lifecycle Guide: Managed Vertex AI Batch Prediction in MDK (`shipment_delay_batch`)

This guide explains how `fedex-mlops` implements **managed Vertex AI Batch Inference (`BatchPredictionJob`)** as an endpoint-free alternative to 24/7 online `Vertex AI Endpoints`, why batch workloads require a decoupled two-pipeline topology compared to [`e2e_ct_pipeline`](../../templates/pipelines/e2e_ct_pipeline/pipeline.py), how the platform scales to ~1,000,000+ rows without hardcoding domain schemas, and how to run the complete lifecycle from infrastructure provisioning through drift-triggered Continuous Training (CT).

---

## 1. How Batch Inference Follows the MDK Spirit

Every architectural rule of MDK-Lightweight in this repository holds unchanged for batch models:

1. **Pure YAML-Only Model Instances (`models/<name>/`)**: [`models/shipment_delay_batch/`](../../models/shipment_delay_batch/config/pipeline_config.yml) contains **zero `.py` or `.jinja` files**—only declarative `pipeline_config.yml`, `config.yml`, and environment bindings under `state/<env>.yml`. Data scientists swap preprocessing (`bq_tabular` vs. `vertex_feature_store`), algorithms (`xgboost_sklearn`, `random_forest_sklearn`, `knn_sklearn`), worker sizing, or cron schedules strictly in YAML.
2. **Pipeline Templates Own Their `SLOT_CONTRACTS` & `scaffold/`**: Both [`ct_training_pipeline`](../../templates/pipelines/ct_training_pipeline/pipeline.py) and [`batch_inference_pipeline`](../../templates/pipelines/batch_inference_pipeline/pipeline.py) declare static `SLOT_CONTRACTS` verified offline by `uv run mdk validate` before spending Cloud Build or Vertex AI compute, and ship ready-to-copy `scaffold/` configs for `mdk init`.
3. **100% Domain- and Template-Agnostic Core (`src/mdk/` & `templates/`)**:
   - **Zero hardcoded primary keys in serving**: [`templates/images/serving/app/main.py`](../../templates/images/serving/app/main.py) inspects `model.feature_names_in_` dynamically from the loaded `model.joblib` artifact (with an optional `feature_columns.json` fallback) and slices `df = df[expected_features]`. Whether an input BigQuery table carries `shipment_id`, `customer_uuid`, composite tenant keys, or event timestamps, `/predict` ignores extra passthrough columns automatically while still returning `HTTP 422` if any required model feature is missing.
   - **Zero hardcoded schemas in BigQuery consolidation**: [`src/mdk/model/batch/runner.py`](../../src/mdk/model/batch/runner.py) inspects `bq_client.get_table(temp_table).schema` at runtime to copy all passthrough source columns into the canonical output table alongside generic MLOps audit columns (`prediction_score`, `prediction_timestamp`, `batch_window_id`, `model_version_id`). Optional clustering keys (such as `clustering_columns: ["shipment_id"]`) live exclusively inside `models/<model>/config/config.yml`.

---

## 2. Why Batch Inference Diverges from Online Endpoints (`vertex_online_endpoint`)

### Why Not Just Swap the `serve` Slot Inside `e2e_ct_pipeline`?

In [`e2e_ct_pipeline/pipeline.py`](../../templates/pipelines/e2e_ct_pipeline/pipeline.py), `serve` and `monitor` execute inside `dsl.If(evaluate_task.outputs["is_blessed"] == True)`. That coupling fits **online** serving—where promoting a new `@champion` immediately updates live `Endpoint` traffic—but breaks **batch** workloads in three ways:

1. **Scoring cannot depend on retraining**: Running `preprocess -> train -> evaluate` on every hourly or daily scoring batch wastes compute and mutates model versions unnecessarily.
2. **Rejected Challengers would halt production scoring**: Whenever a Challenger fails to beat `@champion` (`is_blessed == False`), a batch step nested inside `dsl.If(is_blessed == True)` is skipped, leaving downstream consumers with no predictions.
3. **First-run monitoring ordering**: In a batch system, no canonical predictions table exists until the first `BatchPredictionJob` finishes. Running `vertex_drift_monitor` at the end of *training* fails with BigQuery `NotFound`; drift evaluation belongs immediately after `batch_predict` writes a fresh batch window.

### Online Endpoint vs. Decoupled Batch Architecture

| Dimension | Online Endpoint (`e2e_ct_pipeline`) | Managed Batch Job (`ct_training_pipeline` + `batch_inference_pipeline`) |
| :--- | :--- | :--- |
| **KFP Pipelines per Model** | 1 (`<model>_e2e`) | 2 (`<model>_training` + `<model>_batch_inference`), scaffolded together |
| **Promotion Slot** | `serve`: [`vertex_online_endpoint`](../../templates/serving/vertex_online_endpoint/component.py) (Registry + 24/7 `Endpoint`) | `register`: [`vertex_model_registry`](../../templates/registration/vertex_model_registry/component.py) (Registry `@champion` + `ModelEvaluation` + `model_card.json`, **0 Endpoints**) |
| **Inference Execution** | Synchronous HTTP `/predict` on live `Endpoint` | `batch_predict`: [`vertex_batch_prediction`](../../templates/serving/vertex_batch_prediction/component.py) (`Model.batch_predict` against `@champion`) |
| **Idle Compute Cost** | ~$70–$95/month per `n1-standard-2` replica | **$0/month idle**; bills only ~8–12 min of worker VM uptime per batch (~$0.02/dev run) |
| **Practical Latency Floor** | Milliseconds (real-time) | **~Hourly+ (`0 * * * *`)** due to ~5–12 min KFP + worker VM cold start |
| **Drift Monitoring Target** | `vertexEndpointLogs` rolling `24h` window | Inline on-demand `ModelMonitor` query scoped to latest `batch_window_id` slice |
| **Retraining Loop Effect** | Immediately rolls `@champion` onto live `Endpoint` | Updates `@champion` in Model Registry; next scheduled batch run picks it up |

```mermaid
flowchart TB
    subgraph TrainPipe["Pipeline 1: shipment_delay_batch_training (ct_training_pipeline)"]
        Prep["preprocess:\nbq_tabular / vertex_feature_store"] --> Train["train:\nxgboost / rf / knn"]
        Train --> Eval["evaluate:\nchampion_challenger"]
        Eval -->|"dsl.If(is_blessed == True)"| Reg["register:\nvertex_model_registry\n(Zero Endpoints)"]
    end

    Reg -->|"Uploads model.joblib + serving image\nPromotes @champion + Evaluations + Model Card"| VMR[("Vertex AI\nModel Registry")]

    subgraph BatchPipe["Pipeline 2: shipment_delay_batch_inference (batch_inference_pipeline)"]
        Cron["PipelineJobSchedule\nschedules.shipment_delay_batch_inference\n(max_concurrent_run_count=1)"] --> BP["batch_predict:\nvertex_batch_prediction"]
        VMR -.->|"Resolves @champion"| BP
        BQIn[("BigQuery Table / View\nshipment_delays_unlabeled")] --> BP
        BP -->|"1. BatchPredictionJob -> temp predictions_<ts>\n2. Error-rate gate (<= max_error_rate)\n3. Partitioned DELETE+INSERT by batch_window_id\n4. DROP temp table"| BQOut[("Canonical Partitioned BQ Table\nPARTITION BY DATE(prediction_timestamp)\nCLUSTER BY batch_window_id, shipment_id")]
        BP -->|"dsl.If(run_monitoring == True)\nserving_target + target_dataset_query"| Mon["monitor:\nvertex_drift_monitor"]
        BQOut -.->|"Latest batch_window_id slice only"| Mon
    end

    Mon -->|"totalAnomaliesCount > 0\nCloud Monitoring -> Pub/Sub"| CT["Cloud Run:\nct-submission-service"]
    CT -->|"Submits shipment_delay_batch_training;\nnext batch uses new @champion"| Prep
```

---

## 3. Scaling to ~1,000,000+ Rows & Choosing Batch Frequency

### How `batch_size`, `starting_replica_count`, and Partitioned Consolidation Work Together

1. **`batch_size` (`1000` default, `<= 5000`) is the internal HTTP mini-batch size—not a row cap**:
   - Vertex AI caps each localhost HTTP `POST /predict` request sent to custom containers at **1.5 MB**.
   - At `batch_size: 1000`, a 1,000,000-row BigQuery table is split into `1,000` internal HTTP requests (~300–500 KB each for narrow tabular schemas—well below 1.5 MB and below `PredictRequest`'s `max_length=5000`). If a model has hundreds of wide features, lower `batch_size` (e.g., `200`) in `config.yml` without rebuilding images.
2. **Use `starting_replica_count` for horizontal scale (custom containers do not autoscale)**:
   - Vertex AI `BatchPredictionJob` partitions BigQuery input data **up-front at job startup** and **ignores `max_replica_count`** on custom containers. Set `starting_replica_count: 4` (under `environments.prod.batch_prediction`) to split 1,000,000 rows across 4 parallel VMs (`250` mini-batches per VM), while [`serving/Dockerfile`](../../templates/images/serving/Dockerfile) runs `--workers ${WEB_CONCURRENCY:-2}` so concurrent mini-batches saturate multiple vCPUs instead of serializing on a single Python GIL.
3. **Partition-pruned `batch_window_id` consolidation (no full-table `MERGE`)**:
   - Vertex AI writes raw batch output to a new `predictions_<timestamp>` table per run. Instead of leaving table clutter or running a full-table `MERGE` against tens of millions of historical rows, `vertex_batch_prediction` executes a parameterized BigQuery transaction (`DELETE` + `INSERT` filtered by `DATE(prediction_timestamp)` and `batch_window_id`) into the canonical table and drops `predictions_<timestamp>`. Retrying the same `batch_window_id` is idempotent and scans only one date partition.
   - Inline `vertex_drift_monitor` then queries **only** `WHERE DATE(prediction_timestamp) = '<date>' AND batch_window_id = '<id>'`, preventing historical baseline predictions from diluting recent feature drift.

### How to Decide Batch Frequency (and Scheduling with Vertex AI Pipelines)

- **Minimum practical cadence (~hourly `0 * * * *` or slower)**: KFP pod boot plus `BatchPredictionJob` VM startup takes ~5–12 minutes before scoring begins. Sub-15-minute latency SLAs belong on `vertex_online_endpoint`; hourly, every-6-hours, nightly, or weekly workloads belong on `batch_inference_pipeline`.
- **Rule of thumb**: Set `schedules.<model>_batch_inference` in `config.yml` to `max(upstream BigQuery table/view refresh interval, business consumption SLA)`. [`execute_pipeline.py`](../../src/mdk/pipeline_tools/execute_pipeline.py) syncs native Vertex AI `PipelineJobSchedule` resources (`max_concurrent_run_count=1`) per pipeline key—and deletes stale schedules automatically if a schedule is set back to `null`.

---

## 4. End-to-End Lifecycle Runbook (`shipment_delay_batch`)

### Step 1: Validate Slot Contracts & Compile Both Pipelines Offline ($0 Cloud Spend)

```bash
# Inspect all configured models and their bound pipelines/slots
uv run mdk list

# Validate AST slot contracts and compile both KFP v2 pipeline specs into .build/
uv run mdk validate --model shipment_delay_batch
```

*(Optional: to scaffold a brand-new batch model from scratch or clone `shipment_delay_batch`, run `uv run mdk init my_batch_model --pipeline batch_inference_pipeline` or `uv run mdk init my_batch_model --from shipment_delay_batch`.)*

### Step 2: Lift Infrastructure & Seed Baseline + Unlabeled Batch Data

```bash
# 1. Provision GCS, BigQuery (ml_dataset), Artifact Registry, Pub/Sub, Monitoring Alert & Cloud Run CT service
uv run mdk infra up --model shipment_delay_batch --env dev --project fedex-mlops --region us-central1 --auto-approve

# 2. Seed 6,000 labeled training rows, baseline feature rows, AND unlabeled batch input rows
#    (shipment_delays_unlabeled retains shipment_id + dispatch_timestamp + 7 features without is_delayed)
uv run python scripts/seed_data.py --model shipment_delay_batch --env dev --rows 6000
```

### Step 3: Run Initial Training & Endpoint-Free `@champion` Registration

```bash
# Builds standard + serving images via Cloud Build, compiles both pipelines (uploading both YAML specs
# to GCS so ct-submission-service has shipment_delay_batch_training.yml ready), trains XGBoost,
# runs the Champion/Challenger gate, and registers @champion + ModelEvaluation + model_card.json.
uv run mdk run shipment_delay_batch_training --env dev --wait
```

Verify in the Google Cloud Console that **Vertex AI -> Model Registry** shows `shipment-delay-batch-predictor` (`@champion` alias, populated **Evaluations** tab) while **Vertex AI -> Online prediction -> Endpoints** has **zero** endpoints created for this model.

### Step 4: Run Managed `BatchPredictionJob`, Canonical Consolidation & Windowed Drift Check

```bash
# Reuses existing @sha256 container digests (--skip-image-build), resolves @champion, runs Vertex AI
# BatchPredictionJob, consolidates 6,000 rows into ml_dataset.shipment_delay_batch_predictions,
# drops temp predictions_<ts>, and runs inline ModelMonitor on the new batch_window_id slice.
uv run mdk run shipment_delay_batch_inference --env dev --skip-image-build --wait
```

Inspect the consolidated, partitioned BigQuery predictions table (confirming `shipment_id` and `dispatch_timestamp` passed through dynamically alongside `prediction_score`, `batch_window_id`, and `model_version_id`):

```bash
bq query --use_legacy_sql=false \
  'SELECT shipment_id, dispatch_timestamp, prediction_score, batch_window_id, model_version_id
   FROM `fedex-mlops.ml_dataset.shipment_delay_batch_predictions`
   ORDER BY prediction_timestamp DESC
   LIMIT 10'
```

### Step 5: Simulate Batch Drift & Trigger Closed-Loop Continuous Training

```bash
# 1. Replace shipment_delays_unlabeled with winter-storm drifted shipments (and append labeled storm
#    feedback to shipment_delays_train so Challenger v2 learns the new regime during retraining)
uv run python scripts/simulate_drift.py --model shipment_delay_batch --env dev --rows 600 --online-requests 0

# 2. Run the next batch inference window against the drifted input table
uv run mdk run shipment_delay_batch_inference --env dev --skip-image-build --wait
```

What happens automatically end-to-end:
1. `vertex_batch_prediction` scores the 600 drifted rows into a new `batch_window_id` slice inside `shipment_delay_batch_predictions`.
2. Inline `vertex_drift_monitor` evaluates Jensen-Shannon / L-infinity divergence **strictly on that `batch_window_id` slice** (undiluted by the earlier 6,000 normal rows) and logs `totalAnomaliesCount > 0`.
3. Cloud Monitoring's log-matched alert publishes to Pub/Sub (`mdk-ct-triggers-dev`), invoking authenticated Cloud Run `ct-submission-service`.
4. `ct-submission-service` looks up `retraining-configs/monitor-<MONITOR_ID>/retraining_config.yml` on GCS and submits `shipment_delay_batch_training`.
5. Challenger v2 trains on the updated rolling window, beats `@champion` v1 on holdout ROC-AUC, and promotes `@champion` to version `2` in Vertex AI Model Registry—so the next scheduled `shipment_delay_batch_inference` run automatically scores with `model_version_id = "2"`.

### Step 6: Clean Teardown (Preserving IAM Service Accounts & WIF)

When tearing down a demo environment, destroy billable runtime resources (`mdk infra destroy` or targeted resource cleanup) while preserving the shared IAM Service Accounts (`mdk-pipeline-dev-sa`, `mdk-ct-runner-dev-sa`, `mdk-ct-trigger-dev-sa`) and GitHub Actions Workload Identity Federation (`github-actions-dev-pool` / `github-oidc`).
