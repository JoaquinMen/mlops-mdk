# Client Demo Guide: Managed Vertex AI Batch Inference, Partitioned Consolidation & Windowed Drift Retraining

This runbook walks through a live demonstration of `shipment_delay_batch`, showing how the **template-agnostic MLOps Development Kit (MDK)** delivers **Endpoint-Free `@champion` Promotion**, **Managed Vertex AI `BatchPredictionJob` Execution**, **Partitioned BigQuery Consolidation**, and **Windowed Drift Retraining** using declarative YAML in `models/shipment_delay_batch/config/` with zero domain-specific Python code.

## 1. Architectural Breakdown

The table below maps what changes for decoupled batch inference versus what stays untouched from the online serving catalog.

| Layer | Component / Path | Action Required | Architectural Outcome |
| :--- | :--- | :---: | :--- |
| **Decoupled KFP Pipelines** | [`ct_training_pipeline/pipeline.py`](../../templates/pipelines/ct_training_pipeline/pipeline.py) & [`batch_inference_pipeline/pipeline.py`](../../templates/pipelines/batch_inference_pipeline/pipeline.py) | **Built into catalog** | Separates retraining cadence from hourly or nightly scoring while declaring static `SLOT_CONTRACTS` and dual-pipeline [`scaffold/`](../../templates/pipelines/batch_inference_pipeline/scaffold/pipeline_config.yml) files |
| **Core Batch SDK** | [`src/mdk/model/batch/`](../../src/mdk/model/batch/runner.py) | **Built into MDK** | Submits GAPIC `BatchPredictionJob` (`InstanceConfig(instance_type="object")`), enforces row error gates, and runs parameterized BigQuery `DELETE` + `INSERT` consolidation with zero domain column names |
| **Preprocess / Train / Evaluate** | [`bq_tabular`](../../templates/preprocessing/bq_tabular/component.py) / [`vertex_feature_store`](../../templates/preprocessing/vertex_feature_store/component.py), [`xgboost_sklearn`](../../templates/training/xgboost_sklearn/component.py), [`champion_challenger`](../../templates/evaluation/champion_challenger/component.py) | **0 changes** | Reuses chronological splitting, ML Metadata lineage stamping, unified `ColumnTransformer` + estimator artifacts, and Champion/Challenger holdout gates |
| **Endpoint-Free Register Slot** | [`templates/registration/vertex_model_registry/component.py`](../../templates/registration/vertex_model_registry/component.py) | **Bound in YAML** | Registers blessed models under `@champion`, populates the Model Registry **Evaluations** tab, and writes `model_card.json` to GCS with **0** `Endpoints` (\$0/month idle compute) |
| **Batch Predict Slot & Serving Image** | [`templates/serving/vertex_batch_prediction/component.py`](../../templates/serving/vertex_batch_prediction/component.py) & [`templates/images/serving/`](../../templates/images/serving/app/main.py) | **Bound in YAML** | Projects incoming BigQuery rows onto `model.feature_names_in_` dynamically (up to `5,000` instances per mini-batch across multi-worker `uvicorn`), preserving arbitrary primary keys and timestamps |
| **Windowed Drift Monitor & CT Plane** | [`templates/monitoring/vertex_drift_monitor/component.py`](../../templates/monitoring/vertex_drift_monitor/component.py) + Cloud Run [`ct-submission-service`](../../services/ct_submission_service/main.py) | **0 infra edits** | Evaluates feature drift strictly on the newly written `batch_window_id` slice and routes anomalies through Pub/Sub + Cloud Run to trigger `shipment_delay_batch_training` |
| **Model Instance** | [`models/shipment_delay_batch/`](../../models/shipment_delay_batch/config/pipeline_config.yml) | **YAML config only** | Contains zero `.py` files: only `pipeline_config.yml`, `config.yml`, and environment bindings under `state/<env>.yml` |

```mermaid
flowchart LR
    subgraph TrainPlane["1. Training & Endpoint-Free Governance Plane"]
        Prep["preprocess + train<br/>(bq_tabular / Feature Store + XGBoost)"]
        Eval["evaluate: champion_challenger<br/>(Holdout ROC-AUC Gate)"]
        Reg["register: vertex_model_registry<br/>(@champion + Evaluations Tab +<br/>model_card.json, 0 Endpoints)"]
        Prep --> Eval -->|"is_blessed == True"| Reg
    end

    subgraph BatchPlane["2. Managed Batch Scoring & Consolidation Plane"]
        InBQ[("Unlabeled BigQuery Table<br/>shipment_delays_unlabeled<br/>(keys + timestamps + features)")]
        BP["batch_predict: vertex_batch_prediction<br/>(BatchPredictionJob -> error gate -> <br/>DELETE+INSERT tx -> drop temp table)"]
        OutBQ[("Canonical Partitioned Table<br/>PARTITION BY DATE(prediction_timestamp)<br/>CLUSTER BY batch_window_id, shipment_id")]
        Reg -.->|"Resolves @champion"| BP
        InBQ --> BP --> OutBQ
    end

    subgraph DriftPlane["3. Windowed Drift & Closed-Loop CT Plane"]
        Mon["monitor: vertex_drift_monitor<br/>(On-Demand Query Scoped to<br/>Latest batch_window_id)"]
        CT["Cloud Monitoring -> Pub/Sub -><br/>Cloud Run ct-submission-service"]
        OutBQ -->|"target_dataset_query"| Mon -->|"totalAnomaliesCount > 0"| CT
        CT -->|"Triggers shipment_delay_batch_training"| Prep
    end
```

## 2. Live Demo Flow

```bash
uv run mdk list
uv run mdk validate --model shipment_delay_batch

uv run mdk infra up --model shipment_delay_batch --env dev --project fedex-mlops --region us-central1 --auto-approve
uv run python scripts/seed_data.py --model shipment_delay_batch --env dev --rows 6000

uv run mdk run shipment_delay_batch_training --env dev --wait
uv run mdk run shipment_delay_batch_inference --env dev --skip-image-build --wait
```

## 3. Visual Walkthrough

### Act 1: Declarative Two-Pipeline Contract & Schema-Agnostic Passthrough
1. **Open [`models/shipment_delay_batch/config/pipeline_config.yml`](../../models/shipment_delay_batch/config/pipeline_config.yml)**:
   - Show that `models/shipment_delay_batch/` contains **zero `.py` files**.
   - Point out the two decoupled pipeline bindings (`shipment_delay_batch_training` -> `ct_training_pipeline` and `shipment_delay_batch_inference` -> `batch_inference_pipeline`). If a Challenger fails the evaluation gate during training, scheduled batch scoring continues uninterrupted on the existing `@champion`.
2. **Open [`models/shipment_delay_batch/config/config.yml`](../../models/shipment_delay_batch/config/config.yml)**:
   - Show `batch_prediction:` (`input_uri`, `output_uri`, `starting_replica_count`, `batch_size: 1000`, `clustering_columns: [shipment_id]`, `max_error_rate: 0.0`) and per-pipeline `schedules:` (`null` in `dev` for \$0 idle cost; weekly retraining + hourly batch scoring under `environments.prod.schedules`).
   - Explain why no domain column names are hardcoded in [`serving/app/main.py`](../../templates/images/serving/app/main.py) or [`src/mdk/model/batch/runner.py`](../../src/mdk/model/batch/runner.py): `/predict` projects incoming JSON objects dynamically onto `model.feature_names_in_` so arbitrary entity keys (`shipment_id`, `customer_uuid`, composite keys, timestamps) pass straight through into BigQuery.
   - Show that teams can scaffold a new batch model in one command:
     ```bash
     uv run mdk init customs_batch_eta --pipeline batch_inference_pipeline
     # or clone an existing batch model with automatic resource & schedule re-keying:
     uv run mdk init customs_batch_eta --from shipment_delay_batch
     ```

### Act 2: Endpoint-Free `@champion` Promotion & Governance
1. **Run Initial Training (`shipment_delay_batch_training`)**:
   ```bash
   uv run mdk run shipment_delay_batch_training --env dev --wait
   ```
   - `mdk run` builds `standard` and `tabular-serving` via Cloud Build, compiles **both** `shipment_delay_batch_training.yml` and sibling `shipment_delay_batch_inference.yml` to GCS (so `ct-submission-service` has the retraining spec ready), and executes `preprocess -> train -> evaluate -> register`.
2. **GCP Console Checkpoint #1: Vertex AI -> Model Registry -> `shipment-delay-batch-predictor`**:
   - Open version `1` (`champion` alias) and click the **Evaluations** tab to show `auRoc`, `f1`, `precision`, `recall`, confusion matrices, and `model_card.json` in Cloud Storage.
3. **GCP Console Checkpoint #2: Vertex AI -> Online Prediction -> Endpoints**:
   - Confirm that **zero** online `Endpoints` exist for `shipment-delay-batch-predictor`. Between batch runs, worker VM compute drops to **\$0/month**.

### Act 3: Managed `BatchPredictionJob` & Partitioned BigQuery Consolidation
1. **Run Managed Batch Scoring (`shipment_delay_batch_inference`)**:
   ```bash
   uv run mdk run shipment_delay_batch_inference --env dev --skip-image-build --wait
   ```
   - Passing `--skip-image-build` reuses the `@sha256` container digests built in Act 2 and submits the pipeline in ~5 seconds.
2. **GCP Console Checkpoint #3: Vertex AI -> Batch Predictions**:
   - Open the completed `shipment-delay-batch-predictor-batch-...` job (`JOB_STATE_SUCCEEDED`) to show `6,000` unlabeled rows scored across `6` mini-batches of `1,000` instances (`0` failed rows, well below Vertex AI's 1.5 MB HTTP payload ceiling).
3. **GCP Console Checkpoint #4: BigQuery -> `ml_dataset.shipment_delay_batch_predictions`**:
   - Show the table **Details** tab: partitioned by `DAY` on `prediction_timestamp` and clustered by `batch_window_id, shipment_id`.
   - Confirm in the `ml_dataset` explorer that Vertex AI's temporary `predictions_<timestamp>` table was automatically dropped after transactional (`DELETE` + `INSERT`) consolidation.
   - Query the consolidated predictions to show `shipment_id` and `dispatch_timestamp` preserved alongside `prediction_score`, `batch_window_id`, and `model_version_id`:
     ```bash
     bq query --use_legacy_sql=false \
       'SELECT shipment_id, dispatch_timestamp, prediction_score, batch_window_id, model_version_id
        FROM `fedex-mlops.ml_dataset.shipment_delay_batch_predictions`
        ORDER BY prediction_timestamp DESC
        LIMIT 10'
     ```

### Act 4: Windowed Drift Detection & Closed-Loop Retraining
1. **Inject Winter-Storm Batch Drift & Score Next Window**:
   ```bash
   uv run python scripts/simulate_drift.py --model shipment_delay_batch --env dev --rows 600 --online-requests 0
   uv run mdk run shipment_delay_batch_inference --env dev --skip-image-build --wait
   ```
2. **GCP Console Checkpoint #5: Vertex AI -> Model Monitoring -> `shipment-delay-batch-monitor`**:
   - Open the inline monitoring job triggered at the end of `shipment_delay_batch_inference`.
   - Point out two batch-specific behaviors:
     1. **Windowed SQL Target**: `vertex_drift_monitor` evaluates `WHERE DATE(prediction_timestamp) = '<date>' AND batch_window_id = '<window_id>'`, preventing the earlier `6,000` baseline predictions from diluting the `600` drifted rows.
     2. **Closed-Loop Retraining**: Feature drift breaches (`weather_severity_index`, `hub_utilization_pct`) emit `totalAnomaliesCount > 0` to Cloud Monitoring -> Pub/Sub (`mdk-ct-triggers-dev`) -> Cloud Run `ct-submission-service`, which automatically launches `shipment_delay_batch_training` to promote Challenger version `2` as the new `@champion` for subsequent batch windows.

## 4. Offline Verification & Deep-Dive Reference

```bash
uv run mdk validate
CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80
uv run ruff check src templates services scripts tests
uv run mypy src/mdk/model/batch src/mdk/cli/init.py src/mdk/util/framework.py src/mdk/cli/validate.py services/ct_submission_service/main.py scripts templates/images/serving/app/main.py
```

For architectural rationale comparing decoupled batch pipelines against `e2e_ct_pipeline`, 1,000,000-row worker sizing (`starting_replica_count` vs. `batch_size`), and batch cadence selection rules, see [`README_BATCH_JOB.md`](./README_BATCH_JOB.md).
