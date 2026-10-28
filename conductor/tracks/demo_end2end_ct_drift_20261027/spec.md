# Specification: `demo-end2end-ct-drift`

## 1. Overview & Problem Statement
We need a client-extensible, model-agnostic MLOps framework on Google Cloud built on **MLOps Development Kit - Lightweight (`mdk-lightweight`)**. Clients must be able to upload reusable ML building blocks (batch models, streaming models, custom/BYOC preprocessing, trainers, evaluators) into `templates/` and onboard new models purely via declarative YAML configuration files under `models/<model_name>/`.

For the showcase demonstration, `templates/pipelines/` must contain **strictly one Kubeflow Pipeline** (`templates/pipelines/e2e_ct_pipeline/pipeline.py`), and `mdk` must provision single-project Google Cloud resources, train, evaluate, register, deploy, and continuously retrain a **Logistics Shipment Delay Prediction** model using both **scheduled Cron** and **real-time Data Drift** triggers.

---

## 2. Functional Requirements & Interfaces

### FR-1: Unified Monorepo & Isolated Per-Model `.build/` Compilation
- Vendor and extend `mdk-lightweight` in `src/mdk/` (`pyproject.toml` managed by `uv`).
- Introduce `ModelPaths(model_dir=...)` in `src/mdk/util/framework.py` and `MDK_ACTIVE_MODEL_DIR` support so shared components in `templates/` never hardcode `parent.parent.parent / "config"`.
- Compile KFP v2 component and pipeline YAML specs into `models/<model_name>/.build/{components,pipelines}/` so `templates/` stays 100% pure source code.
- Support **Google Cloud Build** by default in `src/mdk/pipeline_tools/build_images.py` via temporary `cloudbuild.yaml` configs (`gcloud builds submit . --config=...`) with `@sha256` digest resolution, preserving `--local-docker` as an opt-in flag.

### FR-2: Native Vertex AI Model Registry Alias Strategy (`AliasModelStrategy`)
- Extend `ModelReferenceConfig` (`src/mdk/config/shared_models.py`) and `src/mdk/model/registry/strategies.py` with `AliasModelStrategy` to resolve arbitrary Vertex AI version aliases (`champion`, `challenger`, etc.) in Single-Project MDK Lite Mode (zero Cloud SQL Expanded Model Registry required).

### FR-3: Standardized Composable Template Slots & Single KFP Pipeline
`templates/pipelines/` contains **strictly 1 pipeline** (`e2e_ct_pipeline/pipeline.py`) assembling 5 standardized slots enforced offline by `mdk validate`:
1. **`preprocess`** (`templates/preprocessing/bq_tabular/component.py`):
   - Queries BigQuery via parameterized/validated table identifiers, checks/reports missing values, performs **chronological (time-aware) train/val/test split** (`70% / 15% / 15%`) **before** any transformer fitting (`ml-best-practices`), writes Parquet artifacts, and emits `baseline_dataset_uri`.
2. **`train`** (`templates/training/xgboost_sklearn/component.py`):
   - Fits a unified `sklearn.pipeline.Pipeline` (`ColumnTransformer` with `SimpleImputer` + `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")` + `XGBClassifier`) strictly on `train_dataset`, evaluates early stopping / validation metrics on `val_dataset`, and serializes `model.joblib` into `trained_model`.
3. **`evaluate`** (`templates/evaluation/champion_challenger/component.py`):
   - Scores Challenger on held-out `test_dataset` (ROC-AUC, PR-AUC, F1, Accuracy, Confusion Matrix).
   - Queries Vertex AI Model Registry for live `champion` alias; if found, downloads and scores Champion on the exact same `test_dataset`.
   - Writes lowercase JSON boolean `"true"` or `"false"` to `is_blessed: dsl.OutputPath(bool)` based on `min_absolute_threshold` and `min_improvement_over_champion`, and logs metrics to Vertex AI Experiments.
4. **`serve`** (`templates/serving/vertex_online_endpoint/component.py`):
   - Executed inside `dsl.Condition(is_blessed == True)`.
   - Resolves `tabular-serving` image URI in Artifact Registry, uploads model version with `champion` alias (`is_default_version=True`), deploys 100% traffic to Vertex AI Online Endpoint (`shipment-delay-endpoint`), and outputs `serving_target` (`endpoint.resource_name`).
5. **`monitor`** (`templates/monitoring/vertex_drift_monitor/component.py`):
   - Configures Vertex AI Model Monitoring v2 (`ModelMonitor` + schedule) comparing serving inputs against `baseline_dataset_uri` with Cloud Monitoring Notification Channel (`retrain_alerts`), and uploads `retraining_config.yml` keyed by `monitor-<MONITOR_ID>` pointing to the immutable compiled KFP pipeline spec URI.

### FR-4: Lightweight Custom Prediction Container (`templates/images/serving/`)
- FastAPI service (`app/main.py`) listening on `AIP_HTTP_PORT` (default `8080`) with `AIP_HEALTH_ROUTE` (`/health`) and `AIP_PREDICT_ROUTE` (`/predict`).
- Validates incoming JSON `{"instances": [{...}]}` with Pydantic, constructs `pd.DataFrame` preserving feature column names (1-to-1 match with `feature_fields_schema_map` in Model Monitoring v2), and returns positive-class delay probabilities via `predict_proba()`.

### FR-5: Single-Project Terraform Lite + Continuous Training Service
- `infra/terraform-lite/`: Native `google` / `google-beta` resources provisioning APIs, GCS buckets (`<project>-data`, `<project>-tfstate`), Artifact Registry (`ml-pipelines-repo` Docker, `mdk-python-repo` Python, `kfp-templates-repo` KFP), BigQuery dataset (`ml_dataset`), least-privilege Service Accounts (`pipeline-sa`, `ct-trigger-sa`), Pub/Sub (`mdk-ct-triggers` + push subscription + publisher bindings for `gcp-sa-monitoring-notification`, `gcp-sa-aiplatform`, `gcp-sa-aiplatform-mm`), `google_monitoring_notification_channel.retrain_alerts`, Cloud Run v2 `ct-submission-service`, and `cloud-resources.yaml`.
- `services/ct_submission_service/`: FastAPI Cloud Run service decoding Pub/Sub push notifications, ignoring payloads with non-empty `job_error`, extracting `<MONITOR_ID>` from `model_monitoring_job_name` (or Cloud Monitoring incident labels), checking active/recent `PipelineJob` runs within `CT_COOLDOWN_MINUTES`, and submitting a Vertex AI `PipelineJob` (`pipeline_trigger_source=drift_alert`).
- `mdk infra up / destroy`: Automates state bucket bootstrap, `ct-submission-service` Cloud Build, two-pass IAM apply, and `models/<model>/state/<env>.yml` generation.

### FR-6: Standalone Logistics Shipment Delay Demo Scripts & GitOps Workflows
- `scripts/seed_data.py` & `scripts/shipment_generator.py`: Generates 25,000 realistic Logistics Shipment records and loads `shipment_delays_train` and `shipment_delays_baseline` into BigQuery while keeping `src/mdk/` 100% domain-agnostic.
- `scripts/predict_endpoint.py`: Sends live synthetic inference requests (`normal`, `storm`, `spot_longhaul`) to `shipment-delay-endpoint` and prints predicted delay probabilities and latency.
- `scripts/simulate_drift.py`: Injects winter-storm hub congestion shift into `shipment_delays_train`, sends live online prediction requests to `shipment-delay-endpoint`, writes `shipment_serving_window` to BigQuery, and runs an immediate on-demand `ModelMonitoringJob` to trigger closed-loop retraining in ~90 seconds.
- `.github/workflows/` & `README.md`: CI validation workflow (`validate_templates.yml`), CD build/deploy workflow (`build_and_deploy_pipelines.yml`), one-click **Retrain & Challenge Champion Model** workflow (`retrain_and_challenge.yml` with keyless Workload Identity Federation and `mdk run --skip-image-build`), Random Forest template walkthrough (`README_RANDOM_FOREST_DEMO.md`), and client plug-in authoring contracts for Batch (`vertex_batch_predict`), Streaming (`Dataflow RunInference`), and BYOC preprocessing.

---

## 3. Non-Functional, ML & Security Requirements
- **Zero Training-Serving Skew**: Preprocessing transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) are fit exclusively on `train_dataset` after chronological splitting and bundled with `XGBClassifier` in a single `model.joblib`.
- **Security Controls**:
  - Strict Pydantic input validation and payload size bounds on `/predict` and `/` Pub/Sub push endpoints.
  - Strict security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Content-Security-Policy: default-src 'none'`, `Cache-Control: no-store`) on HTTP services.
  - Parameterized SQL / validated BigQuery table identifiers (`^[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+(\.[a-zA-Z0-9_-]+)?$`) preventing SQL injection.
  - Subprocess calls use strict argument lists (`shell=False`) and validated directory boundaries.
  - All local test servers bind strictly to `127.0.0.1` (never `0.0.0.0`).
  - Cloud Run `ct-submission-service` enforces IAM authentication (`INGRESS_TRAFFIC_INTERNAL_ONLY` / authenticated OIDC push SA `ct-trigger-sa`).
- **Test Coverage**: `>80%` unit and offline E2E pipeline test coverage via `pytest-cov`.

---

## 4. Acceptance Criteria
1. `templates/pipelines/` contains **strictly 1 pipeline** (`e2e_ct_pipeline/pipeline.py`), and `models/shipment_delay_demo/` contains **zero Python files** (YAML configs only).
2. `uv run mdk validate --model shipment_delay_demo` passes all YAML schema and Slot I/O contract checks.
3. Offline compilation produces valid KFP v2 IR YAML under `models/shipment_delay_demo/.build/` with `templates/` completely untouched by build artifacts.
4. Offline end-to-end execution of `preprocess -> train -> evaluate` (both cold-start blessed and regression non-blessed scenarios), `tabular-serving` HTTP `/predict`, and `ct_submission_service` Pub/Sub drift webhook (valid drift, `job_error` skip, cooldown skip) passes with `>80%` test coverage and zero `ruff` errors.
5. Upon user authorization in Phase 5, the 4-command GCP workflow provisions infrastructure, trains/deploys Champion v1, and triggers drift-driven Retraining Run #2 on project `fedex-mlops`.
