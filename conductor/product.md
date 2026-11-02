# Product Definition: Agnostic MLOps & Continuous Training Framework

## Vision
Build a client-extensible, model-agnostic MLOps monorepo on Google Cloud powered by **MLOps Development Kit - Lightweight (`mdk-lightweight`)**. The platform decouples **reusable ML building blocks** (`templates/`) from **declarative, config-only model instances** (`models/<model_name>/`), enabling ML teams to onboard batch, streaming, or real-time online models without duplicating pipeline orchestration code.

## Target Users
- **Client Data Scientists & ML Engineers**: Upload reusable preprocessing, training, evaluation, serving, or monitoring components into `templates/` and launch new models solely by authoring YAML configuration files under `models/<model_name>/`.
- **Platform & MLOps Engineers**: Manage single-project Google Cloud infrastructure, CI/CD pipelines, Champion/Challenger promotion governance, and closed-loop Continuous Training (CT) via deterministic `mdk` CLI commands and GitHub Actions.
- **Technical Presenters / Solutions Architects**: Showcase an end-to-end MLOps lifecycle—from GCP provisioning to automated drift-triggered retraining—using a single Kubeflow Pipeline (`templates/pipelines/e2e_ct_pipeline/pipeline.py`) and 4 turnkey CLI commands.

## Core Capabilities
1. **Composable Slot-Based Template Catalog (`templates/`)**:
   - Standardized KFP v2 component slots (`preprocess`, `train`, `evaluate`, `serve`, `monitor`) verified offline via `mdk validate`.
   - Pipeline templates own their contract and defaults: the showcase ships one Kubeflow Pipeline (`templates/pipelines/e2e_ct_pipeline/pipeline.py`) that binds slot modules from `pipeline_config.yml`, declares its `SLOT_CONTRACTS`, and ships a `scaffold/` for `mdk init`. Clients can rename or add pipeline templates without touching `src/mdk/`.
2. **Config-Only Model Instances (`models/<model_name>/`)**:
   - Zero Python or `.jinja`/Copier boilerplate per model.
   - `mdk init <name> --from <existing_model>` clones a ready-to-run instance (configs + GCP state) with unique pipeline, Model Registry, Endpoint, Model Monitor, and Experiment names; `mdk rm <name>` removes local model configs without touching cloud resources.
   - Per-model compiled KFP v2 specs isolated in gitignored `models/<model_name>/.build/`.
3. **Single-Project MDK Lite Mode Infrastructure (`infra/terraform-lite/`)**:
   - Native Vertex AI Model Registry (`champion` / `challenger` version aliases, zero Cloud SQL Expanded Model Registry overhead).
   - Automated `mdk infra up` wrapper handling state bootstrapping, service-agent IAM bindings, and `models/<model>/state/<env>.yml` generation.
4. **Automated Champion/Challenger Governance**:
   - Unified `ColumnTransformer` + `XGBClassifier` artifact (`model.joblib`) eliminating training-serving skew.
   - `kfp.dsl.Condition(is_blessed == True)` promotes a Challenger to `champion` and rolls the Vertex AI Endpoint iff ROC-AUC meets/beats the live Champion and minimum threshold; non-blessed runs log to Vertex AI Experiments without touching production traffic.
5. **Dual-Trigger Closed-Loop Continuous Training (CT)**:
   - **Scheduled Cron Trigger**: Native Vertex AI `PipelineJobSchedule`.
   - **Data Drift Trigger**: Vertex AI Model Monitoring v2 -> Cloud Monitoring Notification Channel -> Pub/Sub (`mdk-ct-triggers`) -> Cloud Run `ct-submission-service` (with `job_error` filtering and cooldown protection) -> automated Vertex AI Retraining `PipelineJob`.
6. **Logistics Shipment Delay Showcase Demo (`scripts/`)**:
   - Standalone demo simulation utilities (`scripts/shipment_generator.py`, `scripts/seed_data.py`, `scripts/predict_endpoint.py`, and `scripts/simulate_drift.py`), keeping `src/mdk/` 100% domain-agnostic.
