# Conductor Project Context Index

Welcome to the **Agnostic MLOps & Continuous Training Framework (`fedex-mlops` / `mlops-mdk`)** Conductor context hub. This index links all Context-Driven Development (CDD) specifications, architectural guidelines, tracks, and repository entrypoints.

---

## 1. Project Context Documents
- **[Product Definition & Capabilities](./product.md)** — Vision, target personas, composable slot architecture, Champion/Challenger governance, and dual-trigger Continuous Training.
- **[Product & Developer Experience Guidelines](./product-guidelines.md)** — Separation of core `mdk` CLI vs. `scripts/` demo utilities, zero-template-pollution rules, Cloud Build reproducibility, and operational security standards.
- **[Technology Stack & Architectural Constraints](./tech-stack.md)** — Python `>=3.12,<3.14` (`uv`), Kubeflow Pipelines v2 (`kfp`), Scikit-Learn/XGBoost, FastAPI custom serving & CT webhook services, and single-project Terraform Lite + WIF IaC.
- **[Engineering Workflow, TDD & Checkpointing Protocol](./workflow.md)** — Red-Green-Refactor lifecycle, `>80%` test coverage gates, ML leakage prevention, and development commands.
- **[Track Registry](./tracks.md)** — Master list of all feature, infrastructure, and refactoring tracks.

---

## 2. Code Style Guides
- **[General Code Style Principles](./code_styleguides/general.md)** — Readability, modularity, naming, and documentation standards.
- **[Python Style Guide](./code_styleguides/python.md)** — PEP 8, Ruff formatting, strict typing (`mypy`), and KFP v2 component annotation rules.

---

## 3. Tracks
| Status | Track ID | Title | Links |
| :--- | :--- | :--- | :--- |
| `[x]` **Completed** | `demo_end2end_ct_drift_20261027` | **demo-end2end-ct-drift** | [Track Index](./tracks/demo_end2end_ct_drift_20261027/index.md) · [Spec](./tracks/demo_end2end_ct_drift_20261027/spec.md) · [Plan](./tracks/demo_end2end_ct_drift_20261027/plan.md) · [Metadata](./tracks/demo_end2end_ct_drift_20261027/metadata.json) |
| `[x]` **Completed** | `template_agnostic_cli_20261029` | **template-agnostic-cli** | [Track Index](./tracks/template_agnostic_cli_20261029/index.md) · [Spec](./tracks/template_agnostic_cli_20261029/spec.md) · [Plan](./tracks/template_agnostic_cli_20261029/plan.md) · [Metadata](./tracks/template_agnostic_cli_20261029/metadata.json) |
| `[x]` **Completed** | `observability_governance_feature_store_20261103` | **observability-governance-feature-store** | [Track Index](./tracks/observability_governance_feature_store_20261103/index.md) · [Spec](./tracks/observability_governance_feature_store_20261103/spec.md) · [Plan](./tracks/observability_governance_feature_store_20261103/plan.md) · [Metadata](./tracks/observability_governance_feature_store_20261103/metadata.json) |
| `[x]` **Completed** | `vertex_batch_templates_20261112` | **vertex_batch_templates** | [Track Index](./tracks/vertex_batch_templates_20261112/index.md) · [Design Doc](./tracks/vertex_batch_templates_20261112/design_doc.md) · [Spec](./tracks/vertex_batch_templates_20261112/spec.md) · [Plan](./tracks/vertex_batch_templates_20261112/plan.md) · [Metadata](./tracks/vertex_batch_templates_20261112/metadata.json) |
| `[~]` **In Progress** | `spark_pipeline_template_20261119` | **spark_pipeline_template** | [Track Index](./tracks/spark_pipeline_template_20261119/index.md) · [Design Doc](./tracks/spark_pipeline_template_20261119/design_doc.md) · [Spec](./tracks/spark_pipeline_template_20261119/spec.md) · [Plan](./tracks/spark_pipeline_template_20261119/plan.md) · [Metadata](./tracks/spark_pipeline_template_20261119/metadata.json) |

---

## 4. Repository Architecture & Key Entrypoints

### Core MDK Framework (`src/mdk/`)
- [`src/mdk/cli/main.py`](../src/mdk/cli/main.py) — Domain-agnostic CLI entrypoint (`mdk init`, `mdk list`, `mdk rm`, `mdk validate`, `mdk infra`, `mdk run`).
- [`src/mdk/cli/init.py`](../src/mdk/cli/init.py) — Copies a pipeline template's `scaffold/` (`mdk init <new> [--pipeline <template>]`) or clones an existing model (`--from`), re-rooting model-scoped names on the new model name.
- [`src/mdk/cli/rm.py`](../src/mdk/cli/rm.py) — Confirmation-guarded removal of local `models/<name>/` configs (cloud resources are never touched).
- [`src/mdk/cli/validate.py`](../src/mdk/cli/validate.py) — Offline YAML schema check that enforces the `SLOT_CONTRACTS` declared by each bound pipeline template.
- [`src/mdk/cli/infra.py`](../src/mdk/cli/infra.py) — Single-command Terraform Lite + Cloud Run CT bootstrapper (`mdk infra up` / `destroy`).
- [`src/mdk/cli/run.py`](../src/mdk/cli/run.py) — Cloud Build / `--skip-image-build` image resolution, isolated `.build/` KFP compiler, Vertex AI `PipelineJob` + `PipelineJobSchedule` submission, and `$GITHUB_STEP_SUMMARY` reporter.
- [`src/mdk/util/framework.py`](../src/mdk/util/framework.py) — `ModelPaths`, dynamic slot resolution (`MDK_ACTIVE_MODEL_DIR`), static `SLOT_CONTRACTS` reader, scaffold discovery, and `component_image` resolution.
- [`src/mdk/data/feature_store.py`](../src/mdk/data/feature_store.py) — Domain-agnostic `FeatureContract`, Point-in-Time (`AS OF`) SQL builder, BigQuery-backed Vertex AI `FeatureGroup` / `FeatureView` helpers, and KFP `Dataset` lineage stamping.
- [`src/mdk/model/registry/__init__.py`](../src/mdk/model/registry/__init__.py) — Model Registry facade including `import_model_evaluation_to_vertex` and `upload_model_card`.
- [`src/mdk/model/registry/strategies.py`](../src/mdk/model/registry/strategies.py) — Native Vertex AI Model Registry `AliasModelStrategy` (`champion` / `challenger`).

### Composable Slot Catalog & KFP Pipelines (`templates/`)
- **Pipeline Templates**:
  - [`templates/pipelines/e2e_ct_pipeline/pipeline.py`](../templates/pipelines/e2e_ct_pipeline/pipeline.py) (`preprocess -> train -> evaluate -> dsl.If(is_blessed == True) [serve -> monitor]`) with its `SLOT_CONTRACTS` and [`scaffold/`](../templates/pipelines/e2e_ct_pipeline/scaffold/pipeline_config.yml).
  - [`templates/pipelines/ct_training_pipeline/pipeline.py`](../templates/pipelines/ct_training_pipeline/pipeline.py) (`preprocess -> train -> evaluate -> dsl.If(is_blessed == True) [register]`) and [`templates/pipelines/batch_inference_pipeline/pipeline.py`](../templates/pipelines/batch_inference_pipeline/pipeline.py) (`batch_predict -> dsl.If(run_monitoring == True) [monitor]`) with dual-pipeline [`scaffold/`](../templates/pipelines/batch_inference_pipeline/scaffold/pipeline_config.yml) (see [`docs/demo/README_BATCH_JOB_DEMO.md`](../docs/demo/README_BATCH_JOB_DEMO.md) and [`docs/demo/README_BATCH_JOB.md`](../docs/demo/README_BATCH_JOB.md)).
  - [`templates/pipelines/spark_online_pipeline/pipeline.py`](../templates/pipelines/spark_online_pipeline/pipeline.py) (`spark_preprocess -> preprocess -> train -> evaluate -> dsl.If(is_blessed == True) [serve]`, no monitoring/CT) and [`templates/pipelines/spark_kpi_pipeline/pipeline.py`](../templates/pipelines/spark_kpi_pipeline/pipeline.py) (`spark_kpi` via Dataproc Serverless `applyInPandas`) with [`scaffold/`](../templates/pipelines/spark_online_pipeline/scaffold/pipeline_config.yml) (see [`docs/demo/README_SPARK_PIPELINE_DEMO.md`](../docs/demo/README_SPARK_PIPELINE_DEMO.md)).
- **Slots**:
  - `preprocess`: [`templates/preprocessing/bq_tabular/component.py`](../templates/preprocessing/bq_tabular/component.py) and [`templates/preprocessing/vertex_feature_store/component.py`](../templates/preprocessing/vertex_feature_store/component.py) (see [`docs/demo/README_FEATURE_STORE_GOVERNANCE_DEMO.md`](../docs/demo/README_FEATURE_STORE_GOVERNANCE_DEMO.md))
  - `train`: [`templates/training/xgboost_sklearn/component.py`](../templates/training/xgboost_sklearn/component.py), [`templates/training/random_forest_sklearn/component.py`](../templates/training/random_forest_sklearn/component.py), and [`templates/training/knn_sklearn/component.py`](../templates/training/knn_sklearn/component.py)
  - `evaluate`: [`templates/evaluation/champion_challenger/component.py`](../templates/evaluation/champion_challenger/component.py)
  - `register`: [`templates/registration/vertex_model_registry/component.py`](../templates/registration/vertex_model_registry/component.py)
  - `serve`: [`templates/serving/vertex_online_endpoint/component.py`](../templates/serving/vertex_online_endpoint/component.py)
  - `batch_predict`: [`templates/serving/vertex_batch_prediction/component.py`](../templates/serving/vertex_batch_prediction/component.py) (`src/mdk/model/batch/`)
  - `monitor`: [`templates/monitoring/vertex_drift_monitor/component.py`](../templates/monitoring/vertex_drift_monitor/component.py)
- **Container Images**: [`templates/images/standard/Dockerfile`](../templates/images/standard/Dockerfile) and [`templates/images/serving/Dockerfile`](../templates/images/serving/Dockerfile) ([`app/main.py`](../templates/images/serving/app/main.py)).

### Config-Only Model Instances (`models/`)
- **`shipment_delay_demo` (XGBoost Online)**: [`models/shipment_delay_demo/config/pipeline_config.yml`](../models/shipment_delay_demo/config/pipeline_config.yml) & [`models/shipment_delay_demo/config/config.yml`](../models/shipment_delay_demo/config/config.yml).
- **`shipment_delay_rf` (Random Forest Online)**: [`models/shipment_delay_rf/config/pipeline_config.yml`](../models/shipment_delay_rf/config/pipeline_config.yml) & [`models/shipment_delay_rf/config/config.yml`](../models/shipment_delay_rf/config/config.yml).
- **`shipment_delay_knn` (KNN + Feature Store Online)**: [`models/shipment_delay_knn/config/pipeline_config.yml`](../models/shipment_delay_knn/config/pipeline_config.yml) & [`models/shipment_delay_knn/config/config.yml`](../models/shipment_delay_knn/config/config.yml).
- **`shipment_delay_batch` (XGBoost Decoupled Batch Job)**: [`models/shipment_delay_batch/config/pipeline_config.yml`](../models/shipment_delay_batch/config/pipeline_config.yml) & [`models/shipment_delay_batch/config/config.yml`](../models/shipment_delay_batch/config/config.yml).
- **`shipment_delay_spark` (Dataproc Serverless Spark + Online Endpoint & Decoupled KPI)**: [`models/shipment_delay_spark/config/pipeline_config.yml`](../models/shipment_delay_spark/config/pipeline_config.yml) & [`models/shipment_delay_spark/config/config.yml`](../models/shipment_delay_spark/config/config.yml).

### Infrastructure & Continuous Training Webhook (`infra/` & `services/`)
- [`infra/terraform-lite/main.tf`](../infra/terraform-lite/main.tf) — Native GCP resources (GCS, BigQuery, Artifact Registry, Service Accounts, and GitHub Actions Workload Identity Federation `github-actions-dev-pool` / `github-oidc`).
- [`infra/terraform-lite/continuous_training.tf`](../infra/terraform-lite/continuous_training.tf) — Cloud Monitoring log-matched AlertPolicy, Pub/Sub (`mdk-ct-triggers`), and Cloud Run v2 `ct-submission-service`.
- [`services/ct_submission_service/main.py`](../services/ct_submission_service/main.py) — Serverless drift alert receiver with `job_error` filtering and cooldown loop protection.

### Demo Simulation & Verification Scripts (`scripts/`)
- [`scripts/seed_data.py`](../scripts/seed_data.py) — Seeds 25,000 synthetic shipment records into BigQuery (`shipment_delays_train` & `shipment_delays_baseline`).
- [`scripts/predict_endpoint.py`](../scripts/predict_endpoint.py) — Sends live synthetic inference requests (`normal`, `storm`, `spot_longhaul`) to the Vertex AI Online Endpoint.
- [`scripts/simulate_drift.py`](../scripts/simulate_drift.py) — Injects winter-storm drift, sends live online prediction traffic, and triggers Vertex AI Model Monitoring v2 to initiate closed-loop retraining.
- [`scripts/shipment_generator.py`](../scripts/shipment_generator.py) — Deterministic synthetic logistics data generator.

### GitOps & CI/CD Workflows (`.github/workflows/`)
- [`.github/workflows/validate_templates.yml`](../.github/workflows/validate_templates.yml) — Automated PR/push linting (`ruff`, `mypy`), `mdk validate`, and `pytest` (`>80%` coverage).
- [`.github/workflows/build_and_deploy_pipelines.yml`](../.github/workflows/build_and_deploy_pipelines.yml) — Full Cloud Build + Vertex AI Pipeline deployment workflow.
- [`.github/workflows/retrain_and_challenge.yml`](../.github/workflows/retrain_and_challenge.yml) — One-click `workflow_dispatch` **Retrain & Challenge Champion Model** action using keyless WIF OIDC and `mdk run --skip-image-build`.
