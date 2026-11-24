# Agnostic MLOps Template Framework on Vertex AI (`mdk-lightweight`)

A client-extensible, model-agnostic MLOps framework built on Google Cloud's [MLOps Development Kit — Lightweight (`mdk-lightweight`)](https://github.com/GoogleCloudPlatform/mdk-lightweight).

Data science and ML engineering teams onboard new models using **declarative YAML only (`models/<model_name>/`)**—zero code duplication—while composing reusable building blocks across **5 standardized slots** (`preprocess`, `train`, `evaluate`, `serve`, `monitor`) inside a **single canonical Kubeflow Pipeline** (`templates/pipelines/e2e_ct_pipeline/pipeline.py`).

For pure SQL and BigQuery ML workloads that do not require containers or Vertex AI Pipelines, the repository also includes a standalone SQL-first companion track under `recipes/` (starting with [`recipes/bqml_mlops_level2/`](./recipes/bqml_mlops_level2/README.md)).

## Choosing a Track

This repository supports two distinct MLOps deployment tracks. Pick the track that matches your runtime, team persona, and governance requirements:

| Dimension | MDK Track (`models/` + `templates/`) | Standalone BQML Recipe (`recipes/bqml_mlops_level2/`) |
| :--- | :--- | :--- |
| **Best suited for** | Custom Python, scikit-learn, XGBoost, PyTorch, or Spark workloads; online endpoints, managed batch jobs, Feature Store, and multi-step DAGs | Tabular BigQuery ML models owned by SQL or analytics teams where data, training, evaluation, and batch scoring remain in BigQuery |
| **Execution plane** | Vertex AI Pipelines (KFP v2) + Cloud Build containers (`@sha256` pinned) + Vertex Endpoints / Batch / Dataproc Serverless | BigQuery ML + BigQuery Stored Procedures + BigQuery Data Transfer Service (Scheduled Queries); zero containers and no Cloud Scheduler |
| **CLI and packaging** | Root `uv` workspace and `mdk` CLI (`init`, `validate`, `infra`, `run`, `rm`) | Self-contained `recipes/bqml_mlops_level2/pyproject.toml` and `python bqml_recipe.py` CLI |
| **Infrastructure and state** | Provisioned by Terraform (`infra/terraform-lite/`) with bindings exported to `models/<name>/state/<env>.yml` | Configured directly in recipe YAML (`config.yaml` / `config.fedex_mlops_dev.yaml`); BigQuery datasets are created imperatively outside `mdk infra` |
| **Registry and lineage** | Vertex AI Model Registry (`@champion` / `@challenger`), Vertex ML Metadata (MLMD), Evaluations tab, and GCS `model_card.json` | Vertex AI Model Registry sync (`MODEL_REGISTRY = 'VERTEX_AI'`), signed GCS export manifests, and BigQuery audit tables (`mlops_training_runs`, `mlops_monitoring_runs`, `mlops_artifact_exports`) |
| **Central observability** | Emits structured `aif.mlops.metrics` Cloud Logging events (`src/mdk/util/central_metrics.py`) for the central hub | Logs to recipe-local BigQuery audit tables only; does not emit `aif.mlops.metrics` or Vertex MLMD lineage |
| **CI/CD guardrails** | `.github/workflows/validate_templates.yml` (Ruff, Mypy, AST `SLOT_CONTRACTS` checks, >80% unit test coverage) | `.github/workflows/bqml_mlops_level2.yml` (recipe unit tests, SQL template validation, and WIF smoke test) |

### Decision Guidelines

* **Default to MDK (`models/` + `templates/`)** when you build Python or Spark models, serve online endpoints, rely on Vertex AI Feature Store governance, or need unified Terraform lifecycle management (`mdk infra up` / `destroy`), Vertex ML Metadata, and central `aif.mlops.metrics` observability.
* **Choose a Standalone Recipe (`recipes/bqml_mlops_level2/`)** when training and batch scoring run natively in BigQuery ML, avoiding Docker build and KFP container startup latency matters, or workspace policies restrict Cloud Scheduler or custom containers (for example, regional `us-east4` environments).
* **Operational boundaries to keep in mind**: `recipes/` is intentionally decoupled from `src/mdk/` and `infra/terraform-lite/`. Datasets created by `bqml_recipe.py` are not torn down by `mdk infra destroy`, and unattended BigQuery DTS scheduling requires enabling `bigquerydatatransfer.googleapis.com` and granting `roles/iam.serviceAccountTokenCreator` to the BigQuery DTS service agent.

---

## Architecture Overview (MDK Track)

```mermaid
flowchart TB
    subgraph Repo["Unified MLOps Monorepo"]
        Models["models/shipment_delay_demo/<br/>Config-Only YAML (Zero .py)"]
        Catalog["templates/<br/>Composable Slot Catalog + 1 Canonical KFP Pipeline"]
        SDK["src/mdk/<br/>MDK-Lightweight SDK & CLI"]
        IaC["infra/terraform-lite/<br/>Single-Project Lite + CT Terraform"]
    end

    subgraph Build["Container & IR Build Plane"]
        CB["Google Cloud Build<br/>(@sha256 Digest Pinning)"]
        AR["Artifact Registry<br/>(Docker + KFP Repos)"]
    end

    subgraph Vertex["Vertex AI Execution & Governance Plane"]
        BQ[("BigQuery<br/>ml_dataset")]
        KFP["Vertex AI Pipelines<br/>(e2e_ct_pipeline + Cron Schedule)"]
        Gate{"dsl.If(is_blessed == True)<br/>Champion vs Challenger Gate"}
        VMR["Vertex AI Model Registry<br/>(champion / challenger Aliases)"]
        EP["Vertex AI Online Endpoint<br/>(FastAPI tabular-serving)"]
        MM["Vertex AI Model Monitoring v2<br/>(Feature Drift: JS Divergence & L-inf)"]
    end

    subgraph EventCT["Closed-Loop Event-Driven Continuous Training"]
        Alert["Cloud Monitoring Notification Channel"]
        PS["Pub/Sub Topic<br/>(mdk-ct-triggers)"]
        CR["Cloud Run: ct-submission-service<br/>(OIDC Auth + Cooldown Guard)"]
    end

    Models --> SDK
    Catalog --> SDK
    IaC -->|"mdk infra up"| Vertex
    IaC -->|"mdk infra up"| EventCT
    SDK -->|"mdk run"| CB --> AR --> KFP
    BQ --> KFP --> Gate
    Gate -->|"Blessed"| VMR --> EP --> MM
    MM -->|"Drift Breach"| Alert --> PS --> CR -->|"Submits Retraining PipelineJob"| KFP
```

### Core Architectural Invariants
1. **Pipeline Templates Own Their Contract & Defaults**: The showcase ships one canonical pipeline (`templates/pipelines/e2e_ct_pipeline/pipeline.py`) that dynamically loads whichever slot components are bound in `models/<model>/config/pipeline_config.yml`. Each pipeline template declares its own `SLOT_CONTRACTS` (enforced by `mdk validate`) and ships a `scaffold/` (default model config copied by `mdk init`), so clients can rename or add pipelines without touching `src/mdk/`. A CI guardrail test keeps `src/mdk/` free of template, model, pipeline, and image names.
2. **Zero Code Duplication (`models/<name>/`)**: Model instances contain **only YAML** (`config/pipeline_config.yml`, `config/config.yml`, and Terraform-populated `state/<env>.yml`). Compiled KFP v2 IR specs are isolated inside gitignored `models/<name>/.build/`.
3. **Training-Serving Skew Immunity**: `xgboost_sklearn` fits a single `sklearn.pipeline.Pipeline([ColumnTransformer, XGBClassifier])` strictly on the chronological `train` split and serializes `model.joblib` for both evaluation and FastAPI online serving.
4. **Single-Project MDK Lite Governance**: Uses native **Vertex AI Model Registry** version aliases (`champion`, `challenger`) via `AliasModelStrategy`—zero Cloud SQL Enterprise Model Registry overhead.
5. **Dual-Trigger Continuous Training**:
   - **Scheduled Cron**: Native Vertex AI `PipelineJobSchedule` (`training.cron_schedule`).
   - **Drift Alert**: Vertex AI Model Monitoring v2 -> Cloud Monitoring Pub/Sub Notification Channel -> `mdk-ct-triggers` -> Authenticated Cloud Run `ct-submission-service` -> Automated Vertex AI `PipelineJob` (with `job_error` filtering and `COOLDOWN_MINUTES` loop deduplication).

---

## Repository Structure

```text
fedex-mlops/
├── pyproject.toml                         # Root uv workspace & mdk CLI console script
├── docs/demo/                             # Step-by-step client demo walkthroughs & batch runbooks
│   ├── README_RANDOM_FOREST_DEMO.md       # Random Forest onboarding & Champion/Challenger bake-off
│   ├── README_FEATURE_STORE_GOVERNANCE_DEMO.md # Feature Store AS OF joins, MLMD lineage & Evaluations tab
│   ├── README_KNN_FEATURE_STORE_DEMO.md   # KNN + Vertex AI Feature Store walkthrough
│   ├── README_BATCH_JOB_DEMO.md           # Client demo walkthrough for managed BatchPredictionJob
│   ├── README_BATCH_JOB.md                # Deep-dive batch architecture, 1M-row sizing & cadence guide
│   ├── README_SPARK_PIPELINE_DEMO.md      # Dataproc Serverless Stage 1 curation, online deploy & Stage 3 Pandas KPI demo
│   └── README_BQML_MLOPS_LEVEL2_DEMO.md   # Standalone BigQuery-native MLOps Level 2 walkthrough (no containers)
├── infra/terraform-lite/                  # Single-project MDK Lite + Continuous Training IaC
├── services/ct_submission_service/        # Hardened Cloud Run Pub/Sub -> PipelineJob webhook
├── src/mdk/                               # Agnostic MDK-Lightweight SDK & CLI (init/list/rm/validate/infra/run)
├── recipes/                               # Standalone SQL-first companions decoupled from `src/mdk/`
│   └── bqml_mlops_level2/                 # Zero-container BigQuery ML + Stored Procs + BQ DTS MLOps Level 2 recipe
├── scripts/                               # Interactive Client Demo Utilities
│   ├── shipment_generator.py              # Baseline & winter-storm synthetic shipment generator
│   ├── seed_data.py                       # Seeds baseline BigQuery training & feature tables
│   ├── predict_endpoint.py                # Sends live online predictions to the Vertex AI Endpoint
│   └── simulate_drift.py                  # Injects winter-storm drift & triggers Model Monitoring v2
├── templates/                             # Reusable Client Template Catalog
│   ├── images/
│   │   ├── standard/Dockerfile            # Shared KFP v2 Python component runtime
│   │   └── serving/                       # FastAPI named-JSON prediction container
│   ├── preprocessing/
│   │   ├── bq_tabular/                    # Chronological BigQuery train/val/test splitter + lineage
│   │   └── vertex_feature_store/          # Zero-copy Vertex AI FeatureGroup + Point-in-Time AS OF join
│   ├── training/
│   │   ├── xgboost_sklearn/               # Unified ColumnTransformer + XGBClassifier trainer
│   │   └── random_forest_sklearn/         # Drop-in RandomForestClassifier trainer
│   ├── evaluation/champion_challenger/    # Champion vs Challenger ROC-AUC blessing gate + lineage
│   ├── serving/vertex_online_endpoint/    # Model Registry @champion, Evaluations tab & model_card.json
│   ├── monitoring/vertex_drift_monitor/   # Vertex Model Monitoring v2 + GCS retraining registration
│   └── pipelines/e2e_ct_pipeline/         # Canonical 5-slot Kubeflow Pipeline template
│       ├── pipeline.py                    # KFP DAG + SLOT_CONTRACTS (enforced by `mdk validate`)
│       └── scaffold/                      # Default model config copied by `mdk init`
└── models/
    ├── shipment_delay_demo/               # Config-only Logistics Shipment Delay demo model (XGBoost)
    │   ├── config/
    │   │   ├── pipeline_config.yml        # Slot bindings & container artifacts
    │   │   └── config.yml                 # Features, hyperparameters, blessing & drift thresholds
    │   └── state/dev.yml                  # GCP bindings exported by `mdk infra up`
    └── shipment_delay_rf/                 # Random Forest variant (`mdk init --from` + 1-line slot swap)
```

---

## Turnkey GCP Demo (`shipment_delay_demo`)

### Prerequisites
- Python `3.12` or `3.13` (`>=3.12,<3.14`, pinned in `.python-version`) and [`uv`](https://docs.astral.sh/uv/)
- Authenticated Google Cloud SDK (`gcloud auth login && gcloud auth application-default login`)
- Terraform `>= 1.6` (or local Docker—`mdk infra` automatically falls back to `hashicorp/terraform:1.9.8`)

```bash
# Install workspace dependencies
uv sync --all-groups

# Inspect & validate config-only models + Slot I/O contracts offline
uv run mdk list
uv run mdk validate --model shipment_delay_demo
```

### Execute End-to-End Provisioning, Training, Serving & Drift Retraining

```bash
# 1. Provision APIs, Artifact Registries, GCS, BigQuery, IAM, Pub/Sub & Cloud Run CT Service
#    Automatically populates models/shipment_delay_demo/state/dev.yml
uv run mdk infra up --model shipment_delay_demo --env dev --project fedex-mlops --region us-central1

# 2. Seed 6,000 normal-season baseline shipment records into BigQuery
uv run python scripts/seed_data.py --model shipment_delay_demo --env dev --rows 6000

# 3. Build containers via Cloud Build (@sha256 pinned), upload KFP spec, register cron schedule,
#    and run Pipeline Run #1 (trains Champion v1, deploys Endpoint, configures Model Monitoring v2)
uv run mdk run shipment_delay_demo --env dev --wait

# 4. Send live synthetic prediction requests to verify the online Vertex AI Endpoint
uv run python scripts/predict_endpoint.py

# 5. Inject winter-storm feature & regime drift, send live online predictions, and trigger
#    Model Monitoring v2 -> Pub/Sub -> Cloud Run -> Automated Challenger v2 Retraining & Promotion!
uv run python scripts/simulate_drift.py --model shipment_delay_demo --env dev --rows 500 --online-requests 100
```

> **Optional Flags for `mdk run`**:
> - `--skip-image-build`: Skips rebuilding Docker containers and resolves the existing `@sha256` digests directly from Artifact Registry (triggers a fresh Vertex AI Retrain & Challenge run in ~5 seconds). **Only use it when `templates/` and `models/<name>/` are unchanged since the last image build**: the `standard` image bakes both directories in at build time, and compiled pipelines read `models/<name>/config/*.yml` from inside the container.
> - `--local-docker`: Builds images on a local Docker daemon instead of Google Cloud Build.

### One-Click "Retrain & Challenge Champion" via GitHub Actions

In addition to **Scheduled Cron (`PipelineJobSchedule`)** and **Automated Drift Alerts (`Model Monitoring v2 -> Pub/Sub -> Cloud Run`)**, you can trigger an on-demand **Retrain & Challenge** run directly from the GitHub UI using [`.github/workflows/retrain_and_challenge.yml`](./.github/workflows/retrain_and_challenge.yml):

1. Open the repository on GitHub and navigate to **Actions** -> **Retrain & Challenge Champion Model**.
2. Click **Run workflow** and select:
   - **Model**: `shipment_delay_demo` (or any onboarded model under `models/`, such as `shipment_delay_rf`)
   - **Environment**: `dev` | `stage` | `prod`
   - **Rebuild Images**: `false` *(default — reuses existing Artifact Registry `@sha256` images and submits the Vertex AI `PipelineJob` in ~15 seconds)* or `true` *(rebuilds images via Cloud Build first)*
   - **Wait for Completion**: `false` *(default — finishes immediately and prints a clickable Vertex AI Console link in the GitHub Actions Step Summary)* or `true`
3. Click the green **Run workflow** button. GitHub Actions authenticates to Google Cloud via keyless **Workload Identity Federation (OIDC)** (`github-actions-dev-pool`), validates the model contract, compiles the KFP v2 spec, and launches the Challenger pipeline against the reigning `@champion`.

---

## Onboarding a New Model (Zero Python Code)

Scaffold a new config-only model instance in seconds:

```bash
# Option A: clone a ready-to-run model from an existing one (configs + GCP state, unique resource names)
uv run mdk init customs_clearance_eta --from shipment_delay_demo

# Option B: copy the scaffold shipped by a pipeline template
#           (--pipeline is optional while only one template ships a scaffold)
uv run mdk init customs_clearance_eta --pipeline e2e_ct_pipeline

uv run mdk validate --model customs_clearance_eta
```

`--from` copies `config/` and `state/<env>.yml` from the source model and re-roots every identifier that must not collide on the new model name, keeping the source's own naming: pipeline keys and the drift-retraining target (`shipment_delay_e2e` → `customs_clearance_eta_e2e`), Vertex AI Model Registry model, Endpoint (`shipment-delay-endpoint` → `customs-clearance-eta-endpoint`), Model Monitor and drift job, and Vertex AI Experiment. Without `--from`, `mdk init` copies `templates/pipelines/<template>/scaffold/` into `models/customs_clearance_eta/config/`, filling the `${model_name}` / `${model_name_kebab}` placeholders and keeping the scaffold's comments and `TODO` markers. `src/mdk/` itself hardcodes no template paths, pipeline keys, or image names.

To remove a model's local configuration (for example, to reset a live demo):

```bash
uv run mdk rm customs_clearance_eta        # asks for confirmation (pass --yes in scripts/CI)
```

`mdk rm` deletes only `models/<model_name>/` (`config/`, `state/`, compiled `.build/`). Shared `templates/` modules, other models, and Google Cloud resources (Model Registry, Endpoints, Model Monitors, schedules) are left untouched.

> **Step-by-Step Client Demo Walkthroughs (`docs/demo/`)**:
> - **Random Forest Onboarding**: See [`docs/demo/README_RANDOM_FOREST_DEMO.md`](./docs/demo/README_RANDOM_FOREST_DEMO.md) for a copy-pasteable guide showing how to plug in a new `RandomForestClassifier` model (`shipment_delay_rf`)—or run a head-to-head Challenger bake-off against XGBoost—while keeping the single KFP pipeline, online serving container, drift monitoring, and Cloud Run Continuous Training loop 100% unchanged.
> - **Observability, Governance & Native Vertex AI Feature Store**: See [`docs/demo/README_FEATURE_STORE_GOVERNANCE_DEMO.md`](./docs/demo/README_FEATURE_STORE_GOVERNANCE_DEMO.md) for an end-to-end walkthrough of BigQuery-to-Endpoint ML Metadata lineage, BigQuery-backed Vertex AI Feature Groups with Point-in-Time `AS OF` joins, Model Registry `Evaluations` tab metrics, and automated GCS `model_card.json` provenance.
> - **KNN + Vertex AI Feature Store**: See [`docs/demo/README_KNN_FEATURE_STORE_DEMO.md`](./docs/demo/README_KNN_FEATURE_STORE_DEMO.md) for onboarding a distance-based `KNeighborsClassifier` backed by Point-in-Time `AS OF` Feature Store joins.
> - **Managed Vertex AI Batch Inference (`BatchPredictionJob`)**: See [`docs/demo/README_BATCH_JOB_DEMO.md`](./docs/demo/README_BATCH_JOB_DEMO.md) for the live client demo walkthrough (CLI + 5 GCP Console checkpoints) and [`docs/demo/README_BATCH_JOB.md`](./docs/demo/README_BATCH_JOB.md) for the full architecture, 1M-row scaling (`starting_replica_count`, `batch_size`, partitioned `batch_window_id` BigQuery consolidation), and inline windowed drift auto-retraining guide.
> - **BigQuery-Native MLOps Level 2 (Standalone Recipe)**: See [`docs/demo/README_BQML_MLOPS_LEVEL2_DEMO.md`](./docs/demo/README_BQML_MLOPS_LEVEL2_DEMO.md) and [`recipes/bqml_mlops_level2/README.md`](./recipes/bqml_mlops_level2/README.md) for the zero-container SQL-first alternative using BigQuery ML, Stored Procedures, BigQuery Data Transfer Service schedules, and Vertex AI Model Registry sync.

---

## Extending the Template Catalog: Plug-In Contracts

Every module in `templates/<slot>/<template_name>/component.py` implements the slot signature declared in its pipeline template's `SLOT_CONTRACTS` (enforced offline by `mdk validate`), allowing clients to swap slots in `pipeline_config.yml` **without editing `e2e_ct_pipeline/pipeline.py`**. The table below is the contract declared by `templates/pipelines/e2e_ct_pipeline/pipeline.py`:

| Slot | Required Input Parameters | Required Output Artifacts |
| :--- | :--- | :--- |
| `preprocess` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename` | `train_dataset: Output[Dataset]`, `val_dataset: Output[Dataset]`, `test_dataset: Output[Dataset]`, `baseline_dataset_uri: OutputPath(str)` |
| `train` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `train_dataset: Input[Dataset]`, `val_dataset: Input[Dataset]` | `trained_model: Output[Model]`, `train_metrics: Output[Metrics]` |
| `evaluate` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `trained_model: Input[Model]`, `test_dataset: Input[Dataset]` | `scalar_metrics: Output[Metrics]`, `classification_metrics: Output[ClassificationMetrics]`, `is_blessed: OutputPath(bool)` |
| `serve` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `pipeline_job_name: str`, `trained_model: Input[Model]`, `scalar_metrics: Input[Metrics]` | `registered_model: Output[Model]`, `serving_target: Output[Artifact]` |
| `monitor` | `gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `serving_target: Input[Artifact]`, `baseline_dataset_uri: str` | `monitoring_job: Output[Artifact]`, `monitoring_schedule: Output[Artifact]` |

### 1. Plugging in Batch Models (`templates/serving/vertex_batch_predict/`)
To serve nightly or event-driven **Batch Predictions** instead of an online endpoint:
1. Create `templates/serving/vertex_batch_predict/component.py` with the `serve` slot signature above.
2. Upload the blessed Challenger to Vertex AI Model Registry (`champion` alias), run `model.batch_predict(..., destination_uri_prefix="bq://<project>.<dataset>.batch_predictions")`, and set `serving_target.uri = "bq://<project>.<dataset>.batch_predictions"`.
3. `templates/monitoring/vertex_drift_monitor/component.py` **automatically detects `bq://` URIs** on `serving_target.uri` and switches Model Monitoring v2 from Endpoint monitoring to BigQuery table monitoring with zero pipeline changes:

```yaml
# models/nightly_freight_batch/config/pipeline_config.yml
components:
  serve:
    function: serve
    module_path: templates/serving/vertex_batch_predict/component.py
    image_artifact: standard:latest
```

### 2. Plugging in Streaming Models (`Dataflow RunInference`)
To deploy real-time **Apache Beam / Google Cloud Dataflow (`RunInference`)** streaming pipelines reading from Pub/Sub and writing scored events to BigQuery:
1. Create `templates/serving/dataflow_streaming_runinference/component.py` implementing the `serve` slot signature.
2. Inside `serve`, upload the blessed `champion` model to Vertex AI Model Registry, launch or drain/update a **Dataflow Flex Template** running Apache Beam's `RunInference` transform (loading `model.joblib` from the `champion` model's `artifact_uri`), and set `serving_target.uri = "bq://<project>.<dataset>.streaming_predictions_sink"`.
3. Because `serving_target.uri` points to the BigQuery streaming sink (`bq://...`), `vertex_drift_monitor` monitors streaming feature drift continuously on a rolling window (`window: "1h"`):

```yaml
# models/live_hub_telemetry_stream/config/pipeline_config.yml
components:
  preprocess:
    function: preprocess
    module_path: templates/preprocessing/dataflow_windowed_features/component.py
    image_artifact: standard:latest
  serve:
    function: serve
    module_path: templates/serving/dataflow_streaming_runinference/component.py
    image_artifact: standard:latest
```

### 3. Plugging in Custom Containers / BYOC Distributed Training (`Vertex AI CustomJob`)
For GPU/multi-node PyTorch, JAX, or proprietary **Bring-Your-Own-Container (BYOC)** trainers:
1. Add your custom trainer Dockerfile under `templates/images/<custom_trainer>/Dockerfile` and register it under `images:` in `pipeline_config.yml`.
2. Create `templates/training/byoc_vertex_custom_job/component.py` implementing the `train` slot signature (`general_config_filename`, `train_data`, `val_data`, `trained_model`), launching `aiplatform.CustomContainerTrainingJob` with GPU machine specs (`a2-highgpu-1g`) and writing the resulting model URI to `trained_model.uri`.

```yaml
# models/parcel_damage_vision/config/pipeline_config.yml
images:
  standard:
    artifact: standard:latest
    build_config_dir: templates/images/standard
    component_image: true      # Can run MDK slot components (kfp executor under /app/.venv)
  pytorch_gpu:
    artifact: pytorch-gpu-trainer:latest
    build_config_dir: templates/images/pytorch_gpu   # Launched by the train slot via CustomJob

components:
  train:
    function: train
    module_path: templates/training/byoc_vertex_custom_job/component.py
    image_artifact: standard:latest
```

> **Component images**: a slot component can only run on an image flagged `component_image: true` under `images:` (it must provide `/app/.venv/bin/python` with `kfp`), unless the component declares explicit `container_specs`. `mdk run` and `mdk validate` fail fast otherwise, naming the exact `images.<key>` to fix, and the image names themselves are free to change. Configs written before this flag existed (no image declares `component_image`) keep working: the images their components use are treated as component images, with a warning that names the `images.<key>` to flag.

### 4. Adding a New Pipeline Template (e.g. Batch Scoring)
Pipeline templates own their slot contract and default model config, so adding a new pipeline shape requires **zero changes to `src/mdk/`**:

```text
templates/pipelines/batch_scoring/
├── pipeline.py      # @dsl.pipeline wiring + SLOT_CONTRACTS literal
└── scaffold/        # Default model config for `mdk init --pipeline batch_scoring`
    ├── pipeline_config.yml
    └── config.yml
```

```python
# templates/pipelines/batch_scoring/pipeline.py (must stay a literal: `mdk validate` parses it without importing)
SLOT_CONTRACTS: dict[str, set[str]] = {
    "preprocess": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "test_dataset"},
    "batch_predict": {"gcp_config_filename", "general_config_filename", "scoring_dataset", "predictions"},
}
```

Scaffold files may use `${model_name}` and `${model_name_kebab}` placeholders (for example `pipelines: { ${model_name}_nightly_scoring: ... }`). Then:

```bash
uv run mdk init churn_scoring --pipeline batch_scoring
uv run mdk validate --model churn_scoring   # enforces batch_scoring's own SLOT_CONTRACTS
```

CI initializes a model from every `scaffold/` and validates it, so a scaffold that drifts from its templates fails the build.
