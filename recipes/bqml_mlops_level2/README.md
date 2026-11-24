# FedEx AI Foundations: Plug-and-Play BQ-Native MLOps Level 2 Recipe

**Author:** Vipul Raja (`vipulraja@google.com`)

A zero-container, regional (`us-east4`), plug-and-play **MLOps Level 2** package built natively on **BigQuery ML**, **BigQuery Procedural SQL**, **BigQuery Data Transfer Service (Scheduled Queries)**, **Cloud Storage**, and **Vertex AI Model Registry**.

Designed specifically for enterprise workspaces where external job schedulers such as Cloud Scheduler (`cloudscheduler.googleapis.com`) are disabled by platform policy and all data, artifacts, and model versions must remain inside `us-east4`.

## Capabilities Included

1. **Declarative Single-File Configuration (`config.yaml`):** Change 5 environment fields and your column list to onboard a new tabular classification workload without editing SQL or Python.
2. **Automated Champion/Challenger Gate (`sp_run_training_pipeline`):** Trains a Challenger model on `TRAIN`, evaluates both Challenger and incumbent Champion on the identical `EVAL` split via `ML.EVALUATE`, enforces both an absolute metric floor and relative delta vs Champion, promotes passing models, syncs aliases (`champion`, `<run_id>`) in Vertex AI Model Registry, and writes immutable lineage to `mlops_training_runs`.
3. **Continuous Training on Data Skew & Drift (`sp_monitor_and_continuous_train`):** Computes training-serving skew (`ML.VALIDATE_DATA_SKEW`) and serving-window drift (`ML.VALIDATE_DATA_DRIFT`) inside BigQuery and automatically triggers `sp_run_training_pipeline` when anomalous features meet or exceed your threshold.
4. **Scheduled Training & Unattended Drift Monitoring (`schedule`):** Provisions regional BigQuery Data Transfer Service (`scheduled_query`) configs bound to a dedicated workload service account (`service_account_name`), eliminating personal user-credential fragility and requiring zero Cloud Scheduler or Cloud Run jobs.
5. **Signed Model Export & Cross-Environment Import (`export` / `import`):** Exports trained BQML models (`LOGISTIC_REG` -> TensorFlow `SavedModel`, `BOOSTED_TREE_CLASSIFIER` -> `XGBOOST` `model.bst`) to Cloud Storage with a SHA-256 `export_manifest.json`, verifies checksums before `CREATE OR REPLACE MODEL ... OPTIONS(MODEL_TYPE=..., MODEL_PATH=...)`, deploys a schema-normalized scoring view (`vw_score_<model>`), and proves exact prediction parity (`--verify-parity`).
6. **GitOps CI/CD (`.github/workflows/bqml_mlops.yaml`):** Runs offline `pytest` + config/SQL validation on Pull Requests, and executes BigQuery `--dry-run`, `deploy`, and `schedule` sync on `main` via Workload Identity Federation.

## One-Time Project & IAM Bootstrap (`us-east4`)

```bash
export PROJECT_ID="your-aif-workspace-project"
export REGION="us-east4"
export BUCKET="${PROJECT_ID}-bqml-artifacts-us-east4"
export RUNNER_SA="bqml-mlops-runner@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud services enable bigquery.googleapis.com bigquerydatatransfer.googleapis.com aiplatform.googleapis.com storage.googleapis.com --project="${PROJECT_ID}"
gcloud storage buckets create "gs://${BUCKET}" --project="${PROJECT_ID}" --location="${REGION}" --uniform-bucket-level-access

gcloud iam service-accounts create bqml-mlops-runner --project="${PROJECT_ID}" --display-name="BQML MLOps Level 2 Runner"
for ROLE in roles/bigquery.jobUser roles/bigquery.dataEditor roles/aiplatform.user; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" --member="serviceAccount:${RUNNER_SA}" --role="${ROLE}"
done
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member="serviceAccount:${RUNNER_SA}" --role="roles/storage.objectAdmin"

# Allow the regional BigQuery Data Transfer Service agent to mint tokens for the runner SA
PROJECT_NUM=$(gcloud projects describe "${PROJECT_ID}" --format="value(projectNumber)")
gcloud iam service-accounts add-iam-policy-binding "${RUNNER_SA}" \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:service-${PROJECT_NUM}@gcp-sa-bigquerydatatransfer.iam.gserviceaccount.com" \
  --role="roles/iam.serviceAccountTokenCreator"
```

## Quick Start (Plug & Play)

```bash
# 1. Install package + test dependencies
pip install -e ".[dev]"
pytest -v tests/

# 2. Validate config (and optionally seed synthetic shipment delay tables for a sandbox test)
python bqml_recipe.py validate
python bqml_recipe.py seed-demo --rows 2500

# 3. Deploy MLOps tables/procedures, run gated training, and test healthy vs drifted monitoring
python bqml_recipe.py deploy
python bqml_recipe.py validate --dry-run
python bqml_recipe.py train --trigger-source INITIAL_BOOTSTRAP
python bqml_recipe.py monitor --serving-table serving_current
python bqml_recipe.py monitor --serving-table serving_current_drifted

# 4. Provision unattended Scheduled Training + Continuous Monitoring via BQ DTS
python bqml_recipe.py schedule --trigger-now monitor

# 5. Export Champion to GCS & Import into target live dataset with parity verification
python bqml_recipe.py export
python bqml_recipe.py import --gcs-uri gs://<bucket>/bqml-artifacts/<model>/<exp_id> --verify-parity
python bqml_recipe.py predict
python bqml_recipe.py status

# Pause recurring DTS schedules in non-prod sandboxes when idle
python bqml_recipe.py schedule --disable
```

## Repository Structure

```text
fedex_bqml_recipe/
├── config.yaml                       # Single declarative config (project, us-east4, schema, gates, cron)
├── bqml_recipe.py                    # End-to-end CLI (validate, deploy, train, monitor, schedule, export, import, predict, status)
├── pyproject.toml                    # Minimal Python dependencies
├── sql/
│   ├── 01_mlops_tables.sql           # Partitioned lineage tables (training_runs, monitoring_runs, artifact_exports) + feature view
│   └── 02_procedures.sql             # sp_run_training_pipeline & sp_monitor_and_continuous_train stored procedures
├── .github/workflows/bqml_mlops.yaml # GitOps PR validation (--dry-run) & main-branch deployment workflow (WIF)
└── tests/test_bqml_recipe.py         # Offline unit tests for config guardrails, SQL rendering, FieldMask, and export/import normalization
```
