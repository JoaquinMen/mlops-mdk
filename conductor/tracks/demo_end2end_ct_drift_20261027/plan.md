# Implementation Plan: `demo-end2end-ct-drift`

## Phase 1: Core MDK SDK, Config-Only `ModelPaths`, `AliasModelStrategy` & CLI Refactor
- [x] Task: Bootstrap `uv` Monorepo, Ignore Rules & Vendored `src/mdk/` Baseline fd7d7b8
    - [x] Write failing tests verifying package import, `GCPConfig` Lite Mode defaults, and `AliasModelStrategy` (`champion` / `challenger`) resolution
    - [x] Create `pyproject.toml`, `.gitignore`, `.gcloudignore`, vendor `src/mdk/` from `mdk-lightweight`, and implement `AliasModelStrategy` + `ModelReferenceConfig` alias support
    - [x] Run `uv sync --all-groups` and confirm tests pass
- [x] Task: Implement `ModelPaths`, Isolated `.build/` KFP Compiler, Cloud Build Image Builder & Slot Validator b80af6d
    - [x] Write failing unit tests for `ModelPaths(model_dir=...)`, isolated `models/<name>/.build/` component/pipeline compilation, Cloud Build temporary `cloudbuild.yaml` generation, and `mdk validate` / `mdk list`
    - [x] Refactor `src/mdk/util/framework.py`, `src/mdk/pipeline_tools/{build_images.py,compile_pipeline.py,execute_pipeline.py}`, `src/mdk/util/auto_retraining.py`, and `src/mdk/cli/{main.py,list.py,run.py,validate.py}`
    - [x] Verify >80% coverage and zero `ruff` errors on Phase 1 modules
- [x] Task: Conductor - User Manual Verification 'Phase 1: Core MDK SDK, Config-Only ModelPaths, AliasModelStrategy & CLI Refactor' (Automated Phase Checkpoint Passed; Live GCP HITL Gate deferred to Phase 5)

## Phase 2: Composable Slot Templates, Serving Container, Single KFP Pipeline & Demo Model Config
- [x] Task: Implement `standard` & `tabular-serving` Containers and `preprocess` + `train` + `evaluate` Slot Modules 53833f6
    - [x] Write failing unit & ML hygiene tests for `tabular-serving` FastAPI container (`/health`, `/predict` named JSON dicts, security headers, Pydantic validation), `bq_tabular` chronological split, `xgboost_sklearn` unified `ColumnTransformer + XGBClassifier` fit strictly on `train`, and `champion_challenger` blessing gate (`"true"` / `"false"` lowercase output)
    - [x] Implement `templates/images/{standard,serving}/`, `templates/preprocessing/bq_tabular/component.py`, `templates/training/xgboost_sklearn/component.py`, and `templates/evaluation/champion_challenger/component.py`
    - [x] Confirm all ML pipeline, skew-prevention, and serving container tests pass
- [x] Task: Implement `serve` + `monitor` Slot Modules, Single `e2e_ct_pipeline/pipeline.py` & Config-Only `models/shipment_delay_demo/` 56c64cd
    - [x] Write failing tests for `vertex_online_endpoint`, `vertex_drift_monitor`, `mdk validate --model shipment_delay_demo`, and offline KFP v2 compilation into `models/shipment_delay_demo/.build/` (asserting strictly 1 pipeline in `templates/pipelines/` and zero Python files in `models/shipment_delay_demo/`)
    - [x] Implement `templates/serving/vertex_online_endpoint/component.py`, `templates/monitoring/vertex_drift_monitor/component.py`, `templates/pipelines/e2e_ct_pipeline/pipeline.py`, and `models/shipment_delay_demo/config/{pipeline_config.yml,config.yml}`
    - [x] Run `uv run mdk validate --model shipment_delay_demo` and confirm KFP v2 IR YAML compilation passes cleanly
- [x] Task: Conductor - User Manual Verification 'Phase 2: Composable Slot Templates, Serving Container, Single KFP Pipeline & Demo Model Config' (Automated Phase Checkpoint Passed; Live GCP HITL Gate deferred to Phase 5)

## Phase 3: Terraform Lite + Continuous Training Infrastructure & Cloud Run Submission Service
- [x] Task: Implement Serverless `ct_submission_service` & Single-Project Terraform Lite + CT IaC 726d7db
    - [x] Write failing unit & security tests for `services/ct_submission_service/main.py` (Pub/Sub envelope decoding, `job_error` rejection, `<MONITOR_ID>` extraction, active-job/cooldown loop protection, security headers) and `mdk infra` CLI orchestration + Terraform HCL structure checks
    - [x] Implement `services/ct_submission_service/{Dockerfile,requirements.txt,main.py}`, `infra/terraform-lite/{providers.tf,backend.tf,variables.tf,locals.tf,main.tf,continuous_training.tf,outputs.tf,environments/dev.tfvars.example}`, and `src/mdk/cli/infra.py`
    - [x] Confirm all Cloud Run CT webhook, security header, and `mdk infra` tests pass
- [x] Task: Conductor - User Manual Verification 'Phase 3: Terraform Lite + Continuous Training Infrastructure & Cloud Run Submission Service' (Automated Phase Checkpoint Passed; Live GCP HITL Gate deferred to Phase 5)

## Phase 4: Logistics Shipment Delay Data/Drift Generators, GitOps CI/CD & Documentation
- [x] Task: Implement Synthetic Shipment Delay Generator, Demo Simulation Scripts, GitHub Actions & `README.md` 1f06d66 fd1a66e 59c70c4
    - [x] Write failing unit & offline E2E tests for `scripts/shipment_generator.py` (baseline vs. winter-storm drift distribution shift), `scripts/seed_data.py`, `scripts/predict_endpoint.py`, `scripts/simulate_drift.py`, and end-to-end Challenger v2 promotion over Champion v1 on drifted data
    - [x] Implement `scripts/{shipment_generator.py,seed_data.py,predict_endpoint.py,simulate_drift.py}`, `.github/workflows/{validate_templates.yml,build_and_deploy_pipelines.yml,retrain_and_challenge.yml}`, `README.md`, and `README_RANDOM_FOREST_DEMO.md`
    - [x] Run full repository test suite (`>80%` coverage), `ruff check`, `mypy`, and security audit review
- [x] Task: Conductor - User Manual Verification 'Phase 4: Logistics Shipment Delay Data/Drift Generators, GitOps CI/CD & Documentation' (Automated Phase Checkpoint Passed; Live GCP HITL Gate deferred to Phase 5)

## Phase 5: Live GCP Provisioning, End-to-End Continuous Training Drift Verification & Post-Demo Enhancements
- [x] Task: Execute Turnkey GCP Demo, Closed-Loop Drift Verification & One-Click GitHub Retrain on Project `fedex-mlops` 2c49bf4 102fe1b 6e18e8e
    - [x] Obtain explicit user authorization before enabling GCP APIs, applying IAM bindings, and deploying Terraform resources (`gcloud` safety protocol)
    - [x] Run `mdk infra up --model shipment_delay_demo --env dev --project fedex-mlops --region us-central1` and verify `models/shipment_delay_demo/state/dev.yml` + `cloud-resources.yaml` + Workload Identity Federation (`github-actions-dev-pool` / `github-oidc`)
    - [x] Run `uv run python scripts/seed_data.py --model shipment_delay_demo --env dev` and `uv run mdk run shipment_delay_demo --env dev`, verifying Cloud Build images, `PipelineJobSchedule` cron, `champion` registration, and live HTTP 200 prediction on `shipment-delay-endpoint` via `uv run python scripts/predict_endpoint.py`
    - [x] Run `uv run python scripts/simulate_drift.py --model shipment_delay_demo --env dev` and verify Model Monitoring v2 -> Cloud Monitoring AlertPolicy -> Pub/Sub -> Cloud Run `ct-submission-service` -> automated Retraining `PipelineJob` (`mdk-e2e-continuous-training-pipeline-20261027233501`) -> `champion` v3 promotion (`ROC-AUC 0.93653` vs stale Champion `0.38567`)
    - [x] Add `.github/workflows/retrain_and_challenge.yml` (`mdk run --skip-image-build` + `$GITHUB_STEP_SUMMARY`) and upgrade local `.venv`, `pyproject.toml`, `uv.lock`, and CI/CD workflows to Python 3.12 (`>=3.12,<3.14`)
    - [x] Add `mdk rm <model>` (confirmation-guarded local removal) and `mdk init <new> --from <existing>` (ready-to-run clone with unique resource names) for repeatable live demos, and make `random_forest_sklearn` ignore unsupported (XGBoost-only) hyperparameters
- [x] Task: Conductor - User Manual Verification 'Phase 5: Live GCP Provisioning & End-to-End Continuous Training Drift Verification' (Verified end-to-end on live GCP project `fedex-mlops`)

---

## Verification Plan

### Automated ML, Pipeline & Unit Verification
- **Unit & Offline E2E Suite**: `CI=true uv run pytest --cov=src/mdk --cov=templates --cov=services --cov-report=term-missing` achieving `>80%` coverage across SDK, slot components, FastAPI services, and synthetic drift loops.
- **Slot Contract & KFP v2 IR Check**: `uv run mdk validate --model shipment_delay_demo` and offline compilation into `models/shipment_delay_demo/.build/` verifying `dsl.Condition(is_blessed == True)` and zero files generated inside `templates/`.
- **Static Analysis**: `uv run ruff check src templates services tests` and `uv run mypy` on typed entrypoints.

### Automated Security Check & Security Design Verification
- **Security Scanner**: Run `run_security_scanner` on newly created files when the SecureCoder sidecar API is active; otherwise perform static AST/pattern & code audit across all generated files.
- **Security Audit & Hardening Validation**:
  - **Input Validation & Sanitization**: Verify Pydantic request schemas (`extra="forbid"`, bounded instance counts, finite numeric checks) on `templates/images/serving/app/main.py` and `services/ct_submission_service/main.py`.
  - **SQL Injection Prevention**: Verify strict regex allowlist validation on BigQuery `<project>.<dataset>.<table>` identifiers and parameterized queries in `bq_tabular` and `mdk/data/`.
  - **Path & Command Execution Safety**: Verify `ModelPaths` and `build_images.py` resolve paths strictly inside workspace boundaries and invoke `subprocess.run(..., shell=False)` with explicit argument lists.
  - **HTTP Headers & Localhost Binding**: Verify `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Content-Security-Policy: default-src 'none'`, and `Cache-Control: no-store` headers on FastAPI apps, and confirm all test harnesses bind strictly to `127.0.0.1` (never `0.0.0.0`).
  - **Least Privilege & Authentication**: Verify Cloud Run `ct-submission-service` requires IAM OIDC authentication (`ct-trigger-sa`) with zero hardcoded secrets or fallback tokens.
