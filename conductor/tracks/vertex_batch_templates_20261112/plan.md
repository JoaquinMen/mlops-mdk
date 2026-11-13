# Implementation Plan: `vertex_batch_templates`

> **Design Reference**: [`design_doc.md`](./design_doc.md) · **Specification**: [`spec.md`](./spec.md)

## Phase 1: Domain-Agnostic Batch SDK, Serving Container Projection, & Monitoring Query Precedence (`src/mdk/` & `templates/images/serving/`)
- [x] Task: Implement `src/mdk/model/batch/` Pydantic schemas, `BatchPredictionJob` runner, and partitioned BigQuery consolidator 19a7eac
    - [x] Write failing unit tests in `tests/unit/test_batch_prediction_and_consolidation.py` covering `BatchPredictionConfig` validation (`batch_size <= 5000`, `clustering_columns` SQL identifier validation), mocked `Model.batch_predict` invocation (`starting_replica_count`, `max_replica_count`, `batch_size`), `max_error_rate` abort gate, dynamic BigQuery passthrough schema extraction with arbitrary non-shipment keys (`customer_id`, `event_ts`), parameterized `DELETE` + `INSERT` `batch_window_id` transaction, temp-table cleanup, and `target_dataset_query` generation
    - [x] Implement `src/mdk/model/batch/{__init__,models,runner}.py` to pass all unit tests with `>80%` coverage and zero domain/template references
- [x] Task: Enhance custom serving container for `max_length=5000`, dynamic `feature_names_in_` projection, and multi-worker `uvicorn` (`templates/images/serving/`) 118a544
    - [x] Write failing unit tests in `tests/unit/test_templates_and_serving.py` verifying `PredictRequest` accepts up to `5000` instances (rejecting `5001`), ignores arbitrary passthrough keys (`customer_id`, `CompositeKeyA`, timestamps) via `model.feature_names_in_` (and `feature_columns.json` fallback), and still returns `HTTP 422` when any required model feature is missing
    - [x] Update `templates/images/serving/app/main.py` and `templates/images/serving/Dockerfile` (`--workers ${WEB_CONCURRENCY:-2}`) to pass all serving tests while maintaining backward compatibility with online `/predict` requests
- [x] Task: Fix `target_dataset_query` precedence in `VertexAIMonitoringProvider` (`src/mdk/model/monitoring/providers/vertex.py`) 54b7fef
    - [x] Write failing unit test in `tests/unit/test_vertex_providers_and_registry.py` confirming `_build_monitoring_input` returns `MonitoringInput(query=...)` even when `dataset_uri` (`bq://...`) is also present
    - [x] Update `_build_monitoring_input` in `src/mdk/model/monitoring/providers/vertex.py` so `if query:` takes precedence over `dataset_uri`
- [x] Task: Conductor - User Manual Verification 'Phase 1: Domain-Agnostic Batch SDK, Serving Container Projection, & Monitoring Query Precedence' (Protocol in workflow.md)

## Phase 2: Decoupled KFP Slot & Pipeline Templates, Scaffolds, & Agnostic CLI Scheduling (`templates/` & `src/mdk/cli/`)
- [x] Task: Add `vertex_model_registry` (`register` slot), `vertex_batch_prediction` (`batch_predict` slot), and windowed `vertex_drift_monitor` updates bc94b21
    - [x] Write failing component/slot tests in `tests/unit/test_templates_and_serving.py` covering endpoint-free `@champion` registration (`ModelEvaluation` + `model_card.json`), `vertex_batch_prediction` artifact/metadata outputs (`serving_target.metadata["target_dataset_query"]` + lowercase `run_monitoring`), and `vertex_drift_monitor` empty `baseline_dataset_uri=""` interpolation + query binding
    - [x] Implement `templates/registration/vertex_model_registry/{__init__,component}.py`, `templates/serving/vertex_batch_prediction/{__init__,component}.py`, and update `templates/monitoring/vertex_drift_monitor/component.py` (omitting `from __future__ import annotations` across all KFP `@dsl.component` modules)
- [x] Task: Add `ct_training_pipeline`, `batch_inference_pipeline` (+ dual-pipeline `scaffold/`), and per-pipeline CLI scheduling/cloning (`src/mdk/cli/{init,run}.py`, `src/mdk/pipeline_tools/execute_pipeline.py`) 4517dab
    - [x] Write failing tests in `tests/unit/test_framework_compiler_and_cli.py` for `mdk init <tmp> --pipeline batch_inference_pipeline`, `mdk init <tmp> --from` re-keying of `schedules:` and `batch_prediction.output_uri`, per-pipeline `schedules.<pipeline_name>` resolution (`max_concurrent_run_count=1`, single-pipeline fallback to `training.cron_schedule`), sibling pipeline spec upload on `mdk run`, and AST/string guardrails asserting zero concrete template, demo model, or domain column names in `src/mdk/` and `templates/`
    - [x] Implement `templates/pipelines/ct_training_pipeline/{__init__,pipeline}.py` + `scaffold/{pipeline_config,config}.yml`, `templates/pipelines/batch_inference_pipeline/{__init__,pipeline}.py` + `scaffold/{pipeline_config,config}.yml`, and updates to `src/mdk/cli/{init,run}.py` and `src/mdk/pipeline_tools/execute_pipeline.py`
- [x] Task: Conductor - User Manual Verification 'Phase 2: Decoupled KFP Slot & Pipeline Templates, Scaffolds, & Agnostic CLI Scheduling' (Protocol in workflow.md)

## Phase 3: Batch Showcase Model, Drift Utilities, `README_BATCH_JOB.md`, & Live GCP Smoke Test (`models/`, `scripts/`, docs)
- [x] Task: Add `models/shipment_delay_batch/`, extend demo scripts for batch data/drift, and author `README_BATCH_JOB.md` e127648
    - [x] Write failing unit tests verifying `models/shipment_delay_batch/` passes `mdk validate` and `scripts/{seed_data,simulate_drift}.py` populate unlabeled `batch_prediction.input_uri` tables cleanly
    - [x] Create `models/shipment_delay_batch/config/{pipeline_config,config}.yml`, update `scripts/{seed_data,simulate_drift}.py`, author `README_BATCH_JOB.md` (MDK alignment, architectural comparison vs. online Endpoints, 1M-row scaling & cadence guide, and full lifecycle + auto-retraining CLI runbook), and link `README_BATCH_JOB.md` from `README.md`
    - [x] Run full offline quality gate: `uv run ruff check src templates services scripts tests`, `uv run mdk list`, `uv run mdk validate`, and `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`
- [x] Task: Execute live 6,000-row GCP end-to-end smoke test & clean billable resource teardown (`fedex-mlops` / `us-central1`) e26c650
    - [x] Confirm with user before cloud mutations, run `mdk infra up --model shipment_delay_batch --env dev --auto-approve` and `seed_data.py --model shipment_delay_batch --env dev --rows 6000`
    - [x] Run `mdk run shipment_delay_batch_training --env dev --wait` and `mdk run shipment_delay_batch_inference --env dev --skip-image-build --wait`; verify `@champion` registration (zero `Endpoints`), `BatchPredictionJob` completion (`8287604430921007104`: `6000/6000` rows, `0` errors), partitioned canonical BigQuery consolidation (`shipment_delay_batch_predictions`), temp-table deletion, and inline windowed `ModelMonitor` execution (`5988940880449372160`)
    - [x] Tear down all `shipment_delay_batch` smoke-test GCP resources while preserving IAM Service Accounts (`mdk-pipeline-dev-sa`, `mdk-ct-runner-dev-sa`, `mdk-ct-trigger-dev-sa`), Workload Identity Federation (`github-actions-dev-pool` / `github-oidc`), and pre-existing project endpoints
- [x] Task: Conductor - User Manual Verification 'Phase 3: Batch Showcase Model, Drift Utilities, README_BATCH_JOB.md, & Live GCP Smoke Test' (Protocol in workflow.md)

---

## Verification Plan
- **Unit & Architectural Tests**: `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`
- **Static Analysis & Linting**: `uv run ruff check src templates services scripts tests`
- **Offline Slot Contract & KFP Compilation**: `uv run mdk validate` across all models

### Automated Security Check
- **Security Scanner**: Run `run-security-scanner` on all newly created files to identify common vulnerabilities (e.g., SQL injection, path traversal, hardcoded secrets). Auto-apply fixes if any findings are detected.
- **Security Audit**: Audit all new/modified code for input validation (`validate_bq_table_identifier`, `ScalarQueryParameter` SQL parameterization, `PredictRequest` strict validation, `clustering_columns` identifier allowlist, non-root serving container, least-privilege IAM) and document results via `generate-security-audit-report` in the verification walkthrough artifact.
