# Implementation Plan: `spark_pipeline_template`

> **Design Reference**: [`design_doc.md`](./design_doc.md) · **Specification**: [`spec.md`](./spec.md)

## Phase 1: Stack Update, Reusable Dataproc Serverless SDK, & Terraform Networking/IAM (`pyproject.toml`, `src/mdk/spark/`, `infra/terraform-lite/`)
- [x] Task: Update dependencies (`google-cloud-dataproc`), `conductor/tech-stack.md`, and `GCPConfig.spark_subnetwork_uri` 1608378
    - [x] Add `google-cloud-dataproc>=5.18.0` to `pyproject.toml`, refresh `uv.lock`, and document Dataproc Serverless Runtime `2.3` in `conductor/tech-stack.md`
    - [x] Write failing unit tests in `tests/unit/test_spark_sdk_and_templates.py` verifying `GCPConfig` accepts optional `spark_subnetwork_uri` while preserving backward compatibility with existing `state/dev.yml` files
    - [x] Add `spark_subnetwork_uri: Optional[str] = None` to `src/mdk/config/shared_models.py`
- [x] Task: Implement reusable `src/mdk/spark/` Pydantic models and Dataproc Serverless batch runner 0f21cda
    - [x] Write failing unit tests in `tests/unit/test_spark_sdk_and_templates.py` covering `SparkBatchConfig` / `SparkPreprocessConfig` / `SparkKpiConfig` validation (BQ table/column allowlists, GCS URI path traversal guard, `{4, 8, 16}` core validation, rejecting `spark-bigquery` in `spark.jars.packages`), SHA-256 content-addressed GCS script staging, regional `BatchControllerClient` endpoint (`{region}-dataproc.googleapis.com:443`), unique compliant `batch_id` generation, `SIGTERM` handler cancelling an active LRO/batch, and clear error reporting on failed batch state
    - [x] Implement `src/mdk/spark/{__init__,models,runner}.py` with zero concrete template/domain references to pass all tests with `>80%` coverage
- [x] Task: Add Dataproc Serverless APIs, IAM roles, and PGA-enabled VPC/subnet provisioning to `infra/terraform-lite/` & `src/mdk/cli/infra.py` 0d01835
    - [x] Write failing unit tests in `tests/unit/test_framework_compiler_and_cli.py` verifying `mdk infra up` exports `spark_subnetwork_uri` into `models/<model>/state/<env>.yml` when present in Terraform outputs (and omits cleanly when absent)
    - [x] Update `infra/terraform-lite/{locals,main,variables,outputs}.tf`, add `infra/terraform-lite/spark.tf` (enabling `dataproc.googleapis.com` & `compute.googleapis.com`, granting `roles/dataproc.editor`, `roles/dataproc.worker`, `roles/bigquery.readSessionUser` to `mdk-pipeline-<env>-sa`, and provisioning a dedicated `/20` PGA-enabled subnet + internal firewall rule when `var.spark_subnetwork_uri == ""`), and wire `spark_subnetwork_uri` in `src/mdk/cli/infra.py`
- [x] Task: Conductor - User Manual Verification 'Phase 1: Stack Update, Reusable Dataproc Serverless SDK, & Terraform Networking/IAM' (Protocol in workflow.md)

## Phase 2: Spark & GCS-Export KFP v2 Slots, Decoupled Pipeline Templates, Scaffolds, & CLI Cloning (`templates/`, `src/mdk/cli/init.py`)
- [x] Task: Implement Stage 1 `templates/preprocessing/dataproc_spark_curate/` KFP slot and PySpark curation job 1f35e6a
    - [x] Write failing unit tests covering CLI arg serialization, numeric range filter expression validation/generation, PySpark script AST/syntax validation (`py_compile`, no `.master("local")`, no `print()`, no `spark.jars.packages`), and mocked KFP slot execution outputting `curated_bq_table` + `curation_metrics`
    - [x] Implement `templates/preprocessing/dataproc_spark_curate/{__init__,component,job}.py` (omitting `from __future__ import annotations` in `@dsl.component`)
- [x] Task: Implement Stage 2 `templates/preprocessing/bq_tabular_export/` KFP slot (leaving `bq_tabular` untouched) 1f35e6a
    - [x] Write failing unit tests verifying `bq_tabular_export` reads `curated_bq_table`, executes zero-leakage chronological `70/15/15` split, exports configured `export_split` Parquet to `preprocessing.export_gcs_uri` with microsecond timestamps (`timestamp[us]`, NOT `timestamp[ns]`) for Spark 3.5 compatibility, and writes `exported_dataset_uri`
    - [x] Implement `templates/preprocessing/bq_tabular_export/{__init__,component}.py`
- [x] Task: Implement Stage 3 `templates/evaluation/dataproc_spark_kpi/` KFP slot and PySpark `applyInPandas` KPI job 1f35e6a
    - [x] Write failing unit tests verifying pure-Pandas `compute_group_kpis` math (`record_count`, `positive_count`, `positive_rate`, `mean`/`p50`/`p95` per configured numeric column, `window_start_ts`, `window_end_ts`, empty/null handling), PySpark job syntax/hygiene checks, parameterized BigQuery summary query, KFP `Output[Metrics]` logging, and `central_metrics.emit_central_metric(..., event="kpi", ...)` invocation
    - [x] Implement `templates/evaluation/dataproc_spark_kpi/{__init__,component,job}.py`
- [x] Task: Add `spark_online_pipeline` (+ dual-pipeline `scaffold/`), `spark_kpi_pipeline`, and `mdk init --from` re-rooting 9c4d94d
    - [x] Write failing unit tests in `tests/unit/test_framework_compiler_and_cli.py` for `mdk init <tmp> --pipeline spark_online_pipeline`, `mdk init <tmp> --from` re-rooting of Spark BQ tables & GCS export URIs, KFP v2 compilation of both pipelines, and AST/string guardrails asserting zero concrete template, demo model, or domain column names in `src/mdk/` and `templates/`
    - [x] Implement `templates/pipelines/spark_online_pipeline/{__init__,pipeline}.py` + `scaffold/{config,pipeline_config}.yml`, `templates/pipelines/spark_kpi_pipeline/{__init__,pipeline}.py`, and `src/mdk/cli/init.py` re-rooting
- [x] Task: Conductor - User Manual Verification 'Phase 2: Spark & GCS-Export KFP v2 Slots, Decoupled Pipeline Templates, Scaffolds, & CLI Cloning' (Protocol in workflow.md)

## Phase 3: Showcase Model, Demo Guide, Offline Verification Gate, & Optional Live GCP Smoke Test (`models/`, `docs/demo/`)
- [x] Task: Add config-only `models/shipment_delay_spark/` and `docs/demo/README_SPARK_PIPELINE_DEMO.md` 71252e0
    - [x] Write failing unit test verifying `models/shipment_delay_spark/` passes `mdk validate` and `mdk list` discovers both `shipment_delay_spark_train` and `shipment_delay_spark_kpi` with zero monitoring/CT schedules
    - [x] Create `models/shipment_delay_spark/{config/{config,pipeline_config},state/dev}.yml`, author `docs/demo/README_SPARK_PIPELINE_DEMO.md`, and link it from `README.md`
    - [x] Run full offline quality gate: `uv run ruff check src templates services scripts tests`, `uv run mypy ...`, `uv run mdk validate`, `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`, and `run-security-scanner`
- [x] Task: Execute optional live GCP smoke test & clean billable resource teardown (`fedex-mlops` / `us-central1`) 09dce8c
    - [x] Confirm with user before cloud mutations; run `mdk infra up --model shipment_delay_spark --env dev --auto-approve` (applying Dataproc APIs/IAM/PGA subnet `mdk-spark-dev-subnet`) and ensure `shipment_delays_train` is seeded (`6,000` rows)
    - [x] Run `mdk run shipment_delay_spark_train --env dev --wait` (`mdk-spark-online-pipeline-20261119163406`) and verify Stage 1 Dataproc Serverless curation (`mdk-spark-curate-20261119163741-dd80ff`, `6,000` rows -> `shipment_delays_spark_curated`) -> `bq_tabular_export` GCS Parquet (`14,466` bytes) -> XGBoost training (`roc_auc=0.807083`) -> `@champion` online endpoint deployment (`shipment-delay-spark-endpoint`, `8013008196522213376`, live `[STORM]` score `0.9597`)
    - [x] Run `mdk run shipment_delay_spark_kpi --env dev --skip-image-build --wait` (`mdk-spark-kpi-pipeline-20261119170822`) and verify Stage 3 Dataproc Serverless `applyInPandas` (`mdk-spark-kpi-20261119170850-54e662`) -> `shipment_delay_spark_kpi_metrics` (`12` groups, `180` rows, Append mode) + `aif.mlops.metrics` `event="kpi"`
    - [ ] Tear down billable smoke-test endpoint/tables/batches while preserving IAM Service Accounts & Workload Identity Federation *(explicitly deferred per user request to visually inspect live resources first)*
- [x] Task: Conductor - User Manual Verification 'Phase 3: Showcase Model, Demo Guide, Offline Verification Gate, & Optional Live GCP Smoke Test' (Protocol in workflow.md)

---

## Verification Plan
- **Unit & Architectural Tests**: `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`
- **Static Analysis & Linting**: `uv run ruff check src templates services scripts tests` and `uv run mypy src/mdk/spark src/mdk/util/framework.py src/mdk/cli/validate.py src/mdk/cli/init.py src/mdk/cli/infra.py`
- **Offline Slot Contract & KFP Compilation**: `uv run mdk validate` across all models (confirming `bq_tabular` untouched and zero domain/template pollution)
- **Automated Security Check**: Run `run-security-scanner` on all newly created files (`src/mdk/spark/`, `templates/.../dataproc_spark_*`, `templates/.../bq_tabular_export/`, `infra/terraform-lite/spark.tf`) and verify SQL identifier allowlists, parameterized BigQuery summary queries, GCS path traversal guards, and least-privilege IAM.
