# Specification: `spark_pipeline_template`

> **Full Design Document**: See [`design_doc.md`](./design_doc.md) for architecture diagrams, dependency/runtime audit, guardrails, and file-by-file contracts.

## 1. Problem Statement
ML teams running Vertex AI / GEAP Pipelines often need distributed **Dataproc Serverless (Managed Service for Apache Spark)** stages alongside standard KFP v2 training and online endpoint serving—specifically: (1) a pre-training Spark curation step reading curated BigQuery tables via the Storage Read API, and (2) a decoupled post-preprocessing Spark analytics step using distributed Pandas (`applyInPandas`) over an exported GCS Parquet snapshot to compute and append KPIs to BigQuery—without enabling Continuous Training or Vertex AI Model Monitoring. `fedex-mlops` currently lacks Dataproc Serverless orchestration, Spark-compatible Parquet export, Terraform Dataproc/PGA networking, and decoupled Spark pipeline templates.

## 2. Functional Requirements
- **FR-1 Reusable Dataproc Serverless SDK (`src/mdk/spark/`, `pyproject.toml`, `src/mdk/config/shared_models.py`)**:
  - Add `google-cloud-dataproc>=5.18.0` (avoiding `google-cloud-pipeline-components`'s hard `<2` conflict with `google-cloud-aiplatform==2.6.0`) and document the stack addition in [`conductor/tech-stack.md`](../../tech-stack.md).
  - Add optional `spark_subnetwork_uri: Optional[str] = None` to `GCPConfig`.
  - Implement `src/mdk/spark/{models,runner}.py` with strict Pydantic validation (BQ table/column identifier allowlists, GCS URI validation, core floors `{4, 8, 16}`, blocking `spark-bigquery` in `spark.jars.packages`), SHA-256 content-addressed GCS script staging, regional `BatchControllerClient` (`{region}-dataproc.googleapis.com:443`), unique compliant `batch_id` generation, Console URL logging, and `SIGTERM` cancellation of in-flight batches.
- **FR-2 Dataproc Serverless & PGA Networking Terraform (`infra/terraform-lite/`, `src/mdk/cli/infra.py`)**:
  - Enable `dataproc.googleapis.com` and `compute.googleapis.com` in `locals.tf`.
  - Grant `roles/dataproc.editor`, `roles/dataproc.worker`, and `roles/bigquery.readSessionUser` to `mdk-pipeline-<env>-sa`.
  - Add `infra/terraform-lite/spark.tf` provisioning a dedicated `/20` Private Google Access subnet (`mdk-spark-<env>-vpc` / `mdk-spark-<env>-subnet` + internal firewall rule) when `var.spark_subnetwork_uri == ""` (or passing through `var.spark_subnetwork_uri`), and export `spark_subnetwork_uri` into `models/<model>/state/<env>.yml` via `mdk infra up`.
- **FR-3 Composable Spark & GCS-Export KFP v2 Slots (`templates/`)**:
  - **Stage 1 (`templates/preprocessing/dataproc_spark_curate/`)**: KFP slot + self-contained PySpark script reading BigQuery via Storage Read API, deduplicating by YAML `id_columns` ordered by `timestamp_column`, dropping null target/timestamp rows, applying YAML `numeric_filters` and optional lookback/stratified caps, writing curated BigQuery table (`writeMethod="direct"`, `mode="overwrite"`), and outputting `curated_bq_table: OutputPath(str)` + `curation_metrics: Output[Metrics]`.
  - **Stage 2 (`templates/preprocessing/bq_tabular_export/`)**: Dedicated preprocess slot (leaving `bq_tabular` untouched) reading `curated_bq_table`, performing zero-leakage chronological `70/15/15` split, and exporting the configured `export_split` (`test`) as Spark-3.5-compatible Parquet (`coerce_timestamps="us", allow_truncated_timestamps=True`) to `preprocessing.export_gcs_uri`.
  - **Stage 3 (`templates/evaluation/dataproc_spark_kpi/`)**: KFP slot + self-contained PySpark `applyInPandas` script reading GCS Parquet, computing YAML-driven grouped Pandas KPIs (`record_count`, `positive_count`, `positive_rate`, plus `mean`/`p50`/`p95` of `numeric_kpi_columns`, `window_start_ts`, `window_end_ts`, `run_id`, `model_name`, `computed_at_ts`), writing to BigQuery KPI table (`writeMethod="direct"`, `mode="append"`), running a parameterized BQ summary query to populate `kpi_metrics: Output[Metrics]`, and emitting `mdk.util.central_metrics.emit_central_metric(..., event="kpi", ...)`.
- **FR-4 Decoupled Pipeline Templates, Scaffold, & `--from` Cloning (`templates/pipelines/`, `src/mdk/cli/init.py`)**:
  - Add `templates/pipelines/spark_online_pipeline/` (`spark_preprocess -> preprocess -> train -> evaluate -> dsl.If(is_blessed == True): serve`, zero monitoring/CT, with dual-pipeline `scaffold/`) and `templates/pipelines/spark_kpi_pipeline/` (`spark_kpi`).
  - Extend `src/mdk/cli/init.py` `_clone_from_existing_model` to re-root `spark_preprocessing.curated_bq_table`, `preprocessing.export_gcs_uri`, `spark_kpi.input_gcs_uri`, and `spark_kpi.output_kpi_bq_table`.
- **FR-5 Showcase Model & Demo Documentation (`models/shipment_delay_spark/`, `docs/demo/`)**:
  - Add config-only `models/shipment_delay_spark/` (`config/{config,pipeline_config}.yml` + `state/dev.yml`) reusing `shipment_delays_train` with zero extra data.
  - Add `docs/demo/README_SPARK_PIPELINE_DEMO.md` and link it from `README.md`.

## 3. Acceptance Criteria
1. `test_core_mdk_package_never_references_concrete_templates_or_demo_names` and domain-agnosticism guards confirm zero concrete template names, demo model names, or domain column names (`shipment_id`, `origin_region`, `carrier_tier`, `is_delayed`) appear in `src/mdk/` or `templates/`.
2. `templates/preprocessing/bq_tabular/component.py` has zero diff; all existing models (`shipment_delay_demo`, `shipment_delay_rf`, `shipment_delay_knn`, `shipment_delay_batch`) continue to pass `mdk validate` and all existing tests.
3. `uv run mdk validate --model shipment_delay_spark` and `mdk init <tmp> --pipeline spark_online_pipeline` + `mdk init <tmp> --from shipment_delay_spark` pass cleanly.
4. Pure-Python/Pandas unit tests verify Stage 1 filter/arg construction, Stage 2 microsecond Parquet timestamp coercion (`pyarrow.parquet.read_schema` confirms `timestamp[us]`, never `timestamp[ns]`), Stage 3 `compute_group_kpis` Pandas math + `central_metrics` `"kpi"` emission, and `src/mdk/spark/` regional client / `SIGTERM` cancellation / `spark-bigquery` JAR rejection.
5. Full offline gate passes: `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`, `uv run ruff check src templates services scripts tests`, and `uv run mypy`.
6. Optional live GCP smoke test in `fedex-mlops` (`us-central1`) verifies `mdk infra up`, `shipment_delay_spark_train` (Dataproc Serverless curation -> `bq_tabular_export` GCS Parquet -> XGBoost -> online endpoint), `shipment_delay_spark_kpi` (Dataproc Serverless `applyInPandas` -> BigQuery KPI table append + `aif.mlops.metrics` `event="kpi"`), followed by clean teardown of billable endpoints/tables while preserving IAM SAs & WIF.
