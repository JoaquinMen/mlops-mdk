# Design Document: `spark_pipeline_template` (`spark_pipeline_template_20261119`)

## 1. Context & Problem Statement
Enterprise MLOps pipelines on Google Cloud (Vertex AI / GEAP Pipelines) frequently combine **Serverless Spark (Dataproc Serverless)** data engineering and KPI analytics stages with standard Kubeflow Pipelines (KFP v2) ML training and online endpoint deployment:
- **Stage 1 (Curate & Extract):** Distributed Serverless Spark reading curated warehouse tables from BigQuery via the BigQuery Storage Read API, applying event filtering, deduplication, and windowing/sampling.
- **Stage 2 (Preprocess, Train, Evaluate, Serve):** Chronological train/val/test split, model training, Champion/Challenger approval gating, and Vertex AI Online Endpoint deployment (without Continuous Training / Model Monitoring overhead when a team opts out).
- **Stage 3 (Decoupled Analytics & KPI Evaluation):** An independently scheduled/triggered Serverless Spark job running distributed Pandas (`applyInPandas`) over an exported dataset snapshot in GCS to compute operational/business KPIs and append them to a BigQuery KPI table (plus central observability emission).

Today, `fedex-mlops` has no Dataproc Serverless SDK, no Spark slot components, no GCS-exporting preprocess slot, no Dataproc/VPC Private Google Access Terraform provisioning, and no decoupled `spark_online_pipeline` + `spark_kpi_pipeline` templates.

---

## 2. Architecture Overview

### 2.1 End-to-End Two-Pipeline Topology

```mermaid
flowchart LR
    subgraph P1["Pipeline 1: spark_online_pipeline (No Monitoring / No CT)"]
        BQRaw[("BigQuery Raw Table\nshipment_delays_train")] -->|"BQ Storage Read API"| S1["spark_preprocess\nDataproc Serverless 2.3\n(Dedup + Event Filter + Window)"]
        S1 -->|"Direct BQ Write (overwrite)"| BQCur[("BigQuery Curated Table\nshipment_delays_spark_curated")]
        S1 -.->|"curated_bq_table (KFP edge)"| P2["preprocess\nbq_tabular_export\n(70/15/15 Chronological Split)"]
        BQCur --> P2
        P2 -->|"train + val Parquet"| TR["train\nxgboost_sklearn\n(existing slot)"]
        P2 -->|"test Parquet"| EV["evaluate\nchampion_challenger\n(existing slot)"]
        TR -->|"model.joblib"| EV
        EV -->|"dsl.If(is_blessed == True)"| SV["serve\nvertex_online_endpoint\n(existing slot)"]
        SV --> EP["Vertex AI Online Endpoint\n100% traffic @champion"]
        P2 -->|"Coerced us-timestamp Parquet"| GCS[("GCS Export Bucket\ngs://.../spark_exports/.../test.parquet")]
    end

    subgraph P2Graph["Pipeline 2: spark_kpi_pipeline (Decoupled Cadence)"]
        GCS -->|"spark.read.parquet()"| S3["spark_kpi\nDataproc Serverless 2.3\n(groupBy + applyInPandas)"]
        S3 -->|"Direct BQ Write (append)"| BQKPI[("BigQuery KPI Table\nshipment_delay_spark_kpi_metrics")]
        S3 -->|"Parameterized BQ Summary Query"| CM["KFP Metrics +\ncentral_metrics (event='kpi')"]
    end
```

### 2.2 Dataproc Serverless Execution Sequence (`src/mdk/spark/runner.py`)

```mermaid
sequenceDiagram
    autonumber
    participant KFP as "KFP Slot Pod (standard:latest)"
    participant GCS as "GCS Data Bucket"
    participant DP as "Dataproc Serverless (Regional API)"
    participant BQ as "BigQuery (Storage Read / Direct Write)"
    participant LOG as "Cloud Logging (aif.mlops.metrics)"

    KFP->>KFP: Load config.yml + state/<env>.yml (Pydantic validation)
    KFP->>GCS: Upload job.py content-addressed (SHA-256)
    KFP->>KFP: Register SIGTERM cancellation handler
    KFP->>DP: BatchControllerClient.create_batch() [Runtime 2.3, PGA subnet, SA]
    DP->>GCS: Fetch staged job.py
    DP->>BQ: Read BQ table (Stage 1) or Read GCS Parquet (Stage 3)
    DP->>DP: Execute PySpark / applyInPandas transforms
    DP->>BQ: Direct write (overwrite Stage 1 / append Stage 3)
    DP-->>KFP: LRO completes (SUCCEEDED)
    KFP->>BQ: Parameterized summary query (row count / KPI rollup)
    KFP->>LOG: emit_central_metric(..., event="kpi") [Stage 3 only]
    KFP-->>KFP: Write KFP Outputs (curated_bq_table / Output[Metrics])
```

---

## 3. Key Design Decisions & Verified Technical Guardrails

| Decision Area | Chosen Design | Alternatives Rejected & Why |
| :--- | :--- | :--- |
| **Pipeline Topology** | Two decoupled pipelines under one model: `spark_online_pipeline` (`spark_preprocess -> preprocess -> train -> evaluate -> dsl.If(is_blessed): serve`) and `spark_kpi_pipeline` (`spark_kpi`), with `schedules` disabled (`null`) and zero monitoring/CT. | Single synchronous pipeline rejected because Stage 3 runs on a decoupled analytics cadence; merging them forces unnecessary endpoint redeployment or mixes execution cadences. |
| **Spark Engine & KFP Integration** | **Dataproc Serverless (`Batches`, Runtime `2.3`)** orchestrated by MDK `@dsl.component` slots calling `google.cloud.dataproc_v1.BatchControllerClient` via reusable `src/mdk/spark/`. | **GCPC `DataprocPySparkBatchOp` rejected**: PyPI verification confirmed `google-cloud-pipeline-components==2.23.0` pins `google-cloud-aiplatform<2,>=1.14.0`, which hard-conflicts with `fedex-mlops`'s locked `google-cloud-aiplatform==2.6.0`; GCPC also outputs only `gcp_resources` JSON (breaking KFP `SLOT_CONTRACTS` & MLMD lineage). **Dataproc GCE clusters** rejected (cluster lifecycle + idle VM cost). **BigQuery Spark Stored Procedures** rejected (connection coupling, no free tier, poor GCS/MLMD parity). |
| **Stage 1 -> Stage 2 -> Stage 3 Handoff** | Keep [`templates/preprocessing/bq_tabular/component.py`](../../../templates/preprocessing/bq_tabular/component.py) untouched. Add a dedicated [`templates/preprocessing/bq_tabular_export/component.py`](../../../templates/preprocessing/bq_tabular_export/component.py) slot accepting `curated_bq_table: str` from `spark_preprocess` and dumping the configured `export_split` (`test`) as Parquet to a stable `preprocessing.export_gcs_uri`. | Mutating `bq_tabular` rejected to eliminate regression risk on `e2e_ct_pipeline` and `ct_training_pipeline`. Skipping GCS export rejected because decoupled Pipeline 2 cannot discover KFP's ephemeral per-run artifact paths. |
| **Stage 3 Mechanics** | PySpark `df.groupBy(group_cols).applyInPandas(...)` (no ML model deserialization) reading GCS Parquet, computing YAML-driven grouped KPIs in Pandas, appending to BigQuery, and emitting `central_metrics` (`event="kpi"`). | Loading `model.joblib` inside Spark workers rejected: `fedex-mlops` trains on Python 3.12 / `scikit-learn==1.9.1` / `xgboost==3.0.5`, whereas Dataproc Runtime `2.3` ships Python 3.11 / `scikit-learn 1.6`, which would force custom Spark Docker image maintenance. |
| **Dataproc Runtime & Networking** | Runtime `2.3` (Spark 3.5, Python 3.11, built-in `pandas`/`pyarrow`/`spark-bigquery`) + `infra/terraform-lite/spark.tf` enabling `dataproc.googleapis.com` & `compute.googleapis.com`, granting `roles/dataproc.editor`, `roles/dataproc.worker`, `roles/bigquery.readSessionUser` to `mdk-pipeline-<env>-sa`, and provisioning a dedicated `/20` PGA-enabled subnet (`mdk-spark-<env>-subnet`) + internal firewall rule (overrideable via `var.spark_subnetwork_uri`). | Runtime `3.0` deferred (introduces `roles/dataproc.serverlessNode` / `gcp-sa-dataprocrmnode` IAM differences with no benefit since `model.joblib` is not unpickled in Spark). Relying on `default` subnet rejected because org policies often delete `default` or omit Private Google Access. |

### Critical Engineering Guardrails Pre-Empted by Research
1. **Parquet Timestamp Coercion (Spark 3.5 Compatibility):** `pandas 3.1.0` + `pyarrow 26.0.0` defaults to `TIMESTAMP(NANOS)`, which crashes Spark 3.5 (`Illegal Parquet type: INT64 (TIMESTAMP(NANOS,true))`). `bq_tabular_export` MUST write the GCS export with `coerce_timestamps="us", allow_truncated_timestamps=True` (and explicit `pa.timestamp("us", tz="UTC")`).
2. **Regional Dataproc Endpoint:** `BatchControllerClient` MUST set `client_options={"api_endpoint": f"{region}-dataproc.googleapis.com:443"}`.
3. **No `spark-bigquery` JAR Injection:** Dataproc Serverless Runtime `2.3` pre-bundles `spark-bigquery-with-dependencies`. `SparkBatchConfig` rejects any `spark.jars.packages` containing `spark-bigquery` to prevent `NoSuchMethodError` classpath collisions.
4. **Dataproc Serverless Core Floors:** Valid `spark.driver.cores` and `spark.executor.cores` values are `{4, 8, 16}` (default `4`, with `spark.dynamicAllocation.initialExecutors=2`, `spark.dynamicAllocation.maxExecutors=4` for cost-capped smoke tests).
5. **Orphan Batch Prevention (`SIGTERM`):** `src/mdk/spark/runner.py` registers a `SIGTERM` handler while polling the batch LRO to cancel/delete the running Dataproc batch if the Vertex AI PipelineJob is cancelled.
6. **Domain & Template Agnosticism:** Zero concrete template names, demo model names, or domain column names (`shipment_id`, `origin_region`, `carrier_tier`, `is_delayed`) in `src/mdk/` or `templates/` (enforced by `tests/unit/test_framework_compiler_and_cli.py`).
7. **Zero Local JVM / PySpark Bloat in `standard:latest`:** PySpark scripts (`job.py`) keep pure-Python/Pandas transforms and argument parsing cleanly separable from lazy `pyspark` imports so `pytest` tests all transformation/KPI logic offline without installing Java or PySpark in `.venv` or `standard:latest`.

---

## 4. Slot Contracts & Component Interfaces

### 4.1 `templates/pipelines/spark_online_pipeline/pipeline.py`
```python
SLOT_CONTRACTS: dict[str, set[str]] = {
    "spark_preprocess": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "curated_bq_table",
        "curation_metrics",
    },
    "preprocess": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "curated_bq_table",
        "train_dataset",
        "val_dataset",
        "test_dataset",
        "exported_dataset_uri",
    },
    "train": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "train_dataset",
        "val_dataset",
        "trained_model",
        "train_metrics",
    },
    "evaluate": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "trained_model",
        "test_dataset",
        "scalar_metrics",
        "classification_metrics",
        "is_blessed",
    },
    "serve": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "trained_model",
        "scalar_metrics",
        "registered_model",
        "serving_target",
    },
}
```
Notice `train`, `evaluate`, and `serve` reuse the **exact** existing catalog slots (`xgboost_sklearn`, `champion_challenger`, `vertex_online_endpoint`) with zero changes!

### 4.2 `templates/pipelines/spark_kpi_pipeline/pipeline.py`
```python
SLOT_CONTRACTS: dict[str, set[str]] = {
    "spark_kpi": {
        "gcp_config_filename",
        "pipeline_config_filename",
        "general_config_filename",
        "pipeline_job_name",
        "kpi_table_artifact",
        "kpi_metrics",
    },
}
```

---

## 5. YAML Configuration Schema & Environment State Bindings

### 5.1 Model Workload Config (`models/shipment_delay_spark/config/config.yml`)

```yaml
general:
  model_name: shipment-delay-spark-predictor
  model_inference_reference: champion

spark:
  runtime_version: "2.3"
  ttl_seconds: 1800
  # Optional per-model override; defaults to `spark_subnetwork_uri` from `state/<env>.yml`
  subnetwork_uri: null
  properties:
    spark.driver.cores: "4"
    spark.executor.cores: "4"
    spark.dynamicAllocation.initialExecutors: "2"
    spark.dynamicAllocation.maxExecutors: "4"

spark_preprocessing:
  raw_source_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_train"
  curated_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_spark_curated"
  batch_id_prefix: "mdk-spark-curate"
  deduplicate: true
  lookback_days: null          # Optional trailing window from MAX(timestamp_column)
  max_rows_per_class: null     # Optional stratified cap per target class
  numeric_filters:
    distance_miles: { min: 0.0 }
    package_weight_lbs: { min: 0.0 }
    weather_severity_index: { min: 0.0, max: 1.0 }
    hub_utilization_pct: { min: 0.0, max: 100.0 }

preprocessing:
  source_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_train"
  baseline_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_baseline"
  timestamp_column: dispatch_timestamp
  id_columns: [shipment_id]
  target_column: is_delayed
  numeric_features:
    - distance_miles
    - package_weight_lbs
    - weather_severity_index
    - hub_utilization_pct
  categorical_features:
    - carrier_tier
    - origin_region
    - destination_region
  train_split: 0.70
  val_split: 0.15
  test_split: 0.15
  rolling_window_rows: 1200
  export_split: test
  export_gcs_uri: "gs://{data_bucket}/spark_exports/shipment_delay_spark/test/data.parquet"

spark_kpi:
  input_gcs_uri: "gs://{data_bucket}/spark_exports/shipment_delay_spark/test/data.parquet"
  output_kpi_bq_table: "{project_id}.{bq_dataset_id}.shipment_delay_spark_kpi_metrics"
  batch_id_prefix: "mdk-spark-kpi"
  group_by_columns:
    - origin_region
    - carrier_tier
  numeric_kpi_columns:
    - distance_miles
    - hub_utilization_pct
    - weather_severity_index
  emit_central_metrics: true

schedules:
  shipment_delay_spark_train: null
  shipment_delay_spark_kpi: null
```

### 5.2 Environment State Bindings (`models/shipment_delay_spark/state/dev.yml`)
- **Existing models (`shipment_delay_demo`, `shipment_delay_rf`, `shipment_delay_knn`, `shipment_delay_batch`) require zero changes** because `spark_subnetwork_uri` is `Optional[str] = None` in `GCPConfig`.
- **Spark models add only one Terraform-owned field (`spark_subnetwork_uri`)** to `state/<env>.yml`; Dataproc Serverless reuses existing `project_id`, `region`, `pipeline_service_account`, `data_bucket`, and `bq_dataset_id`. All workload knobs (`runtime_version`, cores, executors, filters, KPI columns) stay in `config/config.yml`.
- **Resolution precedence in `src/mdk/spark/runner.py`:** `config.yml` (`spark.subnetwork_uri`) → `state/<env>.yml` (`spark_subnetwork_uri`) → omitted (Dataproc regional `default` subnet, logging a warning that Private Google Access must be enabled).

```yaml
project_id: fedex-mlops
region: us-central1
pipeline_service_account: mdk-pipeline-dev-sa@fedex-mlops.iam.gserviceaccount.com
data_bucket: fedex-mlops-dev-mdk-data
pipeline_staging_dir: gs://fedex-mlops-dev-mdk-data/staging
artifact_registry_repo: us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo
expanded_model_registry_endpoint: ''
experiment_name: shipment-delay-spark-dev
deployment_environment: dev
bq_dataset_id: ml_dataset
kfp_artifact_registry_repo: https://us-central1-kfp.pkg.dev/fedex-mlops/kfp-pipelines-repo
spark_subnetwork_uri: projects/fedex-mlops/regions/us-central1/subnetworks/mdk-spark-dev-subnet
```

---

## 6. File-by-File Implementation Blueprint

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml` + `uv.lock` + `conductor/tech-stack.md` | Add `google-cloud-dataproc>=5.18.0` and document Dataproc Serverless Runtime `2.3`. |
| `src/mdk/config/shared_models.py` | Add optional `spark_subnetwork_uri: Optional[str] = None` to `GCPConfig`. |
| `src/mdk/spark/{__init__,models,runner}.py` | Pydantic validation (`SparkBatchConfig`, `SparkPreprocessConfig`, `SparkKpiConfig`), content-addressed GCS script staging, regional `BatchControllerClient` submission/polling, `SIGTERM` batch cancellation, Console URL logging. |
| `infra/terraform-lite/{locals,main,variables,outputs,spark}.tf` + `src/mdk/cli/infra.py` | Enable `dataproc.googleapis.com` & `compute.googleapis.com`, grant Dataproc/BQ Storage Read IAM roles to `mdk-pipeline-<env>-sa`, provision optional PGA-enabled Spark VPC/subnet/firewall (`var.spark_subnetwork_uri` override), and export `spark_subnetwork_uri` to `state/<env>.yml`. |
| `templates/preprocessing/dataproc_spark_curate/{__init__,component,job}.py` | Stage 1 KFP slot + self-contained PySpark curation script (Storage Read API -> dedup/filter/window -> direct BQ write overwrite). |
| `templates/preprocessing/bq_tabular_export/{__init__,component}.py` | Stage 2 KFP preprocess slot reading `curated_bq_table`, splitting `70/15/15`, and exporting microsecond-coerced Parquet to `preprocessing.export_gcs_uri`. |
| `templates/evaluation/dataproc_spark_kpi/{__init__,component,job}.py` | Stage 3 KFP slot + self-contained PySpark `applyInPandas` KPI script (GCS Parquet -> grouped Pandas KPIs -> direct BQ write append -> parameterized summary query -> KFP `Output[Metrics]` + `central_metrics.emit_central_metric(..., event="kpi")`). |
| `templates/pipelines/spark_online_pipeline/{__init__,pipeline}.py` + `scaffold/{config,pipeline_config}.yml` | Pipeline 1 DAG + dual-pipeline scaffold for `mdk init <model> --pipeline spark_online_pipeline`. |
| `templates/pipelines/spark_kpi_pipeline/{__init__,pipeline}.py` | Pipeline 2 DAG (`spark_kpi`). |
| `src/mdk/cli/init.py` | Re-root `spark_preprocessing.curated_bq_table`, `preprocessing.export_gcs_uri`, `spark_kpi.input_gcs_uri`, and `spark_kpi.output_kpi_bq_table` during `mdk init --from`. |
| `models/shipment_delay_spark/{config/{config,pipeline_config},state/dev}.yml` | Config-only showcase model reusing existing `shipment_delays_train` data. |
| `docs/demo/README_SPARK_PIPELINE_DEMO.md` + `README.md` | End-to-end architecture explanation, Dataproc Serverless rationale, and copy-paste CLI runbook. |
| `tests/unit/test_spark_sdk_and_templates.py` (+ extensions to existing CLI/invariant tests) | Full TDD unit & architectural test suite (`>80%` coverage). |
