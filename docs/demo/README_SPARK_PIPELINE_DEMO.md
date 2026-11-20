# Client Demo Guide: Dataproc Serverless Spark Curation, Online Endpoint Deployment & Decoupled Pandas KPI Pipeline

This runbook demonstrates `shipment_delay_spark`, showing how the **template-agnostic MLOps Development Kit (MDK)** orchestrates **Dataproc Serverless (Managed Service for Apache Spark, Runtime `2.3`)** stages inside Vertex AI / GEAP Pipelines while keeping `models/shipment_delay_spark/` 100% declarative YAML with zero domain-specific Python code and without enabling Continuous Training or Vertex AI Model Monitoring.

## 1. Architectural Breakdown

| Layer | Component / Path | Action Required | Architectural Outcome |
| :--- | :--- | :---: | :--- |
| **Decoupled KFP Pipelines** | [`spark_online_pipeline/pipeline.py`](../../templates/pipelines/spark_online_pipeline/pipeline.py) & [`spark_kpi_pipeline/pipeline.py`](../../templates/pipelines/spark_kpi_pipeline/pipeline.py) | **Built into catalog** | Separates Stage 1+2 training & online deployment from decoupled Stage 3 KPI analytics; omits Model Monitoring and CT schedules |
| **Reusable Spark SDK** | [`src/mdk/spark/{models,runner}.py`](../../src/mdk/spark/runner.py) | **Built into MDK** | Content-addresses PySpark scripts to GCS, submits regional `BatchControllerClient` jobs (`{region}-dataproc.googleapis.com:443`), enforces Dataproc core floors (`{4, 8, 16}`), blocks `spark-bigquery` JAR collisions, and cancels active batches on `SIGTERM` |
| **Stage 1 Spark Curation Slot** | [`templates/preprocessing/dataproc_spark_curate/`](../../templates/preprocessing/dataproc_spark_curate/component.py) | **Bound in YAML** | Reads `shipment_delays_train` via BigQuery Storage Read API, deduplicates by YAML `id_columns`, enforces YAML `numeric_filters` + optional lookback/stratified caps, and overwrites `shipment_delays_spark_curated` (`writeMethod="direct"`) |
| **Stage 2 Split & GCS Parquet Export** | [`templates/preprocessing/bq_tabular_export/`](../../templates/preprocessing/bq_tabular_export/component.py) | **Bound in YAML** | Leaves [`bq_tabular`](../../templates/preprocessing/bq_tabular/component.py) untouched; splits chronologically (`70/15/15`) and exports microsecond-coerced Parquet (`timestamp[us]` for Spark 3.5 compatibility) to GCS |
| **Train / Evaluate / Online Serve** | [`xgboost_sklearn`](../../templates/training/xgboost_sklearn/component.py), [`champion_challenger`](../../templates/evaluation/champion_challenger/component.py), [`vertex_online_endpoint`](../../templates/serving/vertex_online_endpoint/component.py) | **0 changes** | Reuses unified `ColumnTransformer + XGBClassifier`, ROC-AUC blessing gate, `@champion` promotion, Evaluations tab, `model_card.json`, and 100%-traffic Vertex AI Endpoint |
| **Stage 3 Spark KPI Slot** | [`templates/evaluation/dataproc_spark_kpi/`](../../templates/evaluation/dataproc_spark_kpi/component.py) | **Bound in YAML** | Reads exported GCS Parquet in Dataproc Serverless, runs distributed `applyInPandas` grouped by YAML `group_by_columns` (`origin_region`, `carrier_tier`), appends KPI rows to BigQuery, and emits `aif.mlops.metrics` (`event="kpi"`) |
| **Terraform Networking & IAM** | [`infra/terraform-lite/spark.tf`](../../infra/terraform-lite/spark.tf) | **Applied via `mdk infra up`** | Enables `dataproc.googleapis.com` & `compute.googleapis.com`, grants `roles/dataproc.editor`, `roles/dataproc.worker`, and `roles/bigquery.readSessionUser`, and provisions a dedicated `/20` Private Google Access subnet (`mdk-spark-dev-subnet`) exported to `state/dev.yml` |

```mermaid
flowchart LR
    subgraph P1["Pipeline 1: shipment_delay_spark_train (No Monitoring / No CT)"]
        BQRaw[("BigQuery Raw Table\nshipment_delays_train")] -->|"BQ Storage Read API"| S1["spark_preprocess\nDataproc Serverless 2.3\n(Dedup + Range Filters)"]
        S1 -->|"Direct BQ Write (overwrite)"| BQCur[("BigQuery Curated Table\nshipment_delays_spark_curated")]
        S1 -.->|"curated_bq_table"| P2["preprocess\nbq_tabular_export\n(70/15/15 Chronological Split)"]
        BQCur --> P2
        P2 --> TR["train: xgboost_sklearn"] --> EV["evaluate: champion_challenger"]
        EV -->|"is_blessed == True"| SV["serve: vertex_online_endpoint"]
        SV --> EP["Vertex AI Online Endpoint\nshipment-delay-spark-endpoint"]
        P2 -->|"timestamp[us] Parquet"| GCS[("GCS Export\ngs://.../spark_exports/.../test/data.parquet")]
    end

    subgraph P2Graph["Pipeline 2: shipment_delay_spark_kpi (Decoupled Cadence)"]
        GCS -->|"spark.read.parquet()"| S3["spark_kpi\nDataproc Serverless 2.3\n(groupBy + applyInPandas)"]
        S3 -->|"Direct BQ Write (append)"| BQKPI[("BigQuery KPI Table\nshipment_delay_spark_kpi_metrics")]
        S3 -->|"Parameterized Summary Query"| CM["KFP Metrics +\ncentral_metrics (event='kpi')"]
    end
```

### Why `BatchControllerClient` Instead of GCPC `DataprocPySparkBatchOp`
- `google-cloud-pipeline-components==2.23.0` pins `google-cloud-aiplatform<2,>=1.14.0`, which conflicts with `fedex-mlops`'s locked `google-cloud-aiplatform==2.6.0`. `google-cloud-dataproc>=5.18.0` has zero conflict.
- `DataprocPySparkBatchOp` emits only a raw `gcp_resources` string; wrapping `BatchControllerClient` in an MDK `@dsl.component` preserves static `SLOT_CONTRACTS`, Vertex MLMD artifacts (`Output[Metrics]`, `Output[Artifact]`), content-addressed GCS script staging, `SIGTERM` batch cancellation, and `central_metrics` `"kpi"` telemetry.

## 2. End-to-End CLI Runbook

### Step 1: Offline Validation & Discovery
```bash
uv run mdk list
uv run mdk validate --model shipment_delay_spark
```

To scaffold a brand-new Spark model or clone `shipment_delay_spark` with automatic BQ/GCS re-rooting:
```bash
# Scaffold from scratch:
uv run mdk init regional_eta_spark --pipeline spark_online_pipeline

# Or clone existing model (re-roots curated/KPI BQ tables, GCS export URI, endpoint, & experiment):
uv run mdk init regional_eta_spark --from shipment_delay_spark
```

### Step 2: Provision Dataproc APIs, IAM & Private Google Access Subnet
```bash
uv run mdk infra up \
  --model shipment_delay_spark \
  --env dev \
  --project fedex-mlops \
  --region us-central1 \
  --auto-approve
```
Verify `models/shipment_delay_spark/state/dev.yml` contains `spark_subnetwork_uri: projects/fedex-mlops/regions/us-central1/subnetworks/mdk-spark-dev-subnet` (or pass `-var=spark_subnetwork_uri=...` to reuse an existing enterprise subnet).

### Step 3: Seed Existing Synthetic Data (Zero Extra Data Required)
```bash
uv run python scripts/seed_data.py --model shipment_delay_spark --env dev --rows 6000
```

### Step 4: Run Pipeline 1 (`shipment_delay_spark_train`)
```bash
uv run mdk run shipment_delay_spark_train --env dev --wait
```
**Console Checkpoints:**
1. **Dataproc -> Batches (`us-central1`)**: Inspect `mdk-spark-curate-*` (Runtime `2.3`, subnet `mdk-spark-dev-subnet`, reading `shipment_delays_train` via BigQuery Storage Read API and writing `shipment_delays_spark_curated`).
2. **Cloud Storage**: Verify `gs://fedex-mlops-dev-mdk-data/spark_exports/shipment_delay_spark/test/data.parquet`.
3. **Vertex AI -> Endpoints**: Verify `shipment-delay-spark-endpoint` serves `@champion` at 100% traffic (`uv run python scripts/predict_endpoint.py --endpoint-name shipment-delay-spark-endpoint`).

### Step 5: Run Decoupled Pipeline 2 (`shipment_delay_spark_kpi`)
```bash
uv run mdk run shipment_delay_spark_kpi --env dev --skip-image-build --wait
```
**Console Checkpoints:**
1. **Dataproc -> Batches (`us-central1`)**: Inspect `mdk-spark-kpi-*` executing `applyInPandas` over the exported GCS Parquet snapshot.
2. **BigQuery**: Query the appended KPI rows:
   ```sql
   SELECT run_id, origin_region, carrier_tier, record_count, positive_rate,
          distance_miles_mean, hub_utilization_pct_p95, window_start_ts, window_end_ts
   FROM `fedex-mlops.ml_dataset.shipment_delay_spark_kpi_metrics`
   ORDER BY computed_at_ts DESC, origin_region, carrier_tier
   LIMIT 20;
   ```
3. **Cloud Logging**: Filter `logName="projects/fedex-mlops/logs/aif.mlops.metrics" AND jsonPayload.event="kpi"` to inspect the aggregate central-metrics entry.

## 3. Targeted Teardown (Preserve IAM Service Accounts & WIF)
After a live showcase, delete billable online endpoints and demo tables without destroying shared Service Accounts or Workload Identity Federation:
```bash
# Undeploy & delete the online endpoint
ENDPOINT_ID=$(gcloud ai endpoints list --project=fedex-mlops --region=us-central1 \
  --filter='displayName="shipment-delay-spark-endpoint"' --format='value(name)')
if [ -n "$ENDPOINT_ID" ]; then
  for DM_ID in $(gcloud ai endpoints describe "$ENDPOINT_ID" --project=fedex-mlops --region=us-central1 --format='value(deployedModels[].id)'); do
    gcloud ai endpoints undeploy-model "$ENDPOINT_ID" --project=fedex-mlops --region=us-central1 --deployed-model-id="$DM_ID"
  done
  gcloud ai endpoints delete "$ENDPOINT_ID" --project=fedex-mlops --region=us-central1 --quiet
fi

# Remove demo BigQuery output tables (optional)
bq rm -f -t fedex-mlops:ml_dataset.shipment_delays_spark_curated
bq rm -f -t fedex-mlops:ml_dataset.shipment_delay_spark_kpi_metrics
```
