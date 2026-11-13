# Client Demo Guide: Deploying a KNN Classifier with Native Vertex AI Feature Store (Zero Pipeline or CT Changes)

This runbook answers two common client & engineering questions and walks through a live demonstration of onboarding **`shipment_delay_knn`** — a **K-Nearest Neighbors (`KNeighborsClassifier`)** model backed by **Native Vertex AI Feature Store (Point-in-Time `AS OF` joins + ML Metadata Lineage + Registry Evaluations + GCS Model Cards)**:

1. **Do we need to modify the end-to-end Kubeflow pipeline (`templates/pipelines/e2e_ct_pipeline/pipeline.py`)?**  
   **No — 0 changes.** `e2e_ct_pipeline/pipeline.py` dynamically loads whichever 5 slot modules are bound in `models/<model>/config/pipeline_config.yml` against `SLOT_CONTRACTS`.
2. **Is the latest Feature Store capability already included and ready for a new model?**  
   **Yes.** `templates/preprocessing/vertex_feature_store/component.py` is already in the catalog and honors `SLOT_CONTRACTS["preprocess"]`. By binding `preprocess` to `vertex_feature_store` and `train` to `templates/training/knn_sklearn/component.py` inside `models/shipment_delay_knn/`, a brand-new algorithm gets Feature Store sync, Point-in-Time joins, MLMD lineage, Model Evaluations, and automated drift retraining out of the box.

---

## 1. What Changes vs. What Stays 100% Untouched

| Layer | Component / Path | Action Required | What to Tell the Client |
| :--- | :--- | :---: | :--- |
| **Canonical KFP Pipeline** | [`templates/pipelines/e2e_ct_pipeline/pipeline.py`](../../templates/pipelines/e2e_ct_pipeline/pipeline.py) | **0 changes** | *"Every model—XGBoost, Random Forest, or KNN—runs on the exact same orchestration DAG. Nothing in the pipeline code changes."* |
| **Preprocess Slot (Feature Store)** | [`templates/preprocessing/vertex_feature_store/component.py`](../../templates/preprocessing/vertex_feature_store/component.py) | **Already in catalog (bound in YAML)** | *"Instead of raw table reads, this slot syncs a zero-copy BigQuery-backed Vertex AI FeatureGroup, runs a leak-free Point-in-Time `AS OF` join, and stamps SHA-256 schema lineage onto every dataset split."* |
| **Train Slot (KNN)** | [`templates/training/knn_sklearn/component.py`](../../templates/training/knn_sklearn/component.py) | **New catalog slot** | *"Implements the standard `train` slot contract using Scikit-Learn's `KNeighborsClassifier` wrapped with `StandardScaler` + `OneHotEncoder` inside `model.joblib` so feature scaling is baked into serving with zero skew."* |
| **Evaluate Slot** | [`templates/evaluation/champion_challenger/component.py`](../../templates/evaluation/champion_challenger/component.py) | **0 changes** | *"Evaluates the KNN model on the exact same holdout split, computes 21-point ROC/PR curves and confusion matrices, and propagates Feature Store lineage downstream."* |
| **Serve Slot & Container** | [`templates/serving/vertex_online_endpoint/component.py`](../../templates/serving/vertex_online_endpoint/component.py) & [`templates/images/serving/`](../../templates/images/serving/Dockerfile) | **0 changes** | *"Deploys `model.joblib` to a dedicated endpoint, populates the Vertex AI Model Registry **Evaluations** tab, and writes `model_card.json` to GCS."* |
| **Monitor & CT Plane** | [`templates/monitoring/vertex_drift_monitor/component.py`](../../templates/monitoring/vertex_drift_monitor/component.py) + Cloud Run CT Service | **0 changes** | *"Provisions a dedicated `ModelMonitor` (`shipment-delay-knn-monitor`) wired into our existing Pub/Sub + Cloud Run continuous retraining loop."* |
| **Model Instance** | [`models/shipment_delay_knn/`](../../models/shipment_delay_knn/config/pipeline_config.yml) | **YAML config only** | *"Contains zero `.py` files—only `pipeline_config.yml`, `config.yml`, and `state/dev.yml`."* |

```mermaid
flowchart LR
    subgraph NewSlot["Catalog Slots Bound in pipeline_config.yml"]
        FS["preprocess:<br/>templates/preprocessing/vertex_feature_store/<br/>(Zero-Copy FeatureGroup + AS OF Join)"]
        KNN["train:<br/>templates/training/knn_sklearn/<br/>(StandardScaler + KNeighborsClassifier)"]
    end

    subgraph Unchanged["100% Unchanged Pipeline, Governance & CT Plane"]
        Pipe["templates/pipelines/e2e_ct_pipeline/pipeline.py<br/>(0 Code Changes)"]
        Eval["evaluate: champion_challenger<br/>(ROC/PR Curves + Lineage)"]
        Serve["serve: vertex_online_endpoint<br/>(Evaluations Tab + model_card.json)"]
        Mon["monitor: vertex_drift_monitor<br/>(Drift CT -> Pub/Sub -> Cloud Run)"]
    end

    FS --> Pipe
    KNN --> Pipe
    Pipe --> Eval --> Serve --> Mon
```

---

## 2. Live Demo Flow at a Glance

```bash
# 0. (Optional pre-demo reset) Remove local model config only (cloud resources stay intact)
uv run mdk rm shipment_delay_knn --yes

# 1. Inspect available models & slot bindings
uv run mdk list

# 2. Clone a ready-to-run model scaffold from shipment_delay_demo
uv run mdk init shipment_delay_knn --from shipment_delay_demo

# 3. Bind `preprocess` -> vertex_feature_store and `train` -> knn_sklearn in:
#      models/shipment_delay_knn/config/pipeline_config.yml
#    and set KNN hyperparameters + `register_feature_group_on_run: true` in:
#      models/shipment_delay_knn/config/config.yml

# 4. Verify slot contracts & Feature Store config offline (~3 seconds, $0 cloud cost)
uv run mdk list
uv run mdk validate --model shipment_delay_knn

# 5. Build container images, sync FeatureGroup, train KNN, evaluate & deploy on Vertex AI
uv run mdk run shipment_delay_knn --env dev --wait

# 6. Send live test predictions to the new KNN Vertex AI Endpoint
uv run python scripts/predict_endpoint.py --endpoint-name shipment-delay-knn-endpoint
```

> [!IMPORTANT]
> Do **not** pass `--skip-image-build` on your first `mdk run` after adding `knn_sklearn` or `shipment_delay_knn`. `templates/images/standard/Dockerfile` copies `templates/` and `models/` into the container image at build time, so Cloud Build must package the new slot and model YAML into Artifact Registry.

---

## 3. Step-by-Step Deployment & Client Talk Track

### Step 0: (Optional) Reset Local Config Before a Live Demo

If `models/shipment_delay_knn/` already exists in your repo and you want to demonstrate onboarding it live from scratch:

```bash
uv run mdk rm shipment_delay_knn --yes
```

> **What to tell the client:**  
> *"Notice `mdk rm` only cleans up the local YAML folder `models/shipment_delay_knn/`. It never touches our shared `templates/` catalog or any running Vertex AI endpoints in Google Cloud."*

---

### Step 1: Show the Pluggable Feature Store & KNN Slots in `templates/`

1. Open [`templates/preprocessing/vertex_feature_store/component.py`](../../templates/preprocessing/vertex_feature_store/component.py):
   - Syncs a zero-copy Vertex AI `FeatureGroup` (`get_or_create_feature_group`) over BigQuery.
   - Executes a Point-in-Time (`AS OF`) BigQuery query (`fetch_point_in_time_training_df`) so each observation only joins features with `f.dispatch_timestamp <= e.dispatch_timestamp`.
   - Stamps `feature_group_id`, `source_bq_uri`, `feature_contract_sha256`, `point_in_time_correct`, and `row_count` onto `train_dataset`, `val_dataset`, and `test_dataset`.
2. Open [`templates/training/knn_sklearn/component.py`](../../templates/training/knn_sklearn/component.py):
   - Implements the exact same 7-parameter `train` slot contract (`gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `train_dataset`, `val_dataset`, `trained_model`, `train_metrics`).
   - Wraps `StandardScaler` + `OneHotEncoder` + `KNeighborsClassifier` inside a single `model.joblib` pipeline and automatically filters out non-KNN hyperparameters inherited from cloned configs.

> **What to tell the client:**  
> *"Because K-Nearest Neighbors is distance-based, feature scaling (`StandardScaler`) is critical. By bundling the `ColumnTransformer` and `KNeighborsClassifier` inside one `Pipeline` artifact (`model.joblib`), our online serving container applies the exact same scaling statistics learned on the training split—eliminating training-serving skew without touching a single line of serving code."*

---

### Step 2: Clone from `shipment_delay_demo` with `mdk init --from`

Run:

```bash
uv run mdk init shipment_delay_knn --from shipment_delay_demo
```

Expected output:

```text
✓ Initialized 'shipment_delay_knn' from 'shipment_delay_demo' at models/shipment_delay_knn/
    Pipeline key                 shipment_delay_e2e -> shipment_delay_knn_e2e
    Vertex AI Model Registry     shipment-delay-predictor -> shipment-delay-knn-predictor
    Vertex AI Endpoint           shipment-delay-endpoint -> shipment-delay-knn-endpoint
    Model Monitor                shipment-delay-monitor -> shipment-delay-knn-monitor
    Model Monitoring job         shipment-delay-drift-job -> shipment-delay-knn-drift-job
    Vertex AI Feature Group      shipment_delay_demo_fg -> shipment_delay_knn_fg
    Feature Online Store         shipment_delay_demo_online -> shipment_delay_knn_online
    Feature View                 shipment_delay_demo_view -> shipment_delay_knn_view
    Vertex AI Experiment (dev)   shipment-delay-demo-dev -> shipment-delay-knn-dev
    GCP state bindings           inherited from models/shipment_delay_demo/state/ (dev)
```

> **What to tell the client:**  
> *"With one CLI command, MDK clones the model scaffold and automatically re-roots every collision-prone cloud identifier—including the Vertex AI Model Registry name, Endpoint, Model Monitor, Experiment, and Feature Store `FeatureGroup` (`shipment_delay_knn_fg`)—while inheriting our shared dev environment bindings (`state/dev.yml`)."*

---

### Step 3: Bind Feature Store & KNN in YAML

#### 1. [`models/shipment_delay_knn/config/pipeline_config.yml`](../../models/shipment_delay_knn/config/pipeline_config.yml)

Swap `preprocess` to `vertex_feature_store` and `train` to `knn_sklearn`:

```diff
 components:
   preprocess:
     function: preprocess
-    module_path: templates/preprocessing/bq_tabular/component.py
+    module_path: templates/preprocessing/vertex_feature_store/component.py
     image_artifact: standard:latest
     cpu: "2"
     mem: 8G
 
   train:
     function: train
-    module_path: templates/training/xgboost_sklearn/component.py
+    module_path: templates/training/knn_sklearn/component.py
     image_artifact: standard:latest
     cpu: "4"
     mem: 16G
```

#### 2. [`models/shipment_delay_knn/config/config.yml`](../../models/shipment_delay_knn/config/config.yml)

Enable auto-registration of the new `FeatureGroup` on pipeline run (`register_feature_group_on_run: true`) and set KNN hyperparameters:

```yaml
feature_store:
  enabled: true
  feature_group_id: shipment_delay_knn_fg
  source_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_train"
  entity_id_columns:
    - shipment_id
  feature_timestamp_column: dispatch_timestamp
  point_in_time_join: true
  register_feature_group_on_run: true
  enable_online_store: false
  online_store_name: shipment_delay_knn_online
  feature_view_id: shipment_delay_knn_view

training:
  model_filename: model.joblib
  cron_schedule: "0 4 * * 0"
  hyperparameters:
    n_neighbors: 15
    weights: distance
    metric: minkowski
    p: 2
```

> **What to tell the client:**  
> *"We didn't touch `e2e_ct_pipeline/pipeline.py` or Terraform. By setting `register_feature_group_on_run: true`, the `vertex_feature_store` slot will idempotently register `shipment_delay_knn_fg` and its 7 features directly over our BigQuery table during the pipeline run—with zero data duplication."*  
> *(Note: If you also want Terraform to manage `shipment_delay_knn_fg` explicitly, ensure `datalineage.googleapis.com` and `dataplex.googleapis.com` were applied via `mdk infra up` first.)*

---

### Step 4: Validate Slot Contracts & Compile KFP Spec Offline

```bash
uv run mdk list
uv run mdk validate --model shipment_delay_knn
```

Expected output:

```text
✓ Validated model 'shipment_delay_knn' | pipelines=['shipment_delay_knn_e2e'] | slots=['preprocess', 'train', 'evaluate', 'serve', 'monitor']
```

> **What to tell the client:**  
> *"Before spending a single dollar on cloud compute, `mdk validate` verifies via static AST inspection that both `vertex_feature_store` and `knn_sklearn` satisfy `e2e_ct_pipeline`'s `SLOT_CONTRACTS`, checks that `models/shipment_delay_knn/` contains zero Python code, and compiles the full Kubeflow Pipelines v2 IR locally in ~3 seconds."*

---

### Step 5: Deploy & Run End-to-End on Vertex AI

```bash
# Ensure BigQuery has training & baseline tables seeded (skip if already seeded)
uv run python scripts/seed_data.py --model shipment_delay_knn --env dev --rows 6000

# Build images via Cloud Build, sync FeatureGroup, run Point-in-Time join, train KNN,
# evaluate against @champion, deploy to Vertex AI Endpoint, and attach Drift Monitor
uv run mdk run shipment_delay_knn --env dev --wait
```

Test live online predictions against the deployed KNN endpoint:

```bash
uv run python scripts/predict_endpoint.py --endpoint-name shipment-delay-knn-endpoint
```

> **What to tell the client:**  
> *"One command (`mdk run`) builds the pinned container images, registers `shipment_delay_knn_fg` in Vertex AI Feature Store, extracts Point-in-Time training/validation/test splits, trains our scaled KNN classifier, promotes it to `@champion` on `shipment-delay-knn-endpoint`, imports rich ROC/PR & confusion matrix metrics into the Registry Evaluations tab, writes `model_card.json` to GCS, and wires 6-hourly drift monitoring into our Cloud Run continuous retraining service."*

---

### Step 6: Walk the Client Through the 4 GCP Console Screens

Once `mdk run shipment_delay_knn --env dev --wait` completes, show these 4 screens in the Google Cloud Console (`fedex-mlops`, `us-central1`):

1. **Vertex AI → Feature Store → Feature Groups → `shipment_delay_knn_fg`**  
   Show that all 7 features (`distance_miles`, `package_weight_lbs`, `weather_severity_index`, `hub_utilization_pct`, `carrier_tier`, `origin_region`, `destination_region`) are registered directly over `bq://fedex-mlops.ml_dataset.shipment_delays_train` with zero copied storage.
2. **Vertex AI → Pipelines → `shipment_delay_knn_e2e` Run Graph**  
   Click the **`preprocess`** step and inspect the `train_dataset` artifact's **Custom Properties**:
   - `feature_group_id`: `shipment_delay_knn_fg`
   - `source_bq_uri`: `bq://fedex-mlops.ml_dataset.shipment_delays_train`
   - `feature_contract_sha256`: deterministic 64-char SHA-256 schema digest
   - `point_in_time_correct`: `true`
   Click **View Lineage** to show the full graph from BigQuery → `Dataset` → `trained_model` → `scalar_metrics` → `registered_model` → `Endpoint`.
3. **Vertex AI → Model Registry → `shipment-delay-knn-predictor` → Version 1 (`@champion`) → `Evaluations` Tab**  
   Show the native Vertex AI evaluation charts (`auRoc`, `auPrc`, `logLoss`, 21-threshold Precision-Recall / ROC curves, and Confusion Matrix) populated automatically by `import_model_evaluation_to_vertex()`.
4. **Cloud Storage → Model Artifact Directory → `model_card.json`**  
   Open `model_card.json` stored next to `model.joblib` to show the JSON audit record linking the Vertex AI model version, `@champion` alias, `pipeline_job_id`, Git commit/branch, `feature_contract_sha256`, and holdout evaluation metrics.

---

### Step 7: (Optional) Trigger Closed-Loop Drift & Automated KNN Retraining

```bash
uv run python scripts/simulate_drift.py --model shipment_delay_knn --env dev --rows 500 --online-requests 100
```

> **What to tell the client:**  
> *"When production traffic drifts, Vertex AI Model Monitoring v2 detects the shift on `shipment-delay-knn-monitor`, fires an alert through Cloud Monitoring → Pub/Sub → Cloud Run (`mdk-ct-submission-dev`), and automatically launches a fresh `shipment_delay_knn_e2e` Point-in-Time retraining run—retraining and promoting a new KNN `@champion` with zero human intervention."*

---

## 4. Resetting Between Presentations

```bash
# Remove local models/shipment_delay_knn/ folder only (keeps cloud resources intact)
uv run mdk rm shipment_delay_knn --yes

# Or restore committed files from git
git restore models/shipment_delay_knn
```
