# Client Demo Guide: Onboarding a New Random Forest Model (Zero Pipeline or CT Changes)

This runbook walks through a live client demonstration showing how an ML team adds a **brand-new Random Forest model (`shipment_delay_rf`)** to the framework **without modifying the Kubeflow pipeline, preprocessing, evaluation gate, serving container, drift monitor, or Continuous Training (CT) infrastructure**.

---

## 1. Key Demo Takeaway: What Changes vs. What Stays 100% Untouched

| Layer | Component / Path | Action Required | Why It Works Out of the Box |
| :--- | :--- | :---: | :--- |
| **Canonical KFP Pipeline** | `templates/pipelines/e2e_ct_pipeline/pipeline.py` | **0 changes** | Dynamically loads whichever 5 slot modules are bound in `pipeline_config.yml` |
| **Preprocessing Slot** | `templates/preprocessing/bq_tabular/component.py` | **0 changes** | Reuses chronological rolling-window split & missing-value audit on BigQuery |
| **Training Slot** | `templates/training/random_forest_sklearn/component.py` | **Add 1 module** | Implements the standardized `train` slot I/O contract using `RandomForestClassifier` |
| **Evaluation Slot** | `templates/evaluation/champion_challenger/component.py` | **0 changes** | Scores any `model.joblib` exposing `.predict_proba(X)[:, 1]` against `@champion` |
| **Online Serving Slot & Container** | `templates/serving/vertex_online_endpoint/` + `templates/images/serving/` | **0 changes** | `scikit-learn` is already pinned in `standard` & `tabular-serving` images |
| **Drift Monitoring Slot** | `templates/monitoring/vertex_drift_monitor/component.py` | **0 changes** | Provisions a dedicated `ModelMonitor` and writes `monitor-<ID>/retraining_config.yml` |
| **Event-Driven CT Plane** | Cloud Monitoring AlertPolicy -> Pub/Sub -> Cloud Run `mdk-ct-submission-dev` | **0 changes** | Multi-tenant by `<MONITOR_ID>`: routes alerts dynamically to each model's KFP spec in GCS |
| **Model Instance** | `models/shipment_delay_rf/config/{pipeline_config.yml,config.yml}` | **Config YAML only** | Zero `.py` files allowed inside `models/<model_name>/` (enforced by `mdk validate`) |

```mermaid
flowchart LR
    subgraph NewWork["Only New Additions for Random Forest"]
        RFSlot["templates/training/random_forest_sklearn/<br/>component.py (1 Plug-In Slot)"]
        RFYaml["models/shipment_delay_rf/config/<br/>pipeline_config.yml + config.yml<br/>(Declarative YAML Only)"]
    end

    subgraph Reused["100% Unchanged Framework & Live GCP CT Plane"]
        Pipe["templates/pipelines/e2e_ct_pipeline/pipeline.py<br/>(Strictly 1 KFP Pipeline)"]
        OtherSlots["preprocess (bq_tabular)<br/>evaluate (champion_challenger)<br/>serve (vertex_online_endpoint)<br/>monitor (vertex_drift_monitor)"]
        CT["Pub/Sub + Cloud Run ct-submission-service<br/>+ Cloud Monitoring Drift AlertPolicy"]
    end

    RFSlot --> Pipe
    RFYaml --> Pipe
    OtherSlots --> Pipe
    Pipe -->|"Registers monitor-<RF_ID>"| CT
    CT -->|"Auto-Retrains shipment_delay_rf_e2e on Drift"| Pipe
```

---

## 2. Step-by-Step Walkthrough

### Step 1: Add the Reusable Random Forest `train` Slot Module

Create `templates/training/random_forest_sklearn/component.py` implementing the exact `train` slot signature (`gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `train_dataset`, `val_dataset`, `trained_model`, `train_metrics`).

> **Note**: Do **not** add `from __future__ import annotations` in KFP `@dsl.component` files so KFP v2 can inspect typed artifact annotations (`Input[Dataset]`, `Output[Model]`, `Output[Metrics]`).

```bash
mkdir -p templates/training/random_forest_sklearn
touch templates/training/random_forest_sklearn/__init__.py

cat <<'EOF' > templates/training/random_forest_sklearn/component.py
"""Composable `train` slot module: zero-skew `ColumnTransformer + RandomForestClassifier` Scikit-Learn Pipeline."""

import logging
import pathlib

import joblib
import pandas as pd
from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import mdk.config
import mdk.util.framework

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "train")
)
def train(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    train_dataset: Input[Dataset],
    val_dataset: Input[Dataset],
    trained_model: Output[Model],
    train_metrics: Output[Metrics],
):
    """Fits preprocessing transformers and RandomForestClassifier strictly on `train_dataset`."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )

    prep_cfg = general_cfg["preprocessing"]
    train_cfg = general_cfg.get("training", {})

    target_col = prep_cfg["target_column"]
    numeric_cols = list(prep_cfg["numeric_features"])
    categorical_cols = list(prep_cfg["categorical_features"])
    feature_cols = numeric_cols + categorical_cols

    train_df = pd.read_parquet(train_dataset.path)
    val_df = pd.read_parquet(val_dataset.path)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(int)
    X_val = val_df[feature_cols]
    y_val = val_df[target_col].astype(int)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    hyperparams = {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 4,
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "n_jobs": -1,
        "random_state": 42,
    }
    hyperparams.update(train_cfg.get("hyperparameters", {}))

    model_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("estimator", RandomForestClassifier(**hyperparams)),
        ]
    )

    # Fit strictly on chronological train split (zero validation/test leakage)
    model_pipeline.fit(X_train, y_train)

    train_probs = model_pipeline.predict_proba(X_train)[:, 1]
    val_probs = model_pipeline.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)

    metrics = {
        "train_roc_auc": float(roc_auc_score(y_train, train_probs)),
        "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
        "val_f1": float(f1_score(y_val, val_preds, zero_division=0)),
        "val_precision": float(precision_score(y_val, val_preds, zero_division=0)),
        "val_recall": float(recall_score(y_val, val_preds, zero_division=0)),
    }
    for name, value in metrics.items():
        train_metrics.log_metric(name, round(value, 6))

    model_filename = train_cfg.get("model_filename", "model.joblib")
    out_dir = pathlib.Path(trained_model.path)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_file = out_dir / model_filename
    joblib.dump(model_pipeline, artifact_file)

    logger.info(
        "Saved unified preprocessing+RandomForest pipeline to %s | val_roc_auc=%.4f",
        artifact_file,
        metrics["val_roc_auc"],
    )
EOF
```

---

### Step 2: Scaffold & Configure the New Model Instance (YAML Only)

Run `mdk init` to create the config-only directory structure under `models/shipment_delay_rf/`:

```bash
uv run mdk init shipment_delay_rf
```

1. **Bind `train` to `random_forest_sklearn` in `models/shipment_delay_rf/config/pipeline_config.yml`** (keeping `e2e_ct_pipeline` and the other 4 slots identical):

```bash
cat <<'EOF' > models/shipment_delay_rf/config/pipeline_config.yml
lite: true

images:
  standard:
    artifact: standard:latest
    build_config_dir: templates/images/standard
  serving:
    artifact: tabular-serving:latest
    build_config_dir: templates/images/serving

pipelines:
  shipment_delay_rf_e2e:
    description: End-to-end Logistics Shipment Delay Random Forest training, Champion/Challenger gate, serving & drift CT
    function: pipeline
    module_path: templates/pipelines/e2e_ct_pipeline/pipeline.py

components:
  preprocess:
    function: preprocess
    module_path: templates/preprocessing/bq_tabular/component.py
    image_artifact: standard:latest
    cpu: "2"
    mem: 8G

  train:
    function: train
    module_path: templates/training/random_forest_sklearn/component.py
    image_artifact: standard:latest
    cpu: "4"
    mem: 16G

  evaluate:
    function: evaluate
    module_path: templates/evaluation/champion_challenger/component.py
    image_artifact: standard:latest
    cpu: "2"
    mem: 8G

  serve:
    function: serve
    module_path: templates/serving/vertex_online_endpoint/component.py
    image_artifact: standard:latest
    cpu: "2"
    mem: 4G

  monitor:
    function: monitor
    module_path: templates/monitoring/vertex_drift_monitor/component.py
    image_artifact: standard:latest
    cpu: "2"
    mem: 4G
EOF
```

2. **Configure Random Forest hyperparameters, Registry/Endpoint names, and Continuous Training in `models/shipment_delay_rf/config/config.yml`**:

```bash
cat <<'EOF' > models/shipment_delay_rf/config/config.yml
general:
  model_name: shipment-delay-rf-predictor
  model_inference_reference: champion

preprocessing:
  source_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_train"
  baseline_bq_table: "{project_id}.{bq_dataset_id}.shipment_delays_baseline"
  timestamp_column: dispatch_timestamp
  id_columns:
    - shipment_id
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

training:
  model_filename: model.joblib
  cron_schedule: "0 3 * * 0"
  hyperparameters:
    n_estimators: 250
    max_depth: 10
    min_samples_split: 4
    min_samples_leaf: 2
    max_features: sqrt
    class_weight: balanced_subsample
    random_state: 42

evaluation:
  primary_metric: roc_auc
  higher_is_better: true
  min_threshold: 0.72
  min_improvement_delta: 0.002

model_registry:
  serving_container_image_uri: tabular-serving:latest
  serving_container_ports:
    - 8080
  model_version_aliases:
    - champion
  model_version_description: "Logistics Shipment Delay Random Forest + Scikit-Learn Pipeline"
  model_labels:
    domain: logistics
    framework: random-forest-sklearn

deployment:
  endpoint_name: shipment-delay-rf-endpoint
  machine_type: n1-standard-2
  min_replica_count: 1
  max_replica_count: 1
  is_primary_deployment: true

model_monitoring:
  model_monitor_display_name: shipment-delay-rf-monitor
  model_monitor_job_display_name: shipment-delay-rf-drift-job
  cron_schedule: "0 */6 * * *"
  window: "24h"
  use_prediction_output_drift: false
  feature_fields_schema_map:
    distance_miles: float
    package_weight_lbs: float
    weather_severity_index: float
    hub_utilization_pct: float
    carrier_tier: categorical
    origin_region: categorical
    destination_region: categorical
  feature_drift:
    numeric_metric_type: jensen_shannon_divergence
    categorical_metric_type: l_infinity
    default_numeric_alert_threshold: 0.15
    default_categorical_alert_threshold: 0.15
    feature_alert_thresholds:
      weather_severity_index: 0.12
      hub_utilization_pct: 0.12
  retraining:
    set_up_retraining: true
    training_pipeline_name: shipment_delay_rf_e2e

additional_pipeline_labels:
  shipment_delay_rf_e2e:
    domain: logistics
    algorithm: random-forest
    ct_enabled: "true"
EOF
```

---

### Step 3: Reuse the Existing GCP & Continuous Training Infrastructure

Because Artifact Registry, GCS, BigQuery, Pub/Sub (`mdk-ct-triggers-dev`), Cloud Monitoring AlertPolicy, and Cloud Run (`mdk-ct-submission-dev`) are **already provisioned and multi-tenant**, you can bind `shipment_delay_rf` to the live environment in 1 second:

```bash
# Fast option (reuses existing Terraform outputs and sets a dedicated Vertex Experiment):
sed 's/shipment-delay-demo-dev/shipment-delay-rf-dev/' \
  models/shipment_delay_demo/state/dev.yml > models/shipment_delay_rf/state/dev.yml

# Or run idempotent Terraform output export:
# uv run mdk infra up --model shipment_delay_rf --env dev --project fedex-mlops --region us-central1
```

---

### Step 4: Validate Slot Contracts & Single-Pipeline Compilation Offline

Before touching Google Cloud, prove to the client that:
1. Both models (`shipment_delay_demo` and `shipment_delay_rf`) share the **single** `templates/pipelines/e2e_ct_pipeline/pipeline.py`.
2. `models/shipment_delay_rf/` contains **zero Python files**.
3. The new `random_forest_sklearn` module satisfies the `train` slot contract and compiles cleanly into isolated `models/shipment_delay_rf/.build/pipelines/shipment_delay_rf_e2e.yml`.

```bash
uv run mdk list
uv run mdk validate --model shipment_delay_rf
```

Expected output:

```text
✓ Validated model 'shipment_delay_rf' | pipelines=['shipment_delay_rf_e2e'] | slots=['preprocess', 'train', 'evaluate', 'serve', 'monitor']
```

---

### Step 5: Train, Bless, Deploy & Register Continuous Training on Vertex AI

```bash
# (Optional if BigQuery baseline tables are not already seeded)
uv run python scripts/seed_data.py --model shipment_delay_rf --env dev --rows 6000

# Build updated `standard` image via Cloud Build (@sha256 pinned), upload KFP spec,
# create weekly PipelineJobSchedule cron, and run initial training -> serving -> monitoring setup
uv run mdk run shipment_delay_rf --env dev --wait

# Verify live online predictions against the newly deployed Random Forest endpoint
uv run python scripts/predict_endpoint.py --endpoint-name shipment-delay-rf-endpoint
```

What happens automatically during this single command:
1. **Cloud Build** packages `random_forest_sklearn` into `standard` (`@sha256` pinned) while reusing `tabular-serving`.
2. **Vertex AI Pipelines** runs `preprocess -> train (RandomForestClassifier) -> evaluate -> serve -> monitor` using `e2e_ct_pipeline/pipeline.py`.
3. **Champion Governance & Online Serving**: Registers `shipment-delay-rf-predictor` version `1` (`@champion`) and deploys it to `shipment-delay-rf-endpoint`.
4. **Dual-Trigger Continuous Training Registration**:
   - Creates weekly `PipelineJobSchedule` (`0 3 * * 0`).
   - Creates `shipment-delay-rf-monitor` (`<RF_MONITOR_ID>`) + 6-hourly drift schedule (`0 */6 * * *`) and uploads `gs://fedex-mlops-dev-mdk-data/retraining-configs/monitor-<RF_MONITOR_ID>/retraining_config.yml` pointing to `gs://fedex-mlops-dev-mdk-data/pipelines/shipment_delay_rf/shipment_delay_rf_e2e.yml`.

---

### Step 6: Trigger Closed-Loop Drift & Automated Random Forest Retraining

Inject winter-storm drift against the newly deployed Random Forest endpoint and monitor:

```bash
uv run python scripts/simulate_drift.py --model shipment_delay_rf --env dev --rows 500 --online-requests 100
```

Without changing a single line of infrastructure or webhook code:
1. Vertex AI Model Monitoring v2 detects feature drift (`weather_severity_index`, `hub_utilization_pct`, `carrier_tier`) on `shipment-delay-rf-monitor` (`<RF_MONITOR_ID>`).
2. The existing **Cloud Monitoring Log AlertPolicy** publishes the incident to `mdk-ct-triggers-dev` -> OIDC Push -> **`mdk-ct-submission-dev`**.
3. `mdk-ct-submission-dev` extracts `<RF_MONITOR_ID>`, reads `retraining-configs/monitor-<RF_MONITOR_ID>/retraining_config.yml` from GCS, and submits a fresh **`shipment_delay_rf_e2e` Vertex AI `PipelineJob`** (`pipeline_trigger_source="drift_alert"`, `enable_caching=False`).
4. Retrained Random Forest **Challenger v2** beats stale Random Forest **Champion v1** on the winter-storm chronological holdout split, promotes to `@champion` at `100%` traffic on `shipment-delay-rf-endpoint`, and undeploys the stale `0%`-traffic replica:

| Stage | Model Candidate | Holdout `ROC-AUC` | Holdout `F1` | Outcome |
| :--- | :--- | :---: | :---: | :---: |
| **Run #1 (Baseline)** | Random Forest Challenger v1 | `~0.8656` (val) | `~0.6869` | Promoted to `@champion` v1 |
| **Run #2 (Post-Storm Drift)** | Stale Random Forest Champion v1 | `0.3201` | — | Superseded & Undeployed |
| **Run #2 (Post-Storm Drift)** | Retrained Random Forest Challenger v2 | **`0.9201` (`+0.6000`)** | **`0.8519`** | **BLESSED -> `@champion` v2 (`100%` Traffic)** |

---

## 3. Bonus 60-Second Demo Variant: Direct XGBoost vs. Random Forest Bake-Off

Want to show an **in-place algorithm swap** against the *existing* live `shipment-delay-predictor` (`@champion`) instead of creating a second endpoint?

Change **one line** in `models/shipment_delay_demo/config/pipeline_config.yml` (and optionally adjust `training.hyperparameters` in `models/shipment_delay_demo/config/config.yml`):

```yaml
# models/shipment_delay_demo/config/pipeline_config.yml
components:
  train:
    function: train
    module_path: templates/training/random_forest_sklearn/component.py  # <-- swapped from xgboost_sklearn
    image_artifact: standard:latest
    cpu: "4"
    mem: 16G
```

Then run:

```bash
uv run mdk run shipment_delay_demo --env dev --wait
```

The `evaluate` slot (`champion_challenger`) automatically loads the reigning **XGBoost `@champion`** from Vertex AI Model Registry, scores both XGBoost and the newly trained **Random Forest Challenger** on the exact same chronological test split, and only promotes Random Forest to `shipment-delay-endpoint` (`dsl.If(is_blessed == True)`) if its `ROC-AUC` exceeds the reigning `@champion` by `min_improvement_delta` (`0.002`)!

---

## 4. Resetting Local Demo Files Between Presentations

If you ran Steps 1–4 live during a workshop and want to reset the local repository back to the single-model baseline afterward:

```bash
rm -rf templates/training/random_forest_sklearn models/shipment_delay_rf
git checkout -- models/shipment_delay_demo/config/pipeline_config.yml
```
