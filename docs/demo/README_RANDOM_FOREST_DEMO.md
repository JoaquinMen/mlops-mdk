# Client Demo Guide: Onboarding a New Random Forest Model (Zero Pipeline or CT Changes)

This runbook walks through a live client demonstration showing how an ML team adds a **brand-new Random Forest model (`shipment_delay_rf`)** to the framework **without modifying the Kubeflow pipeline, preprocessing, evaluation gate, serving container, drift monitor, or Continuous Training (CT) infrastructure**.

---

## 1. Key Demo Takeaway: What Changes vs. What Stays 100% Untouched

| Layer | Component / Path | Action Required | Why It Works Out of the Box |
| :--- | :--- | :---: | :--- |
| **Canonical KFP Pipeline** | `templates/pipelines/e2e_ct_pipeline/pipeline.py` | **0 changes** | Dynamically loads whichever 5 slot modules are bound in `pipeline_config.yml` |
| **Preprocessing Slot** | `templates/preprocessing/bq_tabular/component.py` | **0 changes** | Reuses chronological rolling-window split & missing-value audit on BigQuery |
| **Training Slot** | `templates/training/random_forest_sklearn/component.py` | **Already in the catalog** | Implements the standardized `train` slot I/O contract using `RandomForestClassifier` and ignores unsupported (e.g. XGBoost-only) hyperparameters |
| **Evaluation Slot** | `templates/evaluation/champion_challenger/component.py` | **0 changes** | Scores any `model.joblib` exposing `.predict_proba(X)[:, 1]` against `@champion` |
| **Online Serving Slot & Container** | `templates/serving/vertex_online_endpoint/` + `templates/images/serving/` | **0 changes** | `scikit-learn` is already pinned in `standard` & `tabular-serving` images |
| **Drift Monitoring Slot** | `templates/monitoring/vertex_drift_monitor/component.py` | **0 changes** | Provisions a dedicated `ModelMonitor` and writes `monitor-<ID>/retraining_config.yml` |
| **Event-Driven CT Plane** | Cloud Monitoring AlertPolicy -> Pub/Sub -> Cloud Run `mdk-ct-submission-dev` | **0 changes** | Multi-tenant by `<MONITOR_ID>`: routes alerts dynamically to each model's KFP spec in GCS |
| **Model Instance** | `models/shipment_delay_rf/` (`config/{pipeline_config.yml,config.yml}` + `state/dev.yml`) | **`mdk init --from` + 1-line edit** | Cloned from `shipment_delay_demo` with unique resource names; zero `.py` files allowed inside `models/<model_name>/` (enforced by `mdk validate`) |

```mermaid
flowchart LR
    subgraph NewWork["Only New Work for Random Forest"]
        RFSlot["templates/training/random_forest_sklearn/<br/>component.py (Catalog Slot)"]
        RFYaml["models/shipment_delay_rf/<br/>mdk init --from shipment_delay_demo<br/>+ 1-line train slot swap"]
    end

    subgraph Reused["100% Unchanged Framework & Live GCP CT Plane"]
        Pipe["templates/pipelines/e2e_ct_pipeline/pipeline.py<br/>(Shared Pipeline Template)"]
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

## 2. Live Demo Flow at a Glance

```bash
# 0. Before the client joins: reset the demo model (local files only; cloud resources are kept)
uv run mdk rm shipment_delay_rf --yes

# 1. Starting point: only the XGBoost model is configured
uv run mdk list

# 2. Clone a ready-to-run model from the XGBoost one (configs + GCP state, unique resource names)
uv run mdk init shipment_delay_rf --from shipment_delay_demo

# 3. Swap the train slot in models/shipment_delay_rf/config/pipeline_config.yml (1 line):
#      templates/training/xgboost_sklearn/component.py -> templates/training/random_forest_sklearn/component.py

# 4. Prove the slot contract offline (zero cloud cost)
uv run mdk list
uv run mdk validate --model shipment_delay_rf

# 5. Build images, train, evaluate, and (if blessed) deploy + register CT on Vertex AI
uv run mdk run shipment_delay_rf --env dev
```

> [!IMPORTANT]
> Do **not** pass `--skip-image-build` in step 5. The `standard` image bakes `templates/` and `models/` in at build time, and the compiled pipeline reads `models/shipment_delay_rf/config/*.yml` from inside the container. Skipping the build would run whatever configuration was baked into the previous image (or fail if the model did not exist when that image was built).

---

## 3. Step-by-Step Walkthrough

### Step 0: Reset the Demo Model Before Presenting

`mdk rm` deletes only `models/shipment_delay_rf/` (`config/`, `state/`, compiled `.build/`). The Random Forest slot stays in `templates/`, `shipment_delay_demo` is untouched, and **no Google Cloud resource is deleted**:

```text
$ uv run mdk rm shipment_delay_rf --yes
✓ Removed config-only model 'shipment_delay_rf' (models/shipment_delay_rf/).
  Shared templates/ modules and other models are untouched.
  Note: Google Cloud resources from previous `mdk run` executions were NOT deleted:
    • Vertex AI Model Registry model 'shipment-delay-rf-predictor'
    • Vertex AI Endpoint 'shipment-delay-rf-endpoint'
    • Vertex AI Model Monitor 'shipment-delay-rf-monitor'
    • Vertex AI PipelineJobSchedules and Model Monitoring schedules for this model
```

Without `--yes`, `mdk rm` asks for confirmation (and refuses to run in non-interactive shells).

### Step 1: Show the Reusable Random Forest `train` Slot in the Catalog

[`templates/training/random_forest_sklearn/component.py`](../../templates/training/random_forest_sklearn/component.py) implements the exact same `train` slot signature as XGBoost (`gcp_config_filename`, `pipeline_config_filename`, `general_config_filename`, `train_dataset`, `val_dataset`, `trained_model`, `train_metrics`) and bundles preprocessing + estimator into a single zero-skew `model.joblib`:

```python
model_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),  # SimpleImputer + StandardScaler / OneHotEncoder, fit on train only
        ("estimator", RandomForestClassifier(**hyperparams)),
    ]
)
```

> **Note**: Do **not** add `from __future__ import annotations` in KFP `@dsl.component` files so KFP v2 can inspect typed artifact annotations (`Input[Dataset]`, `Output[Model]`, `Output[Metrics]`).

### Step 2: Clone a Ready-to-Run Model from the XGBoost Instance

```text
$ uv run mdk init shipment_delay_rf --from shipment_delay_demo
✓ Initialized 'shipment_delay_rf' from 'shipment_delay_demo' at models/shipment_delay_rf/
    Pipeline key                 shipment_delay_e2e -> shipment_delay_rf_e2e
    Vertex AI Model Registry     shipment-delay-predictor -> shipment-delay-rf-predictor
    Vertex AI Endpoint           shipment-delay-endpoint -> shipment-delay-rf-endpoint
    Model Monitor                shipment-delay-monitor -> shipment-delay-rf-monitor
    Model Monitoring job         shipment-delay-drift-job -> shipment-delay-rf-drift-job
    Vertex AI Experiment (dev)   shipment-delay-demo-dev -> shipment-delay-rf-dev
    GCP state bindings           inherited from models/shipment_delay_demo/state/ (dev)
Next: swap slot templates in models/shipment_delay_rf/config/pipeline_config.yml, then run `mdk validate --model shipment_delay_rf`.
```

The data source, features, evaluation gate, serving, and drift-monitoring settings are inherited verbatim (with the original YAML layout preserved). Only identifiers that must not collide are renamed; the drift-retraining target (`training_pipeline_name`) and pipeline labels follow the new pipeline key automatically, and the shared single-project GCP bindings in `state/dev.yml` are reused, so no `mdk infra up` is needed.

### Step 3: Swap the Training Slot (1 Line)

```yaml
# models/shipment_delay_rf/config/pipeline_config.yml
components:
  train:
    function: train
    module_path: templates/training/random_forest_sklearn/component.py  # <-- was xgboost_sklearn
    image_artifact: standard:latest
    cpu: "4"
    mem: 16G
```

Optional polish in `models/shipment_delay_rf/config/config.yml`:
- Set `model_registry.model_labels.framework: random-forest-sklearn` and update `model_version_description`.
- Tune Random Forest hyperparameters (for example `n_estimators: 250`, `max_depth: 10`, `max_features: sqrt`). XGBoost-only keys inherited from the source (`learning_rate`, `subsample`, `colsample_bytree`) are ignored automatically, with a warning in the training logs.

### Step 4: Validate Slot Contracts & Single-Pipeline Compilation Offline

Before touching Google Cloud, prove to the client that:
1. Both models (`shipment_delay_demo` and `shipment_delay_rf`) share the **single** `templates/pipelines/e2e_ct_pipeline/pipeline.py`.
2. `models/shipment_delay_rf/` contains **zero Python files**.
3. The `random_forest_sklearn` module satisfies the `train` slot contract and compiles cleanly into isolated `models/shipment_delay_rf/.build/pipelines/shipment_delay_rf_e2e.yml`.

```bash
uv run mdk list
uv run mdk validate --model shipment_delay_rf
```

Expected output:

```text
✓ Validated model 'shipment_delay_rf' | pipelines=['shipment_delay_rf_e2e'] | slots=['preprocess', 'train', 'evaluate', 'serve', 'monitor']
```

### Step 5: Train, Evaluate, Deploy & Register Continuous Training on Vertex AI

```bash
# (Optional if BigQuery baseline tables are not already seeded)
uv run python scripts/seed_data.py --model shipment_delay_rf --env dev --rows 6000

# Build `standard` + `tabular-serving` via Cloud Build (@sha256 pinned, bakes in the new model config),
# upload the KFP spec, sync the weekly PipelineJobSchedule cron, and run training -> evaluation -> serving -> monitoring
uv run mdk run shipment_delay_rf --env dev --wait

# Verify live online predictions against the Random Forest endpoint
uv run python scripts/predict_endpoint.py --endpoint-name shipment-delay-rf-endpoint
```

What happens automatically during this single command:
1. **Cloud Build** packages `random_forest_sklearn` and `models/shipment_delay_rf/` into `standard` (`@sha256` pinned) and rebuilds `tabular-serving`.
2. **Vertex AI Pipelines** runs `preprocess -> train (RandomForestClassifier) -> evaluate -> serve -> monitor` using `e2e_ct_pipeline/pipeline.py`.
3. **Champion Governance & Online Serving**: If blessed, registers a new `shipment-delay-rf-predictor` version as `@champion` and deploys it to `shipment-delay-rf-endpoint`.
4. **Dual-Trigger Continuous Training Registration**:
   - Creates or updates the weekly `PipelineJobSchedule` (cron inherited from the source config).
   - Creates `shipment-delay-rf-monitor` (`<RF_MONITOR_ID>`) + 6-hourly drift schedule (`0 */6 * * *`) and uploads `gs://fedex-mlops-dev-mdk-data/retraining-configs/monitor-<RF_MONITOR_ID>/retraining_config.yml` pointing to `gs://fedex-mlops-dev-mdk-data/pipelines/shipment_delay_rf/shipment_delay_rf_e2e.yml`.

> [!NOTE]
> **Cold start vs. Challenger run.** The `evaluate` slot looks up `shipment-delay-rf-predictor@champion`. On the very first run no champion exists, so a Challenger above `min_threshold` (`0.72`) is promoted automatically. If a previous demo already registered a Random Forest `@champion`, this run competes against it and is only deployed if its holdout `ROC-AUC` is at least `min_improvement_delta` (`0.002`) higher; otherwise the pipeline stops after `evaluate` and production traffic stays on the reigning champion.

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

## 4. Bonus 60-Second Demo Variant: Direct XGBoost vs. Random Forest Bake-Off

Want to show an **in-place algorithm swap** against the *existing* live `shipment-delay-predictor` (`@champion`) instead of creating a second endpoint?

Change **one line** in `models/shipment_delay_demo/config/pipeline_config.yml` (XGBoost-only hyperparameters such as `learning_rate` are ignored automatically by the Random Forest slot):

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

## 5. Resetting Between Presentations

```bash
# Back to the pre-demo state (removes local models/shipment_delay_rf/ only)
uv run mdk rm shipment_delay_rf --yes

# Or restore the committed shipment_delay_rf configuration from git
git restore models/shipment_delay_rf

# If you ran the bonus bake-off, restore the XGBoost slot binding
git checkout -- models/shipment_delay_demo/config/pipeline_config.yml
```

> [!WARNING]
> `mdk rm` never deletes cloud resources. The `shipment-delay-rf-endpoint` deployment, its Model Monitor, and its schedules keep running (and billing) until you undeploy or delete them in the Vertex AI console.
