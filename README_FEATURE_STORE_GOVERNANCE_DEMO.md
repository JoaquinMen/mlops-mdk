# Client Demo Guide: Observability, Model Governance & Native Vertex AI Feature Store

This runbook walks through a live demonstration showing how the **template-agnostic 5-Slot MLOps Development Kit (MDK)** delivers **End-to-End Observability & Lineage**, **BigQuery-Backed Vertex AI Feature Store**, and **Auditable Model Registry Governance**—using declarative YAML in `models/<model>/config/` and a 1-line `preprocess` slot swap.

---

## 1. Key Demo Takeaway: What Changes vs. What Stays 100% Untouched

| Layer | Component / Path | Action Required | Architectural Outcome |
| :--- | :--- | :---: | :--- |
| **Canonical KFP Pipeline** | `templates/pipelines/e2e_ct_pipeline/pipeline.py` | **0 changes** | Owns `SLOT_CONTRACTS` & `scaffold/`; dynamically wires all 5 slots |
| **Core Agnostic SDK** | `src/mdk/data/feature_store.py` & `src/mdk/model/registry/` | **Built into MDK** | Domain-agnostic `FeatureContract`, `contract_sha256()`, `AS OF` SQL, `import_model_evaluation_to_vertex()`, and `upload_model_card()` (0 demo names in `src/mdk/`) |
| **Preprocess Slot (Option A)** | `templates/preprocessing/bq_tabular/component.py` | **Default slot** | Chronological BigQuery split + automatic ML Metadata lineage stamping on `train`/`val`/`test` datasets |
| **Preprocess Slot (Option B)** | `templates/preprocessing/vertex_feature_store/component.py` | **1-line swap** | Syncs BigQuery-backed Vertex AI `FeatureGroup` + runs Point-in-Time (`AS OF`) join over BigQuery |
| **Train / Evaluate / Serve / Monitor** | `xgboost_sklearn` / `random_forest_sklearn`, `champion_challenger`, `vertex_online_endpoint`, `vertex_drift_monitor` | **0 config edits** | Propagates `feature_contract_sha256` into `scalar_metrics`, populates the Model Registry **Evaluations** tab, and writes `model_card.json` to GCS on `@champion` promotion |
| **Single-Project Terraform Lite** | `infra/terraform-lite/feature_store.tf` + `mdk infra up` | **Config-driven** | Enables `datalineage` & `dataplex` APIs; provisions `FeatureGroup` & `Feature` resources dynamically when `feature_store.enabled: true` |

```mermaid
flowchart LR
    subgraph DataPlane["1. Feature Store & Data Plane"]
        BQ[("BigQuery Table / View<br/>Zero Data Duplication")]
        FG["Vertex AI FeatureGroup<br/>+ Registered Features"]
        PIT["Point-in-Time AS OF Join<br/>+ contract_sha256()"]
        BQ ---|"Zero-Copy"| FG --> PIT
    end

    subgraph PipelinePlane["2. Observability & MLMD Lineage Plane"]
        DS["Typed KFP Datasets<br/>(train / val / test)<br/>bq:// URI + SHA-256"]
        TR["Train Slot<br/>(XGBoost / Random Forest)"]
        EV["Evaluate Slot<br/>(Champion vs Challenger)<br/>Optional @challenger Staging"]
        PIT --> DS --> TR --> EV
    end

    subgraph GovPlane["3. Governance & Serving Plane"]
        MR["Vertex AI Model Registry<br/>@champion Alias"]
        EVAL["Evaluations Tab<br/>(import_model_evaluation:<br/>auRoc, f1, precision, recall)"]
        CARD["GCS model_card.json<br/>(Git SHA + Pipeline Run +<br/>Feature Contract SHA-256)"]
        EP["Online Endpoint<br/>+ Drift Monitor v2"]
        EV -->|"is_blessed == true"| MR
        MR --> EVAL
        MR --> CARD
        MR --> EP
    end
```

---

## 2. Live Demo Flow at a Glance (5-Minute Walkthrough)

```bash
uv run mdk list
uv run mdk validate

uv run mdk infra up --model shipment_delay_demo --env dev --project fedex-mlops --region us-central1
uv run mdk run shipment_delay_demo --env dev --wait
```

---

## 3. Step-by-Step Visual Walkthrough (CLI + 4 GCP Console Screens)

### Act 1 — Declarative Contract & Zero-Copy Feature Store
1. **Show `models/shipment_delay_demo/config/config.yml`**:
   - Point out that `models/shipment_delay_demo/` contains **zero `.py` files**.
   - Highlight the declarative `feature_store:` section (`feature_group_id: shipment_delay_demo_fg`, `entity_id_columns: [shipment_id]`, `feature_timestamp_column: dispatch_timestamp`).
   - Show that `mdk init <new_model> --from shipment_delay_demo` automatically re-roots `feature_group_id`, `online_store_name`, and `feature_view_id` alongside the Model Registry, Endpoint, and Monitor names—while `src/mdk/` contains zero hardcoded model or template names.
2. **Show 1-Line Preprocess Slot Swap (`pipeline_config.yml`)**:
   ```yaml
   components:
     preprocess:
       function: preprocess
       module_path: templates/preprocessing/vertex_feature_store/component.py
       image_artifact: standard:latest
       cpu: "2"
       mem: "8G"
   ```
   - **Zero-Copy Storage**: `google_vertex_ai_feature_group` registers the existing BigQuery table/view in-place without duplicating Parquet/TFRecord storage.
   - **Point-in-Time (`AS OF`) Joins**: `build_point_in_time_sql()` joins each entity observation at `event_timestamp` with feature values where `f.timestamp <= e.timestamp` (`ROW_NUMBER() ... ORDER BY f.timestamp DESC = 1`), preventing temporal leakage.
3. **GCP Console Checkpoint #1 — Vertex AI -> Feature Store -> Feature Groups**:
   - Open `shipment_delay_demo_fg` in the GCP Console to show the registered `Feature` columns mapped directly to `bq://fedex-mlops.ml_dataset.shipment_delays_train`.

---

### Act 2 — End-to-End Observability & Artifact Lineage
1. **GCP Console Checkpoint #2 — Vertex AI -> Pipelines -> Run Graph**:
   - Click the `preprocess` node and select the output **`train_dataset` / `test_dataset`** artifact in the right-hand drawer.
   - Show the stamped **Custom Properties (Vertex ML Metadata)**:
     - `source_bq_uri`: `bq://fedex-mlops.ml_dataset.shipment_delays_train`
     - `feature_group_id`: `shipment_delay_demo_fg`
     - `feature_contract_sha256`: deterministic 64-char SHA-256 digest of the feature schema, types, entity keys, and target
     - `point_in_time_correct`: `true`
     - `row_count`: chronological split row count
   - Click **View Lineage** on the artifact to trace **BigQuery / Dataplex -> `Dataset` -> `trained_model` -> `scalar_metrics` -> `registered_model` -> `serving_target` (`Endpoint`)**.

---

### Act 3 — Auditable Model Governance: Registry Evaluations & Model Card
1. **Champion/Challenger Blessing & Optional `@challenger` Staging**:
   - In `evaluate` (`templates/evaluation/champion_challenger/component.py`), every candidate is scored on the chronological holdout split against the reigning `@champion`.
   - Setting `evaluation.stage_challenger_in_registry: true` registers unpromoted candidates under the `challenger` alias with `is_default_version=False`.
2. **GCP Console Checkpoint #3 — Vertex AI -> Model Registry -> `shipment-delay-predictor` -> Version -> `Evaluations` Tab**:
   - When `is_blessed == True`, `serve` calls `import_model_evaluation_to_vertex()`, populating native `auRoc`, `roc_auc`, `f1`, `precision`, `recall`, and `feature_contract_sha256` directly inside the Vertex AI Console **Evaluations** tab.
3. **GCP Console Checkpoint #4 — Cloud Storage -> Model Artifact Folder -> `model_card.json`**:
   - Alongside `model.joblib`, `upload_model_card()` writes `model_card.json` linking:
     - `model_details`: Vertex Model resource name, `@champion` alias, `pipeline_job_id`, `git_commit`, `git_branch`
     - `feature_store_lineage`: `feature_group_id`, `source_bq_uri`, `feature_contract_sha256`
     - `evaluation_metrics`: holdout metrics that blessed the model

---

## 4. Offline Verification Suite

```bash
uv run mdk validate
CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80
uv run ruff check src templates services scripts tests
uv run mypy src/mdk/data/feature_store.py src/mdk/cli/init.py src/mdk/cli/infra.py src/mdk/util/framework.py src/mdk/cli/validate.py services/ct_submission_service/main.py scripts
```
