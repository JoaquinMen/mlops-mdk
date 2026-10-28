# Native Vertex AI Feature Store & Governance Lineage Walkthrough (`feature-store` Branch)

This document explains how the `feature-store` branch extends the **5-Slot Composable MLOps Development Kit (MDK)** (`templates/pipelines/e2e_ct_pipeline/pipeline.py` and `models/shipment_delay_demo/`) with **Native Vertex AI Feature Store (2nd Gen)** (`ADR-006`) and **End-to-End Governance & Lineage Controls (`GOV-01` through `GOV-04`)**.

---

## 1. Architecture Mapping: Governance Controls to MDK Repository Paths

| Governance Control | Architectural Capability | MDK Implementation Path (`feature-store` Branch) |
| :--- | :--- | :--- |
| **`GOV-01`** | **Automated Pipeline & Data Lineage** (BigQuery -> KFP `Dataset` -> `Model` -> `Metrics` -> `Endpoint` with Dataplex & Vertex ML Metadata) | `infra/terraform-lite/locals.tf` (`datalineage.googleapis.com`, `dataplex.googleapis.com`), `src/mdk/data/feature_store.py` (`attach_kfp_dataset_lineage()`), `templates/preprocessing/bq_tabular/component.py`, `templates/preprocessing/vertex_feature_store/component.py` |
| **`GOV-02` / `ADR-006`** | **Native Vertex AI Feature Store (Zero-Copy Over BigQuery)** (`FeatureGroup`, `Feature`, Point-in-Time `AS OF` Temporal Joins, optional `FeatureOnlineStore` + `FeatureView`) | `infra/terraform-lite/feature_store.tf`, `models/shipment_delay_demo/config/config.yml` (`feature_store:` block), `src/mdk/data/feature_store.py` (`FeatureContract`, `get_or_create_feature_group()`, `build_point_in_time_sql()`, `fetch_online_features()`) |
| **`GOV-03`** | **Model Registry Evaluations Tab & Challenger Staging** (`ModelServiceClient.import_model_evaluation`, `challenger` vs. `champion` version aliases) | `src/mdk/model/registry/__init__.py` (`import_model_evaluation_to_vertex()`), `src/mdk/model/registry/models.py` (`is_default_version`), `templates/evaluation/champion_challenger/component.py`, `templates/serving/vertex_online_endpoint/component.py` |
| **`GOV-04`** | **Automated JSON Model Cards & Auditable Promotion Gate** (`model_card.json` linking Git SHA, Pipeline Run ID, Feature Contract SHA-256, and Champion/Challenger metrics) | `src/mdk/model/registry/__init__.py` (`upload_model_card()`), `templates/serving/vertex_online_endpoint/component.py` |

---

## 2. How the 5-Slot Pipeline Executes Feature Store & Lineage End-to-End

1. **Slot 1 — `preprocess` (`templates/preprocessing/bq_tabular/component.py` or `templates/preprocessing/vertex_feature_store/component.py`)**:
   - Reads the `preprocessing:` and `feature_store:` sections from `models/shipment_delay_demo/config/config.yml` into a validated `FeatureContract` (`shipment_delays_fg` backed zero-copy by `bq://<project>.ml_dataset.shipment_delays_train`).
   - Computes a deterministic 64-character `feature_contract_sha256` digest over the entity keys (`shipment_id`), feature timestamp (`dispatch_timestamp`), target (`is_delayed`), and 7 governed features (`distance_miles`, `package_weight_lbs`, `weather_severity_index`, `hub_utilization_pct`, `carrier_tier`, `origin_region`, `destination_region`).
   - Executes a leak-free chronological / Point-in-Time (`AS OF`) extraction and stamps `feature_group_id`, `source_bq_uri`, `feature_contract_sha256`, `point_in_time_correct`, and `dataplex_lineage_enabled` onto `train_dataset`, `val_dataset`, and `test_dataset` in Vertex ML Metadata.
2. **Slot 2 — `train` (`templates/training/xgboost_sklearn/component.py`)**:
   - Fits a unified Scikit-Learn `ColumnTransformer` + `XGBClassifier` `Pipeline` (`model.joblib`) exclusively on `train_dataset` so preprocessing statistics never leak from validation/test splits or drift between training and FastAPI serving.
3. **Slot 3 — `evaluate` (`templates/evaluation/champion_challenger/component.py`)**:
   - Scores the candidate Challenger against the reigning Vertex AI Model Registry `@champion` version on the held-out `test_dataset`.
   - Propagates the `GOV-01` / `GOV-02` Feature Store lineage attributes (`feature_group_id`, `source_bq_uri`, `feature_contract_sha256`) onto `scalar_metrics.metadata` and optionally stages the candidate in Vertex AI Model Registry under the `challenger` alias (`is_default_version=False`).
   - Emits `is_blessed` (`"true"` or `"false"`) into KFP `dsl.If(name="promote-blessed-challenger")`.
4. **Slot 4 — `serve` (`templates/serving/vertex_online_endpoint/component.py`)**:
   - Executes only when `is_blessed == True`.
   - Registers the blessed model version with the `champion` alias, attaches native evaluation metrics to the Vertex AI Model Registry **Evaluations** tab via `import_model_evaluation_to_vertex()` (`GOV-03`), uploads `model_card.json` alongside `model.joblib` in GCS via `upload_model_card()` (`GOV-04`), and deploys 100% traffic to the Vertex AI Online Endpoint (`shipment-delay-endpoint`).
5. **Slot 5 — `monitor` (`templates/monitoring/vertex_drift_monitor/component.py`)**:
   - Configures Vertex AI Model Monitoring v2 (`Jensen-Shannon` divergence on numeric features, $L_\infty$ distance on categorical features) wired to Cloud Monitoring -> Pub/Sub -> Cloud Run `ct-submission-service` for closed-loop automated retraining.

---

## 3. Switching Between `bq_tabular` and `vertex_feature_store` Slot Templates

Because every model in `models/<model_name>/` is 100% config-only (zero `.py` files), switching `shipment_delay_demo` to use the dedicated Point-in-Time `vertex_feature_store` slot requires changing a single line in `models/shipment_delay_demo/config/pipeline_config.yml`:

```yaml
components:
  preprocess:
    function: preprocess
    module_path: templates/preprocessing/vertex_feature_store/component.py
    image_artifact: standard:latest
    cpu: "2"
    mem: "8G"
```

---

## 4. Verification Commands

```bash
# 1. Validate all 5 Slot I/O contracts and compile KFP v2 IR into models/shipment_delay_demo/.build/
uv run mdk validate --model shipment_delay_demo

# 2. Run the full unit, security, closed-loop drift, and Feature Store governance test suite
uv run pytest -v
```
