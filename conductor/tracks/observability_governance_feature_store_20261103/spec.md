# Specification: `observability-governance-feature-store`

## 1. Problem Statement
With `template-agnostic-cli` (`main@602764b`) merged, `src/mdk/` and `infra/terraform-lite/` enforce strict domain- and template-agnostic boundaries: pipeline templates own their `SLOT_CONTRACTS` and `scaffold/`, `mdk init --from` re-roots model-scoped identifiers without hardcoded suffixes, and CI rejects any concrete catalog or demo names inside `src/mdk/`.

Enterprise ML deployments additionally require three capabilities without breaking those template-agnostic invariants:
1. **End-to-End Observability & Artifact Lineage**: KFP `Dataset`, `Metrics`, and `Model` artifacts must carry deterministic dataset/schema hashes (`feature_contract_sha256`), BigQuery source URIs (`bq://...`), split row counts, and Dataplex / Vertex ML Metadata (MLMD) provenance from `preprocess` through `evaluate` and `serve`.
2. **Native Vertex AI Feature Store**: Teams need zero-copy `FeatureGroup` and `Feature` registration directly over BigQuery tables/views plus leak-free Point-in-Time (`AS OF`) temporal joins—available both as declarative config enrichment on `bq_tabular` and as a dedicated drop-in `vertex_feature_store` preprocess slot—without hardcoding demo schemas in `src/mdk/` or Terraform.
3. **Auditable Model Governance**: Promoted models need native evaluation metrics visible directly inside the Vertex AI Model Registry **Evaluations** tab (`ModelServiceClient.import_model_evaluation`), optional non-default `@challenger` version staging (`is_default_version=False`), and co-located GCS `model_card.json` provenance linking Git commit, PipelineJob ID, Feature Contract SHA-256, and holdout metrics.

## 2. Functional Requirements
- **FR-1 Domain-Agnostic `FeatureContract` (`src/mdk/data/feature_store.py`)**:
  - Parse `FeatureContract` and `FeatureSpec` from any model's `config.yml` (`preprocessing` + optional `feature_store`) or standalone `features.yml` with **zero** hardcoded demo table, entity, timestamp, or target defaults.
  - Compute a canonical `contract_sha256()` digest, build parameterized/validated Point-in-Time (`AS OF`) BigQuery SQL (`build_point_in_time_sql`, `fetch_point_in_time_training_df`), register zero-copy `FeatureGroup`/`Feature` resources idempotently (`get_or_create_feature_group`), and support online `FeatureView` entity lookups (`fetch_online_features`).
- **FR-2 End-to-End Observability Lineage Across Slots**:
  - `attach_kfp_dataset_lineage()` stamps `feature_group_id`, `source_bq_uri`, `feature_contract_sha256`, `point_in_time_correct`, `dataplex_lineage_enabled`, and `row_count` onto `train_dataset`, `val_dataset`, and `test_dataset` in both `bq_tabular` and `vertex_feature_store`.
  - `champion_challenger` propagates upstream dataset lineage into `scalar_metrics.metadata` so downstream `vertex_online_endpoint` inherits full data-to-model provenance.
- **FR-3 Drop-In `vertex_feature_store` Preprocess Slot**:
  - `templates/preprocessing/vertex_feature_store/component.py` honors `SLOT_CONTRACTS["preprocess"]` owned by `templates/pipelines/e2e_ct_pipeline/pipeline.py`, allowing any model to adopt native Feature Store point-in-time joins via a 1-line `module_path` swap in `pipeline_config.yml`.
- **FR-4 Model Registry Evaluations, Challenger Staging & JSON Model Cards**:
  - `VertexAISettings.is_default_version` controls whether uploaded versions claim `default` (`False` when staging `@challenger` candidates during `evaluate`).
  - `import_model_evaluation_to_vertex()` attaches classification metrics (`auRoc`, `roc_auc`, `f1`, `precision`, `recall`) and `feature_lineage` metadata to the promoted Vertex AI Model version.
  - `upload_model_card()` writes `model_card.json` alongside `model.joblib` in GCS.
- **FR-5 Convention-Free CLI & Terraform Integration**:
  - `mdk init --from` re-roots optional `feature_store.{feature_group_id,online_store_name,feature_view_id}` identifiers alongside Model Registry, Endpoint, and Monitor names.
  - `infra/terraform-lite/` enables `datalineage.googleapis.com` and `dataplex.googleapis.com`, grants least-privilege lineage/Dataplex IAM to `pipeline_sa`, and keeps `feature_store_config` disabled (`enabled = false`) with zero demo defaults unless `mdk infra up --model <name>` derives it dynamically from `models/<name>/config/config.yml`.
  - `templates/pipelines/e2e_ct_pipeline/scaffold/config.yml` includes the optional `feature_store:` block using `${model_name}` placeholders and passes `test_every_pipeline_scaffold_initializes_a_valid_model`.

## 3. Acceptance Criteria
1. `test_core_mdk_package_never_references_concrete_templates_or_demo_names` passes with zero offenders across `src/mdk/`.
2. `test_every_pipeline_scaffold_initializes_a_valid_model` and `uv run mdk validate` pass for `shipment_delay_demo`, `shipment_delay_rf`, and newly initialized scaffolds.
3. Full test suite (`CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`), `uv run ruff check src templates services scripts tests`, and `uv run mypy src` pass cleanly.
