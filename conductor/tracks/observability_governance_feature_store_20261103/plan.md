# Implementation Plan: `observability-governance-feature-store`

## Phase 1: Domain-Agnostic Feature Store, Lineage & Registry SDK (`src/mdk/` & `infra/`)
- [x] Task: Implement domain-agnostic `FeatureContract`, Point-in-Time SQL, and MLMD lineage helpers (`src/mdk/data/feature_store.py`) f83c291
    - [x] Remove all demo/shipment defaults so `FeatureContract` derives schema strictly from `config.yml` or `features.yml`
    - [x] Implement deterministic `contract_sha256()`, `build_point_in_time_sql()`, `fetch_point_in_time_training_df()`, `get_or_create_feature_group()`, `fetch_online_features()`, and `attach_kfp_dataset_lineage()`
- [x] Task: Extend Model Registry SDK for `ModelEvaluation` import & `model_card.json` upload (`src/mdk/model/registry/`) f83c291
    - [x] Add `is_default_version: bool = True` to `VertexAISettings` and pass through `VertexAIModelRegistryProvider.upload`
    - [x] Implement `import_model_evaluation_to_vertex()` (`ModelServiceClient.import_model_evaluation`) and `upload_model_card()` (`model_card.json`)
- [x] Task: Wire convention-free CLI cloning & model-driven Terraform Lite (`src/mdk/cli/{init,infra}.py`, `infra/terraform-lite/`) f83c291
    - [x] Re-root `feature_store.{feature_group_id,online_store_name,feature_view_id}` in `mdk init --from`
    - [x] Add `datalineage.googleapis.com` & `dataplex.googleapis.com` + IAM roles and domain-agnostic `feature_store.tf` (`enabled = false` default), populated dynamically by `build_feature_store_tf_var()` in `mdk infra`

## Phase 2: Composable 5-Slot Catalog, Scaffolds & Demo Walkthrough (`templates/`, `models/`, `tests/`)
- [x] Task: Stamp observability lineage and governance across `preprocess`, `evaluate`, and `serve` slots f83c291
    - [x] Add `templates/preprocessing/vertex_feature_store/component.py` honoring `e2e_ct_pipeline.SLOT_CONTRACTS["preprocess"]`
    - [x] Enrich `bq_tabular`, `champion_challenger`, and `vertex_online_endpoint` with lineage propagation, optional `@challenger` staging, `ModelEvaluation` import, and `model_card.json` upload
    - [x] Update `templates/pipelines/e2e_ct_pipeline/scaffold/config.yml`, `models/shipment_delay_demo/config/config.yml`, and `models/shipment_delay_rf/config/config.yml`
- [x] Task: Verify TDD unit/architectural tests & author visual client demo guide f83c291
    - [x] Update `tests/unit/test_feature_store_and_governance.py` against `read_pipeline_slot_contracts`, CLI cloning, Terraform var derivation, and `src/mdk/` guardrails
    - [x] Author `README_FEATURE_STORE_GOVERNANCE_DEMO.md` and register track in `conductor/tracks.md` & `conductor/index.md`
    - [x] Verify `pytest --cov` (`>=80%`), `ruff`, `mypy`, and `mdk validate` across all models

---

## Verification Plan
- **Unit & architectural tests**: `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`
- **Static checks**: `uv run ruff check src templates services scripts tests` and `uv run mypy src/mdk/data/feature_store.py src/mdk/cli/init.py src/mdk/cli/infra.py src/mdk/util/framework.py src/mdk/cli/validate.py services/ct_submission_service/main.py scripts`
- **Offline compilation & contract validation**: `uv run mdk validate` across `shipment_delay_demo` and `shipment_delay_rf`
