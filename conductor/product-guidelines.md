# Product & Developer Experience Guidelines

## CLI & Developer UX Principles
1. **Clean Separation of Core Framework (`mdk`) vs. Demo Utilities (`scripts/`)**:
   - Production MLOps CLI (`mdk infra up`, `mdk validate`, `mdk run`, `mdk init [--from <existing_model>]`, `mdk list`, `mdk rm`) vs. Demo Simulation Harness (`scripts/seed_data.py`, `scripts/predict_endpoint.py`, `scripts/simulate_drift.py`).
   - `mdk rm` only deletes local `models/<model_name>/` files behind an interactive confirmation (`--yes` for non-interactive use) and never touches Google Cloud resources.
   - Every CLI command must print clear, structured banners, actionable error messages, and exact underlying commands for full transparency.
2. **Zero Template Pollution**:
   - Running `mdk validate`, `mdk list`, or `mdk run` must never write generated `.yml` files into `templates/` (hand-authored `scaffold/` files are the only YAML there). All compiled KFP component and pipeline specs belong exclusively under `models/<model_name>/.build/`.
3. **Cloud-First Reproducibility with Local Escape Hatch**:
   - Container builds default to **Google Cloud Build** (`gcloud builds submit`) and pin immutable `@sha256` digests in compiled KFP specs, while supporting `--local-docker` when needed.
4. **Strict Offline Validation Before Cloud Execution**:
   - `mdk validate` verifies YAML schemas, module existence, function names, and standardized Slot I/O artifact annotations in milliseconds before spending Cloud Build or Vertex AI quota.
5. **Security & Operational Safety**:
   - Never hardcode credentials, project IDs, or service account keys in code or images.
   - Enforce parameterized BigQuery queries, strict Pydantic payload validation on HTTP endpoints (`tabular-serving` and `ct-submission-service`), path traversal guards, and least-privilege IAM.
   - Require explicit human confirmation before destructive or IAM/API-mutating cloud operations.
6. **Template-Agnostic Core (`src/mdk/`)**:
   - The CLI/SDK never names catalog modules, pipeline keys, image artifacts, or demo models. Pipeline templates own their `SLOT_CONTRACTS` and `scaffold/`, images opt in with `component_image: true`, and `mdk init --from` re-roots names instead of imposing suffixes.
   - Enforced in CI by `test_core_mdk_package_never_references_concrete_templates_or_demo_names` and `test_every_pipeline_scaffold_initializes_a_valid_model`.
