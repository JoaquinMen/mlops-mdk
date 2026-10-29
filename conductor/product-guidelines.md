# Product & Developer Experience Guidelines

## CLI & Developer UX Principles
1. **Clean Separation of Core Framework (`mdk`) vs. Demo Utilities (`scripts/`)**:
   - Production MLOps CLI (`mdk infra up`, `mdk validate`, `mdk run`, `mdk init [--from <existing_model>]`, `mdk list`, `mdk rm`) vs. Demo Simulation Harness (`scripts/seed_data.py`, `scripts/predict_endpoint.py`, `scripts/simulate_drift.py`).
   - `mdk rm` only deletes local `models/<model_name>/` files behind an interactive confirmation (`--yes` for non-interactive use) and never touches Google Cloud resources.
   - Every CLI command must print clear, structured banners, actionable error messages, and exact underlying commands for full transparency.
2. **Zero Template Pollution**:
   - Running `mdk validate`, `mdk list`, or `mdk run` must never write generated `.yml` files into `templates/`. All compiled KFP component and pipeline specs belong exclusively under `models/<model_name>/.build/`.
3. **Cloud-First Reproducibility with Local Escape Hatch**:
   - Container builds default to **Google Cloud Build** (`gcloud builds submit`) and pin immutable `@sha256` digests in compiled KFP specs, while supporting `--local-docker` when needed.
4. **Strict Offline Validation Before Cloud Execution**:
   - `mdk validate` verifies YAML schemas, module existence, function names, and standardized Slot I/O artifact annotations in milliseconds before spending Cloud Build or Vertex AI quota.
5. **Security & Operational Safety**:
   - Never hardcode credentials, project IDs, or service account keys in code or images.
   - Enforce parameterized BigQuery queries, strict Pydantic payload validation on HTTP endpoints (`tabular-serving` and `ct-submission-service`), path traversal guards, and least-privilege IAM.
   - Require explicit human confirmation before destructive or IAM/API-mutating cloud operations.
