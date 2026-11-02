# Implementation Plan: `template-agnostic-cli`

## Phase 1: Template-Owned Contracts & Scaffolds, Convention-Free CLI
- [x] Task: Create `feature/template-agnostic-cli` from `main@76894d3` and preserve prior work de29d7c
    - [x] Create the branch without committing anything to `main`
    - [x] Commit the `mdk rm` + `mdk init --from` work as the branch's first commit
- [x] Task: Pipeline templates own `SLOT_CONTRACTS` + `scaffold/`; generic validate/init/compile/infra 5ba0199
    - [x] Write failing tests: per-template contracts (incl. a `batch_scoring` template with a different slot shape), scaffold-based `mdk init`, convention-free `--from` re-rooting, declared component images, `infra --model` resolution, required retraining `pipeline_name`, `src/mdk/` guardrail, and real-scaffold validation (10 Red)
    - [x] Implement `read_pipeline_slot_contracts` / `discover_pipeline_scaffolds` / `get_component_image_artifacts` (`framework.py`), contract-driven `validate.py`, scaffold-driven `init.py` with `_rebase_name`, `component_image`-aware `compile_pipeline.py`, `resolve_infra_model`, and required `pipeline_name`
    - [x] Move `SLOT_CONTRACTS` into `templates/pipelines/e2e_ct_pipeline/pipeline.py`, add its `scaffold/`, and flag `component_image: true` on both models' `standard` image
    - [x] Verify: full suite 33/33 green (83.36% coverage), `ruff` + `mypy` clean, isolated demo + scaffold rehearsal, and `mdk validate` on all real models
- [x] Task: Backward-compatible `component_image` handling + actionable errors (found when the `main`-branch RF guide wrote a config without the flag) 222ca00
    - [x] Write failing tests: a legacy config with no `component_image` key validates with a warning; the strict error names the config path and the `images.<key>` to fix
    - [x] When no image declares the flag, infer component images from the components' `image_artifact` (warning names `images.<key>`); otherwise keep strict checks
    - [x] Verify: 34/34 green (83.46% coverage), `ruff` + `mypy` clean, old-guide config reproduced in an isolated copy now validates with a warning
- [x] Task: Conductor - User Manual Verification 'Phase 1: Template-Owned Contracts & Scaffolds, Convention-Free CLI' (Automated checkpoint passed; live GCP run not required, since the runtime images and configs are unchanged)

---

## Verification Plan
- **Unit & architectural tests**: `CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-fail-under=80`
- **Static analysis**: `uv run ruff check src templates services scripts tests` and `uv run mypy` on the CLI/SDK modules
- **Rehearsal (isolated scratch copy)**: `mdk rm` → `mdk list` → `mdk init --from` → 1-line slot swap → `mdk validate`, plus `mdk init <model>` from the e2e scaffold and `mdk validate`
