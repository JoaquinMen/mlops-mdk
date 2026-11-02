# Specification: `template-agnostic-cli`

## 1. Problem Statement
`src/mdk/` is meant to be domain- and template-agnostic, but it hardcoded the contents of the current template catalog:
- `mdk init` generated a fixed skeleton (5 slot module paths, image names, `<model>_e2e` pipeline key, CPU/memory, metric defaults).
- `mdk validate` required the e2e 5-slot contract for **every** model, blocking any new pipeline shape.
- Component compilation accepted only the literal `standard:latest` image (unless `container_specs` was set).
- `mdk init --from` imposed `_e2e` / `-predictor` / `-endpoint` naming suffixes on clones.
- `mdk infra --model` defaulted to the demo model and `write_monitor_retraining_config` defaulted to the demo pipeline key.
- A test forbade more than one pipeline template.

Clients renaming, moving, or adding templates or pipelines would get stale configs or validation failures without editing `src/mdk/`.

## 2. Functional Requirements
- **FR-1 Pipeline-owned contracts**: Each `templates/pipelines/<template>/pipeline.py` declares a literal `SLOT_CONTRACTS` dict. `mdk validate` parses it statically (AST, no import, because importing traces the KFP DAG) and enforces the union across the model's bound pipelines. Pipelines without a contract emit a warning and still get component-load and compile checks.
- **FR-2 Pipeline-owned scaffolds**: `mdk init <model> [--pipeline <template>]` copies `templates/pipelines/<template>/scaffold/` into `models/<model>/config/`, filling `${model_name}` / `${model_name_kebab}` and preserving comments and runtime placeholders (`{project_id}`). It auto-selects when exactly one scaffold exists and otherwise errors with the available choices. `--from` and `--pipeline` are mutually exclusive.
- **FR-3 Convention-free cloning**: `mdk init --from` re-roots model-scoped identifiers (pipeline keys, retraining target, labels, Model Registry, Endpoint, Monitor/job, Experiment) by replacing the longest token prefix shared with the source model name.
- **FR-4 Declared component images**: Images flagged `component_image: true` under `images:` may run slot components; any other image requires `container_specs`.
- **FR-5 No demo defaults**: `mdk infra --model` defaults to the only configured model (error when ambiguous); `pipeline_name` is required in `write_monitor_retraining_config`.
- **FR-6 Guardrails**: CI fails if `src/mdk/` references catalog module names, model folder names, pipeline keys, or image artifacts. CI initializes and validates a model from every scaffold. The single-pipeline invariant becomes "at least one pipeline template, each with `SLOT_CONTRACTS` + `scaffold/`".

## 3. Acceptance Criteria
1. The guardrail test passes: no catalog or demo names anywhere in `src/mdk/`.
2. A second pipeline template with a different slot shape (`preprocess` + `batch_predict`) initializes and validates with zero `src/mdk/` changes.
3. The live demo flow is unchanged: `mdk init shipment_delay_rf --from shipment_delay_demo` yields the same resource names as before.
4. Full suite passes with `>80%` coverage; `ruff` and `mypy` are clean.
