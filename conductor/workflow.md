# Project Workflow

## Guiding Principles
1. **The Plan is the Source of Truth**: All work is tracked in the active track's `plan.md`.
2. **The Tech Stack is Deliberate**: Changes to the tech stack must be documented in `tech-stack.md` before implementation.
3. **Test-Driven Development (TDD)**: Write failing unit/integration tests (Red) before implementing application code (Green), then clean up (Refactor).
4. **High Code Coverage**: Maintain `>80%` test coverage across new modules.
5. **ML & Security Hygiene**:
   - Always split train/validation/test datasets chronologically or stratified **before** fitting preprocessing transformers (`ColumnTransformer` fit strictly on `train`).
   - Handle missing/NULL values explicitly via `SimpleImputer` inside the unified pipeline.
   - Validate all external inputs with Pydantic, use parameterized SQL queries, bind test servers strictly to `127.0.0.1`, and never hardcode secrets.
6. **Non-Interactive & CI-Aware**: Always run non-interactive commands (`CI=true`).

## Standard Task Lifecycle
1. **Mark In Progress**: Update task marker from `[ ]` to `[~]` in `plan.md`.
2. **Red Phase**: Write failing tests covering the task's acceptance criteria and confirm failure via `uv run pytest`.
3. **Green Phase**: Implement clean, modular code to pass the tests and confirm via `uv run pytest`.
4. **Refactor & Static Checks**: Run `uv run ruff check .` and `uv run mypy` as applicable while keeping tests green.
5. **Commit & Git Notes**:
   - Stage changes and commit (`<type>(<scope>): <summary>`).
   - Attach a concise task summary via `git notes add -m "<summary>" <commit_sha>`.
   - Record `[x] <short_sha>` in `plan.md` and commit the plan update.

## Phase Completion & Verification Protocol
At the end of each phase:
1. Verify every code file modified in the phase has corresponding unit/integration tests.
2. Run the automated verification suite:
   ```bash
   CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-report=term-missing
   uv run ruff check src templates services scripts tests
   ```
3. Record phase verification checkpoints in `plan.md` with git notes.
4. Before executing live cloud mutations (enabling GCP APIs, applying IAM bindings, or deploying cloud resources), pause and request explicit user confirmation with an actionable manual/cloud verification runbook.

## Development Commands

### Setup
```bash
uv sync --all-groups
```

### Daily Development & Validation
```bash
CI=true uv run pytest
uv run mdk list
uv run mdk validate --model shipment_delay_demo
```

### Pre-Commit Quality Gate
```bash
uv run ruff check src templates services scripts tests
uv run mypy src/mdk/util/framework.py src/mdk/cli/validate.py services/ct_submission_service/main.py scripts
CI=true uv run pytest --cov=mdk --cov=templates --cov=services --cov=scripts --cov-report=term-missing
```
