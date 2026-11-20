# Technology Stack & Architectural Constraints

## Core Languages & Runtime
- **Python**: `>=3.12,<3.14` (managed deterministically via `uv` with `pyproject.toml`, `.python-version`, and `uv.lock`; remote training and serving container images use `python:3.11-slim`).
- **HCL (Terraform)**: `>= 1.5` with `hashicorp/google` and `hashicorp/google-beta` providers (`>= 6.0, < 8.0`) using native Google Cloud resources (zero external Git module dependencies).

## MLOps & ML Frameworks
- **MDK-Lightweight (`src/mdk/`)**: Vendored and extended SDK & CLI (`mdk`). Pure deterministic MLOps (zero Agent Development Kit / ADK dependencies).
- **Orchestration**: Kubeflow Pipelines SDK (`kfp>=2.13.0`) running on **Vertex AI Pipelines**.
- **ML & Tabular Processing**: `scikit-learn>=1.5.0`, `xgboost>=2.1.0,<3.1.0`, `pandas>=2.2.0`, `pyarrow>=16.0.0`, `joblib>=1.4.0`, `numpy>=1.26.0`.
- **Google Cloud SDKs**: `google-cloud-aiplatform>=1.101.0`, `google-cloud-bigquery>=3.25.0`, `google-cloud-dataproc>=5.18.0` (Dataproc Serverless Runtime `2.3`, Spark 3.5 / Python 3.11 with pre-bundled `spark-bigquery`, `pandas`, `pyarrow`), `google-cloud-storage>=2.18.0`, `google-auth>=2.35.0`, `db-dtypes>=1.3.0`, `pandas-gbq>=0.24.0`.

## Serving & Event-Driven Services
- **Online Model Serving (`templates/images/serving/`)**: Custom FastAPI (`fastapi>=0.115.0`, `uvicorn>=0.32.0`) prediction container (`tabular-serving`) accepting named feature JSON dictionaries (`{"instances": [{...}]}`), converting to `pandas.DataFrame`, and invoking `Pipeline.predict_proba()` so feature names align 1-to-1 with Vertex AI Model Monitoring v2 schemas.
- **Continuous Training Submission Service (`services/ct_submission_service/`)**: Serverless FastAPI Cloud Run v2 service triggered by Eventarc/Pub/Sub push subscription on `mdk-ct-triggers`, validating Model Monitoring v2 notifications, ignoring `job_error` alerts, enforcing cooldowns, and submitting `aiplatform.PipelineJob`.

## Quality, Linting & Testing Tooling
- **Test Runner & Coverage**: `pytest>=8.3.0`, `pytest-cov>=5.0.0`, `httpx>=0.27.0` (for FastAPI `TestClient`).
- **Static Analysis & Formatting**: `ruff>=0.8.0`, `mypy>=1.13.0`, `types-PyYAML`, `types-requests`.
- **CI/CD**: GitHub Actions (`.github/workflows/validate_templates.yml`, `.github/workflows/build_and_deploy_pipelines.yml`, `.github/workflows/retrain_and_challenge.yml`).
