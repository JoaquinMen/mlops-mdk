# BigQuery-Native MLOps Level 2 Demo (`recipes/bqml_mlops_level2/`)

**Author:** Vipul Raja (`vipulraja@google.com`)

A zero-container, SQL-first companion to the Vertex AI Kubeflow Pipelines MDK templates in this repository. Teams with tabular BigQuery workloads can run a full **MLOps Level 2** lifecycle using **BigQuery ML**, **BigQuery Procedural SQL**, **BigQuery Data Transfer Service (Scheduled Queries)**, **Cloud Storage**, and **Vertex AI Model Registry** with no Docker builds and no Cloud Scheduler dependency.

## Quick Walkthrough (Local or GitHub Actions WIF)

1. **Offline validation & unit tests:**
   ```bash
   cd recipes/bqml_mlops_level2
   pip install -e ".[dev]"
   pytest -v tests/
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml validate
   ```

2. **Deploy & execute full MLOps Level 2 cycle on `fedex-mlops`:**
   ```bash
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml seed-demo --rows 2500
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml deploy
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml validate --dry-run
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml train --trigger-source MANUAL_DEMO
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml monitor --serving-table serving_current
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml monitor --serving-table serving_current_drifted
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml export
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml import --gcs-uri <EXPORT_URI> --verify-parity
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml predict
   python bqml_recipe.py --config config.fedex_mlops_dev.yaml status
   ```

3. **Run via Keyless GitHub Actions WIF:**
   Trigger **Actions -> BQML MLOps Level 2 CI/CD & WIF Verification** (`.github/workflows/bqml_mlops_level2.yml`), which authenticates to `fedex-mlops` using the repository's existing Workload Identity Federation pool (`github-actions-dev-pool`) and deployer service account (`mdk-pipeline-dev-sa@fedex-mlops.iam.gserviceaccount.com`).

See [recipes/bqml_mlops_level2/README.md](../../recipes/bqml_mlops_level2/README.md) for the complete architecture, one-time IAM setup (including BigQuery Data Transfer Service token-creator bindings for unattended scheduled runs), and onboarding steps.
