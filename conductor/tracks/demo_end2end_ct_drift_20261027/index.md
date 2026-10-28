# Track Index: `demo-end2end-ct-drift` (`demo_end2end_ct_drift_20261027`)

- **Status**: `completed` (`[x]`)
- **Target GCP Project**: `fedex-mlops` (`us-central1`)
- **Repository**: `https://github.com/JoaquinMen/mlops-mdk.git`

## Track Artifacts
- **[Specification (`spec.md`)](./spec.md)** — Functional requirements, 5-slot KFP v2 contract, Champion/Challenger governance, dual-trigger CT architecture, and security controls.
- **[Implementation Plan (`plan.md`)](./plan.md)** — Completed 5-phase TDD implementation plan and post-demo enhancements (isolated `scripts/`, one-click GitHub Actions Retrain & Challenge with WIF, and Python 3.12 migration).
- **[Track Metadata (`metadata.json`)](./metadata.json)** — Machine-readable track status and timestamps.

## Live Verification Summary
- **Online Endpoint**: `shipment-delay-endpoint` (`projects/721087920797/locations/us-central1/endpoints/3327822024801255424`) verified via [`scripts/predict_endpoint.py`](../../../scripts/predict_endpoint.py).
- **Closed-Loop Drift Retraining**: Verified end-to-end from [`scripts/simulate_drift.py`](../../../scripts/simulate_drift.py) -> Vertex AI Model Monitoring v2 (`shipment-delay-monitor`) -> Cloud Monitoring AlertPolicy -> Pub/Sub (`mdk-ct-triggers`) -> Cloud Run `ct-submission-service` -> Vertex AI PipelineJob (`mdk-e2e-continuous-training-pipeline-20261027233501`), promoting Challenger (`ROC-AUC 0.93653`) over stale Champion (`ROC-AUC 0.38567`).
- **GitHub Actions One-Click Retrain & Challenge**: Configured in [`.github/workflows/retrain_and_challenge.yml`](../../../.github/workflows/retrain_and_challenge.yml) with keyless Workload Identity Federation (`github-actions-dev-pool` / `github-oidc`).
