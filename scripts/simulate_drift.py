#!/usr/bin/env python3
# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Demo script: Inject winter-storm drift, send live endpoint traffic, and trigger Model Monitoring v2.

Usage:
    uv run python scripts/simulate_drift.py --model shipment_delay_demo --env dev --rows 500 --online-requests 100
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Any

# Ensure repository root is importable when executed as `python scripts/simulate_drift.py`
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from google.cloud import aiplatform, bigquery  # noqa: E402

import mdk.config  # noqa: E402
from mdk.data.db import validate_bq_table_identifier  # noqa: E402
from mdk.util.framework import ModelPaths, get_repo_root  # noqa: E402
from scripts.shipment_generator import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    generate_drifted_shipments,
)

logger = logging.getLogger(__name__)


def _trigger_on_demand_drift_job(
    project_id: str,
    region: str,
    data_bucket: str,
    monitor_display_name: str,
    serving_window_bq_uri: str,
    baseline_bq_uri: str,
    notification_channels: list[str],
    feature_thresholds: dict[str, float],
) -> str | None:
    """Runs an immediate Vertex AI Model Monitoring v2 job against the winter-storm serving window."""
    import vertexai
    from vertexai.resources.preview import ml_monitoring

    bucket_clean = data_bucket.removeprefix("gs://").rstrip("/")
    vertexai.init(
        project=project_id,
        location=region,
        staging_bucket=f"gs://{bucket_clean}/staging",
    )
    monitors = ml_monitoring.ModelMonitor.list(
        filter=f'display_name="{monitor_display_name}"'
    )
    if not monitors:
        logger.warning(
            "No Vertex AI ModelMonitor named '%s' found yet; skipping immediate run.",
            monitor_display_name,
        )
        return None

    # Pick the newest monitor (e.g., latest promoted champion version)
    monitor: Any = monitors[-1]
    target_ds = ml_monitoring.spec.MonitoringInput(table_uri=serving_window_bq_uri)
    baseline_ds = ml_monitoring.spec.MonitoringInput(table_uri=baseline_bq_uri)

    drift_spec = ml_monitoring.spec.DataDriftSpec(
        categorical_metric_type="l_infinity",
        numeric_metric_type="jensen_shannon_divergence",
        default_categorical_alert_threshold=0.15,
        default_numeric_alert_threshold=0.15,
        feature_alert_thresholds=feature_thresholds,
    )
    tabular_objective = ml_monitoring.spec.TabularObjective(
        feature_drift_spec=drift_spec,
    )
    notif_spec = (
        ml_monitoring.spec.NotificationSpec(
            notification_channels=notification_channels,
            enable_cloud_logging=True,
        )
        if notification_channels
        else None
    )
    output_spec = ml_monitoring.spec.OutputSpec(
        gcs_base_dir=f"gs://{bucket_clean}/monitoring-logs"
    )

    job = monitor.run(
        display_name=f"{monitor_display_name}-storm-drift",
        baseline_dataset=baseline_ds,
        target_dataset=target_ds,
        tabular_objective_spec=tabular_objective,
        notification_spec=notif_spec,
        output_spec=output_spec,
        sync=True,
    )
    gca_res = getattr(job, "_gca_resource", None)
    job_name = str(
        getattr(job, "resource_name", None)
        or getattr(gca_res, "name", None)
        or getattr(job, "name", "")
    )
    logger.info("Completed on-demand Model Monitoring v2 drift job: %s", job_name)
    return job_name


def simulate_drift(
    model: str = "shipment_delay_demo",
    environment: str = "dev",
    rows: int = 500,
    online_requests: int = 100,
    bq_dataset_id: str = "ml_dataset",
) -> dict[str, Any]:
    """Appends winter-storm drifted shipments, sends live endpoint predictions, and triggers drift monitoring."""
    repo_root = get_repo_root()
    paths = ModelPaths(repo_root / "models" / model)

    gcp_cfg = mdk.config.GCPConfig(**mdk.config.readYAMLConfig(paths.get_gcp_config(environment)))
    raw_cfg = mdk.config.readAndMergeYAMLConfig(paths.get_general_config(), environment)
    prep_cfg = raw_cfg.get("preprocessing", {})
    deploy_cfg = raw_cfg.get("deployment", {})
    mon_cfg = raw_cfg.get("model_monitoring", {})

    train_table = validate_bq_table_identifier(
        prep_cfg["source_bq_table"]
        .removeprefix("bq://")
        .format(project_id=gcp_cfg.project_id, bq_dataset_id=bq_dataset_id)
    )
    baseline_table = validate_bq_table_identifier(
        prep_cfg["baseline_bq_table"]
        .removeprefix("bq://")
        .format(project_id=gcp_cfg.project_id, bq_dataset_id=bq_dataset_id)
    )
    serving_window_table = validate_bq_table_identifier(
        f"{gcp_cfg.project_id}.{bq_dataset_id}.shipment_serving_window"
    )

    drifted_df = generate_drifted_shipments(n_rows=rows, seed=99)
    serving_features_df = drifted_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    bq_client = bigquery.Client(project=gcp_cfg.project_id, location=gcp_cfg.region)
    append_cfg = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )
    truncate_cfg = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )

    logger.info("Appending %d winter-storm feedback rows to %s ...", len(drifted_df), train_table)
    bq_client.load_table_from_dataframe(drifted_df, train_table, job_config=append_cfg).result()

    logger.info(
        "Writing %d winter-storm serving window rows to %s ...",
        len(serving_features_df),
        serving_window_table,
    )
    bq_client.load_table_from_dataframe(
        serving_features_df, serving_window_table, job_config=truncate_cfg
    ).result()

    batch_input_table: str | None = None
    batch_input_uri = str(raw_cfg.get("batch_prediction", {}).get("input_uri") or "").strip()
    if batch_input_uri.startswith("bq://"):
        batch_input_table = validate_bq_table_identifier(
            batch_input_uri.removeprefix("bq://").format(
                project_id=gcp_cfg.project_id,
                bq_dataset_id=bq_dataset_id,
            )
        )
        target_col = str(prep_cfg.get("target_column") or "is_delayed")
        unlabeled_drifted_df = drifted_df.drop(columns=[target_col], errors="ignore").copy()
        logger.info(
            "Writing %d drifted unlabeled batch input rows into %s ...",
            len(unlabeled_drifted_df),
            batch_input_table,
        )
        bq_client.load_table_from_dataframe(
            unlabeled_drifted_df, batch_input_table, job_config=truncate_cfg
        ).result()

    # Send live online prediction traffic to the Vertex AI Endpoint
    sent_count = 0
    endpoint_name = deploy_cfg.get("endpoint_name", "")
    aiplatform.init(project=gcp_cfg.project_id, location=gcp_cfg.region)
    if endpoint_name and online_requests > 0:
        endpoints = aiplatform.Endpoint.list(filter=f'display_name="{endpoint_name}"')
        if endpoints:
            endpoint = endpoints[0]
            instances = serving_features_df.head(online_requests).to_dict(orient="records")
            batch_size = 25
            for start in range(0, len(instances), batch_size):
                chunk = instances[start : start + batch_size]
                endpoint.predict(instances=chunk)
                sent_count += len(chunk)
            logger.info("Sent %d live prediction requests to endpoint '%s'.", sent_count, endpoint_name)

    channels = (
        [gcp_cfg.retrain_notification_channel]
        if gcp_cfg.retrain_notification_channel
        else []
    )
    job_name = _trigger_on_demand_drift_job(
        project_id=gcp_cfg.project_id,
        region=gcp_cfg.region,
        data_bucket=gcp_cfg.data_bucket,
        monitor_display_name=mon_cfg.get("model_monitor_display_name", "shipment-delay-monitor"),
        serving_window_bq_uri=f"bq://{serving_window_table}",
        baseline_bq_uri=f"bq://{baseline_table}",
        notification_channels=channels,
        feature_thresholds=mon_cfg.get("feature_drift", {}).get("feature_alert_thresholds", {}),
    )

    logger.info("✓ Winter-storm drift simulation complete.")
    summary: dict[str, Any] = {
        "drifted_rows_appended": len(drifted_df),
        "serving_window_table": serving_window_table,
        "online_predictions_sent": sent_count,
        "monitoring_job_name": job_name,
    }
    if batch_input_table:
        summary["batch_input_table"] = batch_input_table
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inject winter-storm feature drift, send live endpoint traffic, and trigger Model Monitoring v2."
    )
    parser.add_argument(
        "--model",
        "-m",
        default="shipment_delay_demo",
        help="Model instance name under models/ (default: shipment_delay_demo).",
    )
    parser.add_argument(
        "--environment",
        "--env",
        "-e",
        dest="environment",
        default="dev",
        help="Target environment name (default: dev).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=500,
        help="Number of drifted winter-storm records to inject (default: 500).",
    )
    parser.add_argument(
        "--online-requests",
        type=int,
        default=100,
        help="Number of live Vertex AI Endpoint prediction requests to send (default: 100).",
    )
    parser.add_argument(
        "--bq-dataset-id",
        default="ml_dataset",
        help="Target BigQuery dataset ID (default: ml_dataset).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    args = parse_args(argv)
    simulate_drift(
        model=args.model,
        environment=args.environment,
        rows=args.rows,
        online_requests=args.online_requests,
        bq_dataset_id=args.bq_dataset_id,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
