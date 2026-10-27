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

"""`mdk simulate-drift` CLI command for injecting winter-storm drift and triggering Model Monitoring v2."""

from __future__ import annotations

import logging
from typing import Any

from google.cloud import aiplatform, bigquery

import mdk.config
from mdk.data.db import validate_bq_table_identifier
from mdk.demo.shipment_generator import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    generate_drifted_shipments,
)
from mdk.util.framework import ModelPaths, get_repo_root

logger = logging.getLogger(__name__)


def _trigger_on_demand_drift_job(
    project_id: str,
    region: str,
    monitor_display_name: str,
    serving_window_bq_uri: str,
    baseline_bq_uri: str,
    notification_channels: list[str],
    feature_thresholds: dict[str, float],
    feature_schema_map: dict[str, str],
) -> str | None:
    """Runs an immediate Vertex AI Model Monitoring v2 job against the winter-storm serving window."""
    import vertexai
    from vertexai.resources.preview import ml_monitoring

    vertexai.init(project=project_id, location=region)
    monitors = ml_monitoring.ModelMonitor.list(
        filter=f'display_name="{monitor_display_name}"'
    )
    if not monitors:
        logger.warning(
            "No Vertex AI ModelMonitor named '%s' found yet; skipping immediate run.",
            monitor_display_name,
        )
        return None

    monitor = monitors[0]
    target_ds = ml_monitoring.spec.MonitoringInput(table_uri=serving_window_bq_uri)
    baseline_ds = ml_monitoring.spec.MonitoringInput(table_uri=baseline_bq_uri)

    numeric_metrics = {}
    categorical_metrics = {}
    for feat, ftype in feature_schema_map.items():
        thresh = feature_thresholds.get(feat, 0.15)
        if ftype in ("float", "integer"):
            numeric_metrics[feat] = ml_monitoring.spec.DriftMetricSpec(
                distance_metric="jensen_shannon_divergence",
                 alert_threshold=thresh,
            )
        else:
            categorical_metrics[feat] = ml_monitoring.spec.DriftMetricSpec(
                distance_metric="l_infinity",
                alert_threshold=thresh,
            )

    # Fallback compatible with Vertex AI preview SDK signatures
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
        )
        if notification_channels
        else None
    )

    job = monitor.run(
        display_name=f"{monitor_display_name}-storm-drift",
        baseline_dataset=baseline_ds,
        target_dataset=target_ds,
        tabular_objective_spec=tabular_objective,
        notification_spec=notif_spec,
    )
    job_name = str(getattr(job, "name", getattr(job, "resource_name", "")))
    logger.info("Triggered on-demand Model Monitoring v2 drift job: %s", job_name)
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
        monitor_display_name=mon_cfg.get("model_monitor_display_name", "shipment-delay-monitor"),
        serving_window_bq_uri=f"bq://{serving_window_table}",
        baseline_bq_uri=f"bq://{baseline_table}",
        notification_channels=channels,
        feature_thresholds=mon_cfg.get("feature_drift", {}).get("feature_alert_thresholds", {}),
        feature_schema_map=mon_cfg.get("feature_fields_schema_map", {}),
    )

    logger.info("✓ Winter-storm drift simulation complete.")
    return {
        "drifted_rows_appended": len(drifted_df),
        "serving_window_table": serving_window_table,
        "online_predictions_sent": sent_count,
        "monitoring_job_name": job_name,
    }
