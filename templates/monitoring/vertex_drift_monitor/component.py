"""Composable `monitor` slot module: configures Vertex AI Model Monitoring v2 & drift CT trigger."""

import copy
import logging

from kfp import dsl
from kfp.dsl import Artifact, Input, Output

import mdk.config
import mdk.util.framework
from mdk.model.monitoring.models import ModelMonitoringConfig, MonitoringAppConfig
from mdk.model.monitoring.providers.vertex import VertexAIMonitoringProvider

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "monitor")
)
def monitor(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    serving_target: Input[Artifact],
    baseline_dataset_uri: str,
    monitoring_job: Output[Artifact],
    monitoring_schedule: Output[Artifact],
):
    """Attaches Vertex AI Model Monitoring v2 to Online Endpoints or Batch/Streaming BigQuery/GCS sinks."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )

    general_data = general_cfg["general"]
    monitoring_data = copy.deepcopy(general_cfg["model_monitoring"])

    # Dynamically bind target_endpoint, target_dataset_query, or target_dataset_uri from upstream slot output!
    target_uri = (serving_target.uri or "").strip()
    window_query = str(
        (serving_target.metadata or {}).get("target_dataset_query") or ""
    ).strip()
    if window_query:
        monitoring_data["target_dataset_query"] = window_query
        monitoring_data["target_dataset_uri"] = None
        monitoring_data["target_endpoint"] = None
    elif "/endpoints/" in target_uri:
        monitoring_data["target_endpoint"] = target_uri
        monitoring_data["target_dataset_uri"] = None
    elif target_uri.startswith(("bq://", "gs://")):
        monitoring_data["target_dataset_uri"] = target_uri
        monitoring_data["target_endpoint"] = None

    resolved_baseline_uri = (baseline_dataset_uri or "").strip()
    if not resolved_baseline_uri:
        cfg_baseline = str(monitoring_data.get("baseline_dataset_uri") or "").strip()
        if cfg_baseline:
            bq_ds = getattr(gcp_cfg, "bq_dataset_id", None) or "ml_dataset"
            resolved_baseline_uri = cfg_baseline.format(
                project_id=gcp_cfg.project_id,
                bq_dataset_id=bq_ds,
            )
            if not resolved_baseline_uri.startswith(("bq://", "gs://")):
                resolved_baseline_uri = f"bq://{resolved_baseline_uri}"

    if resolved_baseline_uri:
        monitoring_data["baseline_dataset_uri"] = resolved_baseline_uri

    # Populate gcs_logs_uri default under data_bucket if not explicitly overridden
    if not monitoring_data.get("gcs_logs_uri"):
        bucket_clean = gcp_cfg.data_bucket.removeprefix("gs://").rstrip("/")
        monitoring_data["gcs_logs_uri"] = f"gs://{bucket_clean}/monitoring-logs"

    model_ref_fields = set(mdk.config.ModelReferenceConfig.model_fields.keys())
    model_ref_data = {
        k: v for k, v in general_data.items() if k in model_ref_fields
    }
    model_ref_data["deployment_environment"] = gcp_cfg.deployment_environment
    monitoring_data["model_reference_config"] = model_ref_data

    mon_app_cfg = MonitoringAppConfig(
        gcp=gcp_cfg,
        monitoring=ModelMonitoringConfig(**monitoring_data),
        environment=gcp_cfg.deployment_environment,
    )

    channels: list[str] = []
    if gcp_cfg.retrain_notification_channel:
        channels.append(gcp_cfg.retrain_notification_channel)
    else:
        try:
            cr_cfg = mdk.config.readCloudResourcesConfig(gcp_cfg.data_bucket)
            ch = cr_cfg.get("retrain_notification_channel")
            if ch:
                channels.append(str(ch))
        except Exception as exc:
            logger.debug("No cloud-resources.yaml notification channel found: %s", exc)

    provider = VertexAIMonitoringProvider(config=mon_app_cfg)
    result = provider.set_up_monitoring(
        baseline_dataset_uri=resolved_baseline_uri,
        notification_channels=channels,
    )

    job_uri, schedule_uri = (
        result if isinstance(result, tuple) else (str(result), None)
    )
    monitoring_job.uri = job_uri or "not-created"
    monitoring_schedule.uri = schedule_uri or "not-created"
    logger.info(
        "Configured Vertex AI Model Monitoring v2 | job=%s | schedule=%s | channels=%s",
        monitoring_job.uri,
        monitoring_schedule.uri,
        channels,
    )
