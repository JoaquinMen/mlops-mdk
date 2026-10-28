"""Composable `serve` slot module: registers blessed Challenger as `champion` and deploys to Vertex AI Endpoint."""

import logging

from kfp import dsl
from kfp.dsl import Artifact, Input, Metrics, Model, Output

import mdk.config
import mdk.model.deployment
import mdk.model.registry
import mdk.util.framework
from mdk.model.deployment.models import DeploymentAppConfig
from mdk.model.registry.models import RegistryAppConfig

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "serve")
)
def serve(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    trained_model: Input[Model],
    scalar_metrics: Input[Metrics],
    registered_model: Output[Artifact],
    serving_target: Output[Artifact],
):
    """Registers the blessed Challenger in Vertex AI Model Registry (`champion` alias) and updates Online Endpoint."""
    _ = pipeline_config_filename
    reg_cfg = RegistryAppConfig.from_yaml_files(
        gcp_config_path=gcp_config_filename,
        general_config_path=general_config_filename,
    )

    # Resolve relative serving container image (e.g. "tabular-serving:latest") against Artifact Registry
    serving_image = reg_cfg.metadata.vertex_mr.serving_container_image_uri or "tabular-serving:latest"
    if "/" not in serving_image:
        ar_repo = reg_cfg.gcp.artifact_registry_repo.rstrip("/")
        reg_cfg.metadata.vertex_mr.serving_container_image_uri = f"{ar_repo}/{serving_image}"

    if not reg_cfg.metadata.vertex_mr.model_version_aliases:
        reg_cfg.metadata.vertex_mr.model_version_aliases = ["champion"]

    metrics_summary = dict(scalar_metrics.metadata or {})
    model_resource_name = mdk.model.registry.upload_model(
        config=reg_cfg,
        artifact_folder_uri=trained_model.uri,
        performance_metrics_summary=metrics_summary,
        vertex_ai_pipeline_job_run_id=pipeline_job_name,
    )
    registered_model.uri = model_resource_name
    registered_model.metadata["model_resource_name"] = model_resource_name

    dep_cfg = DeploymentAppConfig.from_yaml_files(
        gcp_config_path=gcp_config_filename,
        general_config_path=general_config_filename,
    )
    try:
        endpoint_resource_name = mdk.model.deployment.deploy_model(config=dep_cfg)
    except Exception as deploy_err:
        logger.error(
            "Endpoint deployment failed for %s (%s); rolling back newly uploaded version so un-deployed artifact does not retain @champion alias.",
            model_resource_name,
            deploy_err,
        )
        try:
            from mdk.model.registry.providers.factory import ProviderFactory

            model_ref_fields = set(mdk.config.ModelReferenceConfig.model_fields.keys())
            model_ref_data = dep_cfg.deployment.model_reference_config.model_dump(
                include=model_ref_fields
            )
            uploaded_obj = mdk.model.registry.get_vertex_ai_model_object_for_inference(
                model_reference_config_data=model_ref_data,
                gcp_project_id=reg_cfg.gcp.project_id,
                gcp_region=reg_cfg.gcp.region,
                expanded_model_registry_endpoint=reg_cfg.gcp.expanded_model_registry_endpoint,
            )
            if uploaded_obj is not None:
                reg_provider = ProviderFactory.get_provider(
                    provider_name="vertex",
                    project_id=reg_cfg.gcp.project_id,
                    region=reg_cfg.gcp.region,
                    expanded_model_registry_endpoint=reg_cfg.gcp.expanded_model_registry_endpoint,
                )
                reg_provider.delete_version(uploaded_obj)
        except Exception as rollback_err:
            logger.warning("Best-effort registry rollback encountered an error: %s", rollback_err)
        raise

    serving_target.uri = endpoint_resource_name
    serving_target.metadata["inference_type"] = "real-time"
    serving_target.metadata["endpoint_resource_name"] = endpoint_resource_name

    logger.info(
        "Promoted new Champion (%s) and deployed 100%% traffic to Endpoint (%s).",
        model_resource_name,
        endpoint_resource_name,
    )
