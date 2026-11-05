"""Composable `serve` slot module: registers blessed Challenger as `champion` and deploys to Vertex AI Endpoint."""

import json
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

    feature_lineage = {
        k: metrics_summary[k]
        for k in (
            "feature_group_id",
            "source_bq_uri",
            "feature_contract_sha256",
            "point_in_time_correct",
            "dataplex_lineage_enabled",
        )
        if k in metrics_summary
    }
    numeric_metrics = {
        k: float(v)
        for k, v in metrics_summary.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    confidence_metrics = None
    raw_conf_json = metrics_summary.get("confidence_metrics_json")
    if isinstance(raw_conf_json, str) and raw_conf_json:
        try:
            confidence_metrics = json.loads(raw_conf_json)
        except ValueError:
            confidence_metrics = None

    confusion_matrix_payload = None
    raw_cm_json = metrics_summary.get("confusion_matrix_json")
    if isinstance(raw_cm_json, str) and raw_cm_json:
        try:
            confusion_matrix_payload = json.loads(raw_cm_json)
        except ValueError:
            confusion_matrix_payload = None

    try:
        eval_res_name = mdk.model.registry.import_model_evaluation_to_vertex(
            model_resource_name=model_resource_name,
            project_id=reg_cfg.gcp.project_id,
            region=reg_cfg.gcp.region,
            metrics=numeric_metrics,
            pipeline_job_id=pipeline_job_name,
            feature_lineage=feature_lineage,
            confidence_metrics=confidence_metrics,
            confusion_matrix=confusion_matrix_payload,
        )
        if eval_res_name:
            registered_model.metadata["model_evaluation_resource_name"] = eval_res_name
    except Exception as eval_err:
        logger.warning(
            "Best-effort ModelEvaluation import skipped: %s", eval_err, exc_info=True
        )

    try:
        card_uri = mdk.model.registry.upload_model_card(
            artifact_folder_uri=trained_model.uri,
            model_name=reg_cfg.metadata.vertex_mr.model_name,
            model_resource_name=model_resource_name,
            aliases=list(reg_cfg.metadata.vertex_mr.model_version_aliases or ["champion"]),
            metrics=numeric_metrics,
            feature_lineage=feature_lineage,
            pipeline_job_id=pipeline_job_name,
            git_commit=reg_cfg.metadata.expanded_mr.git_commit_hash,
            git_branch=reg_cfg.metadata.expanded_mr.git_branch,
        )
        registered_model.metadata["model_card_uri"] = card_uri
    except Exception as card_err:
        logger.warning(
            "Best-effort Model Card upload skipped: %s", card_err, exc_info=True
        )

    logger.info(
        "Promoted new Champion (%s) and deployed 100%% traffic to Endpoint (%s).",
        model_resource_name,
        endpoint_resource_name,
    )
