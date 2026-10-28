output "project_id" {
  description = "Provisioned Google Cloud project ID."
  value       = var.project_id
}

output "region" {
  description = "Provisioned Google Cloud region."
  value       = var.region
}

output "pipeline_service_account" {
  description = "Service account email used to execute Vertex AI Pipelines and schedules."
  value       = google_service_account.pipeline_sa.email
}

output "data_bucket" {
  description = "GCS bucket storing pipeline staging artifacts, compiled specs, and retraining configs."
  value       = google_storage_bucket.data_bucket.name
}

output "pipeline_staging_dir" {
  description = "Vertex AI Pipelines root staging URI."
  value       = local.pipeline_staging_dir
}

output "artifact_registry_repo" {
  description = "Artifact Registry Docker repository URI."
  value       = local.docker_repo_uri
}

output "kfp_artifact_registry_repo" {
  description = "Artifact Registry KFP template repository URI."
  value       = local.kfp_repo_uri
}

output "bigquery_dataset_id" {
  description = "BigQuery dataset ID for ML features and monitoring baselines."
  value       = google_bigquery_dataset.ml_dataset.dataset_id
}

output "retrain_notification_channel" {
  description = "Cloud Monitoring Pub/Sub notification channel resource name wired to Model Monitoring v2."
  value       = google_monitoring_notification_channel.retrain_alerts.name
}

output "ct_submission_service_uri" {
  description = "Authenticated Cloud Run Continuous Training submission service URL."
  value       = google_cloud_run_v2_service.ct_submission_service.uri
}

output "github_workload_identity_provider" {
  description = "Workload Identity Federation provider resource name for GitHub Actions OIDC."
  value       = google_iam_workload_identity_pool_provider.github_provider.name
}

output "feature_group_id" {
  description = "Provisioned Vertex AI FeatureGroup ID (zero-copy over BigQuery)."
  value       = var.feature_store_config.enabled ? google_vertex_ai_feature_group.mdk_feature_group[0].name : ""
}

output "feature_store_bq_source_uri" {
  description = "Underlying BigQuery source URI backing the Vertex AI FeatureGroup."
  value       = "bq://${var.project_id}.${google_bigquery_dataset.ml_dataset.dataset_id}.${var.feature_store_config.source_table_id}"
}

output "feature_online_store_name" {
  description = "Optional Vertex AI FeatureOnlineStore name when enable_online_store = true."
  value       = var.feature_store_config.enabled && var.feature_store_config.enable_online_store ? google_vertex_ai_feature_online_store.mdk_online_store[0].name : ""
}

