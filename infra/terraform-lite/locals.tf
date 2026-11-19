locals {
  required_apis = [
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "bigquery.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "compute.googleapis.com",
    "datalineage.googleapis.com",
    "dataplex.googleapis.com",
    "dataproc.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "pubsub.googleapis.com",
    "run.googleapis.com",
    "storage.googleapis.com",
    "sts.googleapis.com",
  ]

  data_bucket_name     = "${var.project_id}-${var.environment}-mdk-data"
  pipeline_staging_dir = "gs://${local.data_bucket_name}/staging"
  docker_repo_uri      = "${var.region}-docker.pkg.dev/${var.project_id}/${var.docker_repo_id}"
  kfp_repo_uri         = "https://${var.region}-kfp.pkg.dev/${var.project_id}/${var.kfp_repo_id}"
  effective_ct_image   = var.ct_service_image != "" ? var.ct_service_image : "${local.docker_repo_uri}/ct-submission-service:latest"

  common_labels = {
    managed_by  = "terraform"
    framework   = "mdk-lightweight"
    environment = var.environment
  }
}
