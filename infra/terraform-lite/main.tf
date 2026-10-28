resource "google_project_service" "apis" {
  for_each           = toset(local.required_apis)
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

data "google_project" "current" {
  project_id = var.project_id
  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository" "docker_repo" {
  project       = var.project_id
  location      = var.region
  repository_id = var.docker_repo_id
  description   = "MDK Docker container images (standard KFP runtime, tabular-serving, ct-submission-service)"
  format        = "DOCKER"
  labels        = local.common_labels

  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository" "kfp_repo" {
  project       = var.project_id
  location      = var.region
  repository_id = var.kfp_repo_id
  description   = "MDK Kubeflow Pipelines v2 compiled template registry"
  format        = "KFP"
  labels        = local.common_labels

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket" "data_bucket" {
  project                     = var.project_id
  name                        = local.data_bucket_name
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  depends_on = [google_project_service.apis]
}

resource "google_bigquery_dataset" "ml_dataset" {
  project     = var.project_id
  dataset_id  = var.bigquery_dataset_id
  location    = var.region
  description = "MDK feature store, training tables, monitoring baselines, and serving logs"
  labels      = local.common_labels

  depends_on = [google_project_service.apis]
}

resource "google_service_account" "pipeline_sa" {
  project      = var.project_id
  account_id   = "mdk-pipeline-${var.environment}-sa"
  display_name = "MDK Vertex AI Pipeline Runner (${var.environment})"

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "pipeline_sa_project_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/bigquery.dataEditor",
    "roles/bigquery.jobUser",
    "roles/artifactregistry.reader",
    "roles/artifactregistry.writer",
    "roles/cloudbuild.builds.editor",
    "roles/iam.serviceAccountUser",
    "roles/logging.logWriter",
    "roles/serviceusage.serviceUsageConsumer",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

data "google_client_openid_userinfo" "current" {}

resource "google_project_iam_member" "deployer_wif_admin" {
  project = var.project_id
  role    = "roles/iam.workloadIdentityPoolAdmin"
  member  = can(regex("gserviceaccount\\.com$", data.google_client_openid_userinfo.current.email)) ? "serviceAccount:${data.google_client_openid_userinfo.current.email}" : "user:${data.google_client_openid_userinfo.current.email}"
}

resource "google_iam_workload_identity_pool" "github_pool" {
  project                   = var.project_id
  workload_identity_pool_id = "github-actions-${var.environment}-pool"
  display_name              = "GitHub Actions OIDC Pool (${var.environment})"
  description               = "Keyless Workload Identity Federation pool for GitHub Actions MLOps triggers"

  depends_on = [
    google_project_service.apis,
    google_project_iam_member.deployer_wif_admin,
  ]
}

resource "google_iam_workload_identity_pool_provider" "github_provider" {
  project                            = var.project_id
  workload_identity_pool_id          = google_iam_workload_identity_pool.github_pool.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-oidc"
  display_name                       = "GitHub Actions OIDC Provider"
  attribute_condition                = "assertion.repository == '${var.github_repository}'"
  attribute_mapping = {
    "google.subject"             = "assertion.sub"
    "attribute.actor"            = "assertion.actor"
    "attribute.repository"       = "assertion.repository"
    "attribute.repository_owner" = "assertion.repository_owner"
  }
  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_project_iam_member" "github_wif_impersonation" {
  for_each = toset([
    "roles/iam.workloadIdentityUser",
    "roles/iam.serviceAccountTokenCreator",
  ])
  project = var.project_id
  role    = each.value
  member  = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github_pool.name}/attribute.repository/${var.github_repository}"
}

resource "google_storage_bucket_iam_member" "pipeline_sa_bucket_admin" {
  bucket = google_storage_bucket.data_bucket.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_storage_bucket_iam_member" "pipeline_sa_bucket_reader" {
  bucket = google_storage_bucket.data_bucket.name
  role   = "roles/storage.legacyBucketReader"
  member = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_storage_bucket_object" "cloud_resources_manifest" {
  name         = "config/${var.environment}/cloud-resources.yaml"
  bucket       = google_storage_bucket.data_bucket.name
  content_type = "application/x-yaml"
  content = yamlencode({
    project_id                  = var.project_id
    region                      = var.region
    deployment_environment      = var.environment
    pipeline_service_account    = google_service_account.pipeline_sa.email
    data_bucket                 = google_storage_bucket.data_bucket.name
    pipeline_staging_dir        = local.pipeline_staging_dir
    artifact_registry_repo      = local.docker_repo_uri
    kfp_artifact_registry_repo  = local.kfp_repo_uri
    bigquery_dataset_id         = google_bigquery_dataset.ml_dataset.dataset_id
    retrain_notification_channel = google_monitoring_notification_channel.retrain_alerts.name
    ct_submission_service_uri   = google_cloud_run_v2_service.ct_submission_service.uri
    feature_store = {
      enabled          = var.feature_store_config.enabled
      feature_group_id = var.feature_store_config.feature_group_id
      source_bq_uri    = "bq://${var.project_id}.${google_bigquery_dataset.ml_dataset.dataset_id}.${var.feature_store_config.source_table_id}"
    }
  })
}
