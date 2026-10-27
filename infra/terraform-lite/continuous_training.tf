# Event-Driven Continuous Training (CT) Infrastructure:
# Vertex AI Model Monitoring v2 -> Cloud Monitoring Notification Channel -> Pub/Sub -> Authenticated Cloud Run -> Vertex AI PipelineJob

resource "google_project_service_identity" "monitoring_agent" {
  provider = google-beta
  project  = var.project_id
  service  = "monitoring.googleapis.com"

  depends_on = [google_project_service.apis]
}

resource "google_project_service_identity" "aiplatform_agent" {
  provider = google-beta
  project  = var.project_id
  service  = "aiplatform.googleapis.com"

  depends_on = [google_project_service.apis]
}

resource "google_project_service_identity" "pubsub_agent" {
  provider = google-beta
  project  = var.project_id
  service  = "pubsub.googleapis.com"

  depends_on = [google_project_service.apis]
}

resource "google_pubsub_topic" "ct_triggers" {
  project = var.project_id
  name    = "mdk-ct-triggers-${var.environment}"
  labels  = local.common_labels

  depends_on = [google_project_service.apis]
}

# Grant Pub/Sub publisher to Google-managed Cloud Monitoring & Vertex AI Model Monitoring service agents.
# Note: gcp-sa-aiplatform-mm is provisioned lazily by Vertex AI when the first ModelMonitor is created;
# we explicitly list all 3 canonical agent emails and bind the active identities eagerly via Terraform.
locals {
  ct_publisher_service_agents = {
    monitoring_notification = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-monitoring-notification.iam.gserviceaccount.com"
    aiplatform_core         = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-aiplatform.iam.gserviceaccount.com"
    aiplatform_mm           = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-aiplatform-mm.iam.gserviceaccount.com"
  }
}

resource "google_monitoring_notification_channel" "retrain_alerts" {
  project      = var.project_id
  display_name = "MDK Model Monitoring v2 Drift Retraining (${var.environment})"
  type         = "pubsub"

  labels = {
    topic = google_pubsub_topic.ct_triggers.id
  }

  depends_on = [google_pubsub_topic.ct_triggers]
}

# Creating the first Pub/Sub NotificationChannel lazily provisions `gcp-sa-monitoring-notification`;
# bind publisher permissions immediately after channel creation alongside Vertex AI service agents.
resource "google_pubsub_topic_iam_member" "monitoring_and_vertex_publishers" {
  for_each = {
    monitoring_notification = local.ct_publisher_service_agents.monitoring_notification
    monitoring_agent        = "serviceAccount:${google_project_service_identity.monitoring_agent.email}"
    aiplatform_agent        = "serviceAccount:${google_project_service_identity.aiplatform_agent.email}"
  }
  project    = var.project_id
  topic      = google_pubsub_topic.ct_triggers.name
  role       = "roles/pubsub.publisher"
  member     = each.value
  depends_on = [google_monitoring_notification_channel.retrain_alerts]
}

# Grant Vertex AI service agent BigQuery + GCS read access so Model Monitoring v2 can scan baseline/serving tables.
resource "google_project_iam_member" "aiplatform_agent_monitoring_data_roles" {
  for_each = toset([
    "roles/bigquery.dataViewer",
    "roles/bigquery.jobUser",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_project_service_identity.aiplatform_agent.email}"
}

resource "google_storage_bucket_iam_member" "aiplatform_agent_bucket_viewer" {
  bucket = google_storage_bucket.data_bucket.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_project_service_identity.aiplatform_agent.email}"
}

resource "google_service_account" "ct_runner_sa" {
  project      = var.project_id
  account_id   = "mdk-ct-runner-${var.environment}-sa"
  display_name = "MDK Cloud Run Continuous Training Submitter (${var.environment})"

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "ct_runner_aiplatform_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.ct_runner_sa.email}"
}

resource "google_storage_bucket_iam_member" "ct_runner_bucket_viewer" {
  bucket = google_storage_bucket.data_bucket.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.ct_runner_sa.email}"
}

resource "google_service_account_iam_member" "ct_runner_impersonate_pipeline_sa" {
  service_account_id = google_service_account.pipeline_sa.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.ct_runner_sa.email}"
}

resource "google_service_account" "ct_trigger_sa" {
  project      = var.project_id
  account_id   = "mdk-ct-trigger-${var.environment}-sa"
  display_name = "MDK Pub/Sub Push OIDC Invoker (${var.environment})"

  depends_on = [google_project_service.apis]
}

resource "google_service_account_iam_member" "pubsub_mint_oidc_token" {
  service_account_id = google_service_account.ct_trigger_sa.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = "serviceAccount:${google_project_service_identity.pubsub_agent.email}"
}

resource "google_cloud_run_v2_service" "ct_submission_service" {
  project  = var.project_id
  name     = "mdk-ct-submission-${var.environment}"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"
  labels   = local.common_labels

  template {
    service_account = google_service_account.ct_runner_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    containers {
      image = local.effective_ct_image

      ports {
        container_port = 8080
      }

      env {
        name  = "DATA_BUCKET"
        value = google_storage_bucket.data_bucket.name
      }

      env {
        name  = "COOLDOWN_MINUTES"
        value = tostring(var.ct_cooldown_minutes)
      }
    }
  }

  depends_on = [
    google_artifact_registry_repository.docker_repo,
    google_project_iam_member.ct_runner_aiplatform_user,
    google_storage_bucket_iam_member.ct_runner_bucket_viewer,
    google_service_account_iam_member.ct_runner_impersonate_pipeline_sa,
  ]
}

# Strictly authenticated invocation: ONLY `ct_trigger_sa` can invoke Cloud Run (never public).
resource "google_cloud_run_v2_service_iam_member" "ct_push_invoker" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.ct_submission_service.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.ct_trigger_sa.email}"
}

resource "google_pubsub_subscription" "ct_push_subscription" {
  project              = var.project_id
  name                 = "mdk-ct-triggers-push-${var.environment}"
  topic                = google_pubsub_topic.ct_triggers.id
  ack_deadline_seconds = 60
  labels               = local.common_labels

  push_config {
    push_endpoint = "${google_cloud_run_v2_service.ct_submission_service.uri}/pubsub/push"

    oidc_token {
      service_account_email = google_service_account.ct_trigger_sa.email
    }
  }

  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "300s"
  }

  depends_on = [
    google_cloud_run_v2_service_iam_member.ct_push_invoker,
    google_service_account_iam_member.pubsub_mint_oidc_token,
  ]
}
