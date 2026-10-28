variable "project_id" {
  description = "Target Google Cloud project ID for single-project MDK Lite + Continuous Training."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Vertex AI, Artifact Registry, BigQuery, and Cloud Run."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Logical deployment environment (dev, stage, prod)."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "stage", "prod"], var.environment)
    error_message = "environment must be one of: dev, stage, prod."
  }
}

variable "bigquery_dataset_id" {
  description = "BigQuery dataset ID storing training, baseline, and serving feature tables."
  type        = string
  default     = "ml_dataset"
}

variable "docker_repo_id" {
  description = "Artifact Registry Docker repository ID for pipeline and serving containers."
  type        = string
  default     = "ml-pipelines-repo"
}

variable "kfp_repo_id" {
  description = "Artifact Registry KFP repository ID for versioned Kubeflow pipeline templates."
  type        = string
  default     = "kfp-pipelines-repo"
}

variable "ct_service_image" {
  description = "Container image URI for the Cloud Run Continuous Training submission service."
  type        = string
  default     = ""
}

variable "ct_cooldown_minutes" {
  description = "Minimum cooldown window (minutes) between drift-triggered retraining runs per ModelMonitor."
  type        = number
  default     = 30
}

variable "ct_ingress" {
  description = "Cloud Run ingress policy for ct-submission-service (defaults to INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER to satisfy Argolis/enterprise constraints/run.allowedIngress while allowing same-project Pub/Sub push)."
  type        = string
  default     = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"
}

variable "github_repository" {
  description = "GitHub repository (owner/repo) trusted to trigger Vertex AI Retraining Pipelines via Workload Identity Federation."
  type        = string
  default     = "JoaquinMen/mlops-mdk"
}

variable "feature_store_config" {
  description = "Native Vertex AI Feature Store (BigQuery-backed FeatureGroup + optional FeatureOnlineStore) configuration (ADR-006 / GOV-02)."
  type = object({
    enabled               = optional(bool, true)
    feature_group_id      = optional(string, "shipment_delays_fg")
    source_table_id       = optional(string, "shipment_delays_train")
    entity_id_columns     = optional(list(string), ["shipment_id"])
    feature_names         = optional(list(string), ["distance_miles", "package_weight_lbs", "weather_severity_index", "hub_utilization_pct", "carrier_tier", "origin_region", "destination_region"])
    enable_online_store   = optional(bool, false)
    online_store_name     = optional(string, "mdk_shipment_online_store")
    feature_view_id       = optional(string, "shipment_delays_fv")
    online_sync_cron      = optional(string, "0 * * * *")
    create_seed_bq_table  = optional(bool, true)
    feature_timestamp_col = optional(string, "dispatch_timestamp")
  })
  default = {}
}

