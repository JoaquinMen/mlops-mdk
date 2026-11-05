resource "google_bigquery_table" "feature_store_source_table" {
  count               = var.feature_store_config.enabled && var.feature_store_config.create_seed_bq_table ? 1 : 0
  project             = var.project_id
  dataset_id          = google_bigquery_dataset.ml_dataset.dataset_id
  table_id            = var.feature_store_config.source_table_id
  deletion_protection = false
  labels              = local.common_labels

  schema = jsonencode(concat(
    [
      for col in var.feature_store_config.entity_id_columns : {
        name = col
        type = "STRING"
        mode = "REQUIRED"
      }
    ],
    [
      {
        name = var.feature_store_config.feature_timestamp_col
        type = "TIMESTAMP"
        mode = "NULLABLE"
      }
    ],
    [
      for feat in var.feature_store_config.features : {
        name = feat.name
        type = feat.bq_type
        mode = "NULLABLE"
      }
    ],
    var.feature_store_config.target_column != null ? [
      {
        name = var.feature_store_config.target_column.name
        type = var.feature_store_config.target_column.bq_type
        mode = "NULLABLE"
      }
    ] : []
  ))
}

resource "google_vertex_ai_feature_group" "mdk_feature_group" {
  count       = var.feature_store_config.enabled ? 1 : 0
  project     = var.project_id
  name        = var.feature_store_config.feature_group_id
  region      = var.region
  description = "MDK BigQuery-backed Vertex AI Feature Group"
  labels      = local.common_labels

  big_query {
    big_query_source {
      input_uri = "bq://${var.project_id}.${google_bigquery_dataset.ml_dataset.dataset_id}.${var.feature_store_config.source_table_id}"
    }
    entity_id_columns = var.feature_store_config.entity_id_columns
    time_series {
      timestamp_column = var.feature_store_config.feature_timestamp_col
    }
  }

  depends_on = [
    google_project_service.apis,
    google_bigquery_dataset.ml_dataset,
    google_bigquery_table.feature_store_source_table,
  ]
}

resource "google_vertex_ai_feature_group_feature" "mdk_features" {
  for_each = var.feature_store_config.enabled ? {
    for feat in var.feature_store_config.features : feat.name => feat
  } : {}
  project       = var.project_id
  name          = each.key
  region        = var.region
  feature_group = google_vertex_ai_feature_group.mdk_feature_group[0].name
  description   = "Feature '${each.key}' (${each.value.bq_type})"
  labels        = local.common_labels
}

resource "google_vertex_ai_feature_online_store" "mdk_online_store" {
  count   = var.feature_store_config.enabled && var.feature_store_config.enable_online_store ? 1 : 0
  project = var.project_id
  name    = "${var.feature_store_config.online_store_name}_${var.environment}"
  region  = var.region
  labels  = local.common_labels

  bigtable {
    auto_scaling {
      min_node_count         = 1
      max_node_count         = 2
      cpu_utilization_target = 50
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_vertex_ai_feature_online_store_featureview" "mdk_feature_view" {
  count                = var.feature_store_config.enabled && var.feature_store_config.enable_online_store ? 1 : 0
  project              = var.project_id
  name                 = var.feature_store_config.feature_view_id
  region               = var.region
  feature_online_store = google_vertex_ai_feature_online_store.mdk_online_store[0].name

  sync_config {
    cron = var.feature_store_config.online_sync_cron
  }

  big_query_source {
    uri               = "bq://${var.project_id}.${google_bigquery_dataset.ml_dataset.dataset_id}.${var.feature_store_config.source_table_id}"
    entity_id_columns = var.feature_store_config.entity_id_columns
  }

  depends_on = [
    google_vertex_ai_feature_group.mdk_feature_group,
    google_vertex_ai_feature_online_store.mdk_online_store,
  ]
}
