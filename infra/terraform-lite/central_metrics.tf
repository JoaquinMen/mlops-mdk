# Central observability: accuracy as a Cloud Monitoring metric.
#
# Every evaluation writes one entry to projects/<project>/logs/aif.mlops.metrics
# (see src/mdk/util/central_metrics.py). This log-based metric turns the ROC AUC in
# those entries into a Cloud Monitoring time series, so the central hub can chart
# accuracy next to latency and errors through its metrics scope, with no collector.

resource "google_logging_metric" "aif_mlops_eval_roc_auc" {
  project     = var.project_id
  name        = "aif_mlops_eval_roc_auc"
  description = "Offline evaluation ROC AUC per model, from aif.mlops.metrics evaluation lines."
  filter      = "logName=\"projects/${var.project_id}/logs/aif.mlops.metrics\" AND jsonPayload.event=\"evaluation\""

  value_extractor = "EXTRACT(jsonPayload.roc_auc)"
  label_extractors = {
    model_name     = "EXTRACT(jsonPayload.model_name)"
    environment    = "EXTRACT(jsonPayload.environment)"
    is_blessed     = "EXTRACT(jsonPayload.is_blessed)"
    source_project = "EXTRACT(jsonPayload.\"aif.source_project_id\")"
  }

  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "DISTRIBUTION"
    unit         = "1"
    display_name = "AIF ML eval ROC AUC"

    labels {
      key        = "model_name"
      value_type = "STRING"
    }
    labels {
      key        = "environment"
      value_type = "STRING"
    }
    labels {
      key        = "is_blessed"
      value_type = "STRING"
    }
    labels {
      key        = "source_project"
      value_type = "STRING"
    }
  }

  bucket_options {
    linear_buckets {
      num_finite_buckets = 100
      width              = 0.01
      offset             = 0
    }
  }

  depends_on = [google_project_service.apis]
}
