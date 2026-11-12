"""Domain-agnostic Vertex AI BatchPredictionJob orchestration and BigQuery consolidation."""

from mdk.model.batch.models import (
    BatchPredictionAppConfig,
    BatchPredictionConfig,
    BatchPredictionResult,
)
from mdk.model.batch.runner import run_batch_prediction_and_consolidate

__all__ = [
    "BatchPredictionAppConfig",
    "BatchPredictionConfig",
    "BatchPredictionResult",
    "run_batch_prediction_and_consolidate",
]
