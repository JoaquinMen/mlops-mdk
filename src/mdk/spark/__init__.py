# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reusable domain-agnostic Dataproc Serverless (Managed Spark) SDK for MDK."""

from mdk.spark.models import (
    NumericRangeFilter,
    SparkBatchConfig,
    SparkBatchResult,
    SparkKpiConfig,
    SparkPreprocessConfig,
    validate_gcs_uri,
    validate_sql_column_identifier,
)
from mdk.spark.runner import (
    build_dataproc_batch_id,
    resolve_subnetwork_uri,
    run_pyspark_batch,
    stage_pyspark_script,
)

__all__ = [
    "NumericRangeFilter",
    "SparkBatchConfig",
    "SparkBatchResult",
    "SparkKpiConfig",
    "SparkPreprocessConfig",
    "build_dataproc_batch_id",
    "resolve_subnetwork_uri",
    "run_pyspark_batch",
    "stage_pyspark_script",
    "validate_gcs_uri",
    "validate_sql_column_identifier",
]
