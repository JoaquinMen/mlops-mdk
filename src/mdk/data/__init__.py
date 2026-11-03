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

"""This subpackage groups together MDK functionality related to handling data."""

from mdk.data.dataset_handler import DatasetHandler
from mdk.data.db import (
    getDataframeFromBigQuery,
    getDataFrameFromFeatureStore,
)
from mdk.data.feature_store import (
    FeatureContract,
    FeatureSpec,
    attach_kfp_dataset_lineage,
    build_lineage_metadata,
    build_point_in_time_sql,
    fetch_online_features,
    fetch_point_in_time_training_df,
    get_or_create_feature_group,
)

__all__ = [
    "DatasetHandler",
    "FeatureContract",
    "FeatureSpec",
    "attach_kfp_dataset_lineage",
    "build_lineage_metadata",
    "build_point_in_time_sql",
    "fetch_online_features",
    "fetch_point_in_time_training_df",
    "getDataframeFromBigQuery",
    "getDataFrameFromFeatureStore",
    "get_or_create_feature_group",
]
