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

"""This module provides database-related convenience functions."""

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

BQ_TABLE_ID_PATTERN = re.compile(
    r"^[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+){1,2}$"
)


def validate_bq_table_identifier(table_id: str) -> str:
    """Validates a BigQuery table identifier (<project>.<dataset>.<table> or <dataset>.<table>)."""
    cleaned = table_id.removeprefix("bq://").strip()
    if not BQ_TABLE_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"Invalid BigQuery table identifier '{table_id}'. "
            "Expected '<project>.<dataset>.<table>' or '<dataset>.<table>' containing only "
            "alphanumeric characters, underscores, and hyphens."
        )
    return cleaned


def getDataframeFromBigQuery(
    client,
    uri: str,
) -> pd.DataFrame:
    """Given a URI beginning with bq://, safely select rows from the validated table."""
    scheme = "bq://"
    if not uri.startswith(scheme):
        raise ValueError(f"Expected uri to begin with {scheme}")
    table = validate_bq_table_identifier(uri.removeprefix(scheme))

    sql = f"SELECT * FROM `{table}`"
    logger.info(sql)
    df = client.query_and_wait(sql).to_dataframe()
    return df


def getDataFrameFromFeatureStore(
    feature_group_id: str,
    read_instances_uri: str,
    project_id: str,
    region: str,
) -> pd.DataFrame:
    """Fetches feature data from Vertex AI Feature Store using a Point-in-Time lookup."""
    import bigframes.pandas as bpd
    from vertexai.resources.preview.feature_store import FeatureGroup, offline_store

    logger.info(
        f"Starting historical feature fetch from Feature Group: {feature_group_id}"
    )

    bpd.options.bigquery.project = project_id
    bpd.options.bigquery.location = region

    table_id = validate_bq_table_identifier(read_instances_uri)
    entity_df = bpd.read_gbq(table_id)
    entity_df["feature_timestamp"] = bpd.to_datetime(entity_df["feature_timestamp"])

    fg = FeatureGroup(feature_group_id)
    features_to_fetch = [f.name for f in fg.list_features()]
    feature_string_list = [
        f"{project_id}.{feature_group_id}.{feature_name}"
        for feature_name in features_to_fetch
    ]

    training_bdf = offline_store.fetch_historical_feature_values(
        entity_df=entity_df, features=feature_string_list, location=region
    )
    return training_bdf.to_pandas()
