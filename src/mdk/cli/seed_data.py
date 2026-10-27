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

"""`mdk seed-data` CLI command for seeding baseline Logistics Shipment Delay tables in BigQuery."""

from __future__ import annotations

import logging
from typing import Any

from google.cloud import bigquery

import mdk.config
from mdk.data.db import validate_bq_table_identifier
from mdk.demo.shipment_generator import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    generate_baseline_shipments,
)
from mdk.util.framework import ModelPaths, get_repo_root

logger = logging.getLogger(__name__)


def _format_table_id(template_str: str, project_id: str, bq_dataset_id: str = "ml_dataset") -> str:
    formatted = (
        template_str.removeprefix("bq://")
        .format(project_id=project_id, bq_dataset_id=bq_dataset_id)
        .strip()
    )
    return validate_bq_table_identifier(formatted)


def seed_data(
    model: str = "shipment_delay_demo",
    environment: str = "dev",
    rows: int = 6000,
    bq_dataset_id: str = "ml_dataset",
) -> dict[str, Any]:
    """Generates synthetic baseline shipment records and writes BigQuery training + baseline tables."""
    repo_root = get_repo_root()
    paths = ModelPaths(repo_root / "models" / model)

    gcp_cfg = mdk.config.GCPConfig(**mdk.config.readYAMLConfig(paths.get_gcp_config(environment)))
    raw_cfg = mdk.config.readAndMergeYAMLConfig(paths.get_general_config(), environment)
    prep_cfg = raw_cfg.get("preprocessing", {})

    train_table = _format_table_id(
        prep_cfg["source_bq_table"], gcp_cfg.project_id, bq_dataset_id
    )
    baseline_table = _format_table_id(
        prep_cfg["baseline_bq_table"], gcp_cfg.project_id, bq_dataset_id
    )

    df = generate_baseline_shipments(n_rows=rows, seed=42)
    baseline_features_df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    client = bigquery.Client(project=gcp_cfg.project_id, location=gcp_cfg.region)
    truncate_cfg = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )

    logger.info("Loading %d baseline training rows into %s ...", len(df), train_table)
    client.load_table_from_dataframe(df, train_table, job_config=truncate_cfg).result()

    logger.info(
        "Loading %d feature baseline rows into %s ...",
        len(baseline_features_df),
        baseline_table,
    )
    client.load_table_from_dataframe(
        baseline_features_df, baseline_table, job_config=truncate_cfg
    ).result()

    logger.info("✓ Seeded baseline BigQuery tables for '%s' (%s).", model, environment)
    return {
        "model": model,
        "environment": environment,
        "rows": len(df),
        "train_table": train_table,
        "baseline_table": baseline_table,
    }
