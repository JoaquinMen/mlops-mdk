#!/usr/bin/env python3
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

"""Demo script: Seed synthetic baseline Logistics Shipment Delay tables in BigQuery.

Usage:
    uv run python scripts/seed_data.py --model shipment_delay_demo --env dev --rows 6000
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Any

# Ensure repository root is importable when executed as `python scripts/seed_data.py`
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from google.cloud import bigquery  # noqa: E402

import mdk.config  # noqa: E402
from mdk.data.db import validate_bq_table_identifier  # noqa: E402
from mdk.util.framework import ModelPaths, get_repo_root  # noqa: E402
from scripts.shipment_generator import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    generate_baseline_shipments,
)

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

    unlabeled_batch_table: str | None = None
    batch_input_uri = str(raw_cfg.get("batch_prediction", {}).get("input_uri") or "").strip()
    if batch_input_uri.startswith("bq://"):
        unlabeled_batch_table = _format_table_id(
            batch_input_uri, gcp_cfg.project_id, bq_dataset_id
        )
        target_col = str(prep_cfg.get("target_column") or "is_delayed")
        unlabeled_df = df.drop(columns=[target_col], errors="ignore").copy()
        logger.info(
            "Loading %d unlabeled batch input rows into %s ...",
            len(unlabeled_df),
            unlabeled_batch_table,
        )
        client.load_table_from_dataframe(
            unlabeled_df, unlabeled_batch_table, job_config=truncate_cfg
        ).result()

    logger.info("✓ Seeded baseline BigQuery tables for '%s' (%s).", model, environment)
    result: dict[str, Any] = {
        "model": model,
        "environment": environment,
        "rows": len(df),
        "train_table": train_table,
        "baseline_table": baseline_table,
    }
    if unlabeled_batch_table:
        result["unlabeled_batch_table"] = unlabeled_batch_table
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic baseline Logistics Shipment Delay tables in BigQuery."
    )
    parser.add_argument(
        "--model",
        "-m",
        default="shipment_delay_demo",
        help="Model instance name under models/ (default: shipment_delay_demo).",
    )
    parser.add_argument(
        "--environment",
        "--env",
        "-e",
        dest="environment",
        default="dev",
        help="Target environment name (default: dev).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6000,
        help="Number of baseline shipment records to seed (default: 6000).",
    )
    parser.add_argument(
        "--bq-dataset-id",
        default="ml_dataset",
        help="Target BigQuery dataset ID (default: ml_dataset).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    args = parse_args(argv)
    seed_data(
        model=args.model,
        environment=args.environment,
        rows=args.rows,
        bq_dataset_id=args.bq_dataset_id,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
