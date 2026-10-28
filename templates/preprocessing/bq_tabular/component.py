"""Composable `preprocess` slot module: BigQuery extraction, missing-value audit, and chronological split."""

import logging
import pathlib

from google.cloud import bigquery
from kfp import dsl
from kfp.dsl import Dataset, Output, OutputPath

import mdk.config
import mdk.util.framework
from mdk.data.db import validate_bq_table_identifier
from mdk.data.feature_store import (
    FeatureContract,
    attach_kfp_dataset_lineage,
    get_or_create_feature_group,
)

logger = logging.getLogger(__name__)


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "preprocess")
)
def preprocess(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    train_dataset: Output[Dataset],
    val_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    baseline_dataset_uri: OutputPath(str),
):
    """Extracts tabular training records from BigQuery and performs a zero-leakage chronological split."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )
    prep_cfg = general_cfg["preprocessing"]

    raw_source_table = prep_cfg["source_bq_table"].format(
        project_id=gcp_cfg.project_id,
        bq_dataset_id=gcp_cfg.bq_dataset_id,
    )
    raw_baseline_table = prep_cfg["baseline_bq_table"].format(
        project_id=gcp_cfg.project_id,
        bq_dataset_id=gcp_cfg.bq_dataset_id,
    )

    source_table = validate_bq_table_identifier(raw_source_table)
    baseline_table = validate_bq_table_identifier(raw_baseline_table)

    timestamp_col = prep_cfg["timestamp_column"]
    target_col = prep_cfg["target_column"]
    id_cols = list(prep_cfg.get("id_columns", []))
    numeric_cols = list(prep_cfg["numeric_features"])
    categorical_cols = list(prep_cfg["categorical_features"])

    selected_cols = id_cols + [timestamp_col] + numeric_cols + categorical_cols + [target_col]
    # Validate column identifiers strictly before SQL construction
    for col in selected_cols:
        if not col.replace("_", "").isalnum():
            raise ValueError(f"Unsafe BigQuery column identifier: '{col}'")

    cols_sql = ", ".join(f"`{c}`" for c in selected_cols)
    query = f"SELECT {cols_sql} FROM `{source_table}` WHERE `{target_col}` IS NOT NULL"

    bq_client = bigquery.Client(project=gcp_cfg.project_id)
    df = bq_client.query(query).to_dataframe()
    if df.empty:
        raise ValueError(f"Source BigQuery table '{source_table}' returned 0 rows.")

    # Missing-value frequency analysis (ml-best-practices: log missingness prior to fitting imputers on train)
    missing_counts = df[numeric_cols + categorical_cols].isna().sum().to_dict()
    logger.info("Preprocess row count=%d | feature missing counts=%s", len(df), missing_counts)

    # Sort strictly chronologically to eliminate future-to-past temporal data leakage
    df = df.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)

    rolling_window_rows = prep_cfg.get("rolling_window_rows")
    if (
        rolling_window_rows is not None
        and int(rolling_window_rows) > 0
        and len(df) > int(rolling_window_rows)
    ):
        df = df.tail(int(rolling_window_rows)).reset_index(drop=True)
        logger.info(
            "Applied rolling_window_rows=%d; retained %d most recent chronological records.",
            int(rolling_window_rows),
            len(df),
        )

    n = len(df)
    train_frac = float(prep_cfg.get("train_split", 0.70))
    val_frac = float(prep_cfg.get("val_split", 0.15))

    train_end = int(round(n * train_frac))
    val_end = train_end + int(round(n * val_frac))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    for split_name, (artifact, frame) in (
        ("train", (train_dataset, train_df)),
        ("val", (val_dataset, val_df)),
        ("test", (test_dataset, test_df)),
    ):
        out_path = pathlib.Path(artifact.path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out_path, index=False)

    # Stamp GOV-01 & GOV-02 Feature Store + BigQuery lineage metadata onto KFP Dataset artifacts
    resolved_general_cfg = dict(general_cfg)
    resolved_prep = dict(prep_cfg)
    resolved_prep["source_bq_table"] = source_table
    resolved_general_cfg["preprocessing"] = resolved_prep
    if "feature_store" in general_cfg and isinstance(general_cfg["feature_store"], dict):
        resolved_fs = dict(general_cfg["feature_store"])
        if "source_bq_table" in resolved_fs and isinstance(resolved_fs["source_bq_table"], str):
            resolved_fs["source_bq_table"] = resolved_fs["source_bq_table"].format(
                project_id=gcp_cfg.project_id,
                bq_dataset_id=gcp_cfg.bq_dataset_id,
            )
        resolved_general_cfg["feature_store"] = resolved_fs

    contract = FeatureContract.from_general_config(
        resolved_general_cfg,
        default_project_id=gcp_cfg.project_id,
        default_dataset_id=gcp_cfg.bq_dataset_id,
    )
    if contract.register_feature_group_on_run:
        get_or_create_feature_group(
            contract=contract,
            project_id=gcp_cfg.project_id,
            region=gcp_cfg.region,
        )
    for split_name, (artifact, frame) in (
        ("train", (train_dataset, train_df)),
        ("val", (val_dataset, val_df)),
        ("test", (test_dataset, test_df)),
    ):
        attach_kfp_dataset_lineage(
            kfp_dataset=artifact,
            contract=contract,
            row_count=len(frame),
            extra_metadata={"split": split_name},
        )

    baseline_uri = (
        baseline_table if baseline_table.startswith("bq://") else f"bq://{baseline_table}"
    )
    pathlib.Path(baseline_dataset_uri).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(baseline_dataset_uri).write_text(baseline_uri, encoding="utf-8")
    logger.info(
        "Chronological split complete: train=%d, val=%d, test=%d | baseline=%s",
        len(train_df),
        len(val_df),
        len(test_df),
        baseline_uri,
    )
