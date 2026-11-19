"""Composable `preprocess` slot: chronological BigQuery split + Spark-3.5-compatible GCS Parquet export."""

import logging
import os
import pathlib
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from google.cloud import bigquery
from kfp import dsl
from kfp.dsl import Dataset, Output, OutputPath

import mdk.config
import mdk.util.framework
import mdk.util.storage
from mdk.data.db import validate_bq_table_identifier
from mdk.data.feature_store import FeatureContract, attach_kfp_dataset_lineage
from mdk.spark.models import validate_gcs_uri, validate_sql_column_identifier

logger = logging.getLogger(__name__)

_VALID_EXPORT_SPLITS = frozenset({"test", "val", "train", "all"})


@dsl.component(
    target_image=mdk.util.framework.getTargetImage(__file__, "preprocess")
)
def preprocess(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    curated_bq_table: str,
    train_dataset: Output[Dataset],
    val_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    exported_dataset_uri: OutputPath(str),
):
    """Reads curated BigQuery data, performs a zero-leakage chronological split, and exports Parquet to GCS."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )
    prep_cfg = general_cfg["preprocessing"]
    model_name = str(general_cfg.get("general", {}).get("model_name") or "model")

    format_vars = {
        "project_id": gcp_cfg.project_id,
        "bq_dataset_id": gcp_cfg.bq_dataset_id,
        "data_bucket": gcp_cfg.data_bucket.removeprefix("gs://").strip().rstrip("/"),
        "model_name": model_name,
    }

    raw_source = str(curated_bq_table or "").strip() or str(prep_cfg["source_bq_table"]).format(
        **format_vars
    )
    source_table = validate_bq_table_identifier(raw_source.removeprefix("bq://"))

    timestamp_col = validate_sql_column_identifier(prep_cfg["timestamp_column"], field_name="timestamp_column")
    target_col = validate_sql_column_identifier(prep_cfg["target_column"], field_name="target_column")
    id_cols = [
        validate_sql_column_identifier(c, field_name="id_columns")
        for c in list(prep_cfg.get("id_columns", []))
    ]
    numeric_cols = [
        validate_sql_column_identifier(c, field_name="numeric_features")
        for c in list(prep_cfg["numeric_features"])
    ]
    categorical_cols = [
        validate_sql_column_identifier(c, field_name="categorical_features")
        for c in list(prep_cfg["categorical_features"])
    ]

    selected_cols = id_cols + [timestamp_col] + numeric_cols + categorical_cols + [target_col]
    cols_sql = ", ".join(f"`{c}`" for c in selected_cols)
    query = f"SELECT {cols_sql} FROM `{source_table}` WHERE `{target_col}` IS NOT NULL"

    bq_client = bigquery.Client(project=gcp_cfg.project_id)
    df = bq_client.query(query).to_dataframe()
    if df.empty:
        raise ValueError(f"Curated BigQuery table '{source_table}' returned 0 rows.")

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

    resolved_general_cfg = dict(general_cfg)
    resolved_prep = dict(prep_cfg)
    resolved_prep["source_bq_table"] = source_table
    resolved_general_cfg["preprocessing"] = resolved_prep
    contract = FeatureContract.from_general_config(
        resolved_general_cfg,
        default_project_id=gcp_cfg.project_id,
        default_dataset_id=gcp_cfg.bq_dataset_id,
    )

    for split_name, (artifact, frame) in (
        ("train", (train_dataset, train_df)),
        ("val", (val_dataset, val_df)),
        ("test", (test_dataset, test_df)),
    ):
        out_path = pathlib.Path(artifact.path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out_path, index=False)
        attach_kfp_dataset_lineage(
            kfp_dataset=artifact,
            contract=contract,
            row_count=len(frame),
            extra_metadata={"split": split_name, "slot_template": "bq_tabular_export"},
        )

    export_split = str(prep_cfg.get("export_split", "test")).strip().lower()
    if export_split not in _VALID_EXPORT_SPLITS:
        raise ValueError(
            f"Unsupported preprocessing.export_split='{export_split}'. "
            f"Must be one of {sorted(_VALID_EXPORT_SPLITS)}."
        )
    split_lookup = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "all": df,
    }
    export_df = split_lookup[export_split]

    raw_export_uri = str(
        prep_cfg.get("export_gcs_uri")
        or f"gs://{{data_bucket}}/spark_exports/{{model_name}}/{export_split}/data.parquet"
    ).format(**format_vars)
    export_uri = validate_gcs_uri(raw_export_uri, field_name="preprocessing.export_gcs_uri")

    # Coerce timestamps to microsecond precision (`timestamp[us]`) so Apache Spark 3.5 can read
    # Parquet files natively without `Illegal Parquet type: INT64 (TIMESTAMP(NANOS,true))`.
    arrow_table = pa.Table.from_pandas(export_df, preserve_index=False)
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp_file:
        tmp_parquet_path = tmp_file.name
    try:
        pq.write_table(
            arrow_table,
            tmp_parquet_path,
            coerce_timestamps="us",
            allow_truncated_timestamps=True,
        )
        mdk.util.storage.upload(tmp_parquet_path, export_uri)
    finally:
        if os.path.exists(tmp_parquet_path):
            os.remove(tmp_parquet_path)

    uri_out = pathlib.Path(exported_dataset_uri)
    uri_out.parent.mkdir(parents=True, exist_ok=True)
    uri_out.write_text(export_uri, encoding="utf-8")
    logger.info(
        "Chronological split complete (train=%d, val=%d, test=%d) | exported '%s' (%d rows) to %s",
        len(train_df),
        len(val_df),
        len(test_df),
        export_split,
        len(export_df),
        export_uri,
    )
