"""Self-contained PySpark Stage 1 dataset curation job for Dataproc Serverless.

Reads a BigQuery source table via the BigQuery Storage Read API, drops null targets/timestamps,
applies YAML-driven numeric range filters, optional deduplication, optional trailing lookback window,
and optional stratified class cap, then writes the curated dataset back to BigQuery (`direct` write).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import re
import sys
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

_COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_TABLE_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_$-]+$")


def validate_column_name(name: str) -> str:
    cleaned = str(name).strip()
    if not _COL_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe column identifier: '{name}'")
    return cleaned


def validate_table_name(table: str) -> str:
    cleaned = str(table).strip().removeprefix("bq://")
    if not _TABLE_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe BigQuery table identifier: '{table}'")
    return cleaned


def build_numeric_filter_specs(
    numeric_filters_json: str,
) -> list[tuple[str, float | None, float | None]]:
    """Parses and validates JSON numeric range bounds into `(col, min_val, max_val)` tuples."""
    raw = json.loads(numeric_filters_json or "{}")
    if not isinstance(raw, dict):
        raise ValueError("numeric_filters_json must decode to a JSON object.")
    specs: list[tuple[str, float | None, float | None]] = []
    for col, bounds in raw.items():
        safe_col = validate_column_name(col)
        if not isinstance(bounds, dict):
            raise ValueError(f"Filter bounds for '{safe_col}' must be an object.")
        min_raw = bounds.get("min")
        max_raw = bounds.get("max")
        min_val = float(min_raw) if min_raw is not None else None
        max_val = float(max_raw) if max_raw is not None else None
        for bval in (min_val, max_val):
            if bval is not None and not math.isfinite(bval):
                raise ValueError(f"Non-finite filter bound for '{safe_col}'.")
        if min_val is not None and max_val is not None and min_val > max_val:
            raise ValueError(f"Filter min > max for '{safe_col}'.")
        specs.append((safe_col, min_val, max_val))
    return specs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataproc Serverless Stage 1 curation job.")
    parser.add_argument("--source-table", required=True)
    parser.add_argument("--curated-table", required=True)
    parser.add_argument("--timestamp-column", required=True)
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--id-columns-json", default="[]")
    parser.add_argument("--numeric-filters-json", default="{}")
    parser.add_argument("--deduplicate", default="true")
    parser.add_argument("--lookback-days", default="")
    parser.add_argument("--max-rows-per-class", default="")
    return parser.parse_args(argv)


def run_curation_job(args: argparse.Namespace) -> None:
    """Executes distributed BigQuery curation on Dataproc Serverless."""
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    source_table = validate_table_name(args.source_table)
    curated_table = validate_table_name(args.curated_table)
    ts_col = validate_column_name(args.timestamp_column)
    target_col = validate_column_name(args.target_column)
    id_cols = [validate_column_name(c) for c in json.loads(args.id_columns_json or "[]")]
    filter_specs = build_numeric_filter_specs(args.numeric_filters_json)
    deduplicate = str(args.deduplicate).strip().lower() == "true"
    lookback_days = int(args.lookback_days) if str(args.lookback_days).strip() else None
    max_rows_per_class = (
        int(args.max_rows_per_class) if str(args.max_rows_per_class).strip() else None
    )

    spark = SparkSession.builder.appName("mdk-spark-curate").getOrCreate()
    try:
        logger.info("Reading raw BigQuery table via Storage Read API: %s", source_table)
        df = spark.read.format("bigquery").option("table", source_table).load()
        raw_count = df.count()
        logger.info("Loaded %d raw rows from %s", raw_count, source_table)

        # Event filtering: drop null targets & timestamps and enforce configured numeric ranges
        df = df.filter(F.col(target_col).isNotNull() & F.col(ts_col).isNotNull())
        for col_name, min_val, max_val in filter_specs:
            if min_val is not None:
                df = df.filter(F.col(col_name) >= F.lit(min_val))
            if max_val is not None:
                df = df.filter(F.col(col_name) <= F.lit(max_val))

        # Deduplicate by entity ID columns keeping the latest timestamp
        if deduplicate and id_cols:
            dedup_window = Window.partitionBy(*[F.col(c) for c in id_cols]).orderBy(
                F.col(ts_col).desc()
            )
            df = (
                df.withColumn("_mdk_dedup_rn", F.row_number().over(dedup_window))
                .filter(F.col("_mdk_dedup_rn") == 1)
                .drop("_mdk_dedup_rn")
            )

        # Optional trailing lookback window relative to MAX(timestamp_column)
        if lookback_days is not None and lookback_days > 0:
            max_ts_row: Any = df.agg(F.max(F.col(ts_col)).alias("max_ts")).first()
            max_ts = max_ts_row["max_ts"] if max_ts_row is not None else None
            if max_ts is not None:
                cutoff = max_ts - dt.timedelta(days=lookback_days)
                df = df.filter(F.col(ts_col) >= F.lit(cutoff))
                logger.info("Applied %d-day trailing lookback window (cutoff=%s)", lookback_days, cutoff)

        # Optional deterministic stratified cap per target class
        if max_rows_per_class is not None and max_rows_per_class > 0:
            strat_window = Window.partitionBy(F.col(target_col)).orderBy(F.col(ts_col).desc())
            df = (
                df.withColumn("_mdk_strat_rn", F.row_number().over(strat_window))
                .filter(F.col("_mdk_strat_rn") <= max_rows_per_class)
                .drop("_mdk_strat_rn")
            )

        curated_count = df.count()
        if curated_count == 0:
            raise ValueError(
                f"Curated dataset is empty after filtering '{source_table}' (raw_count={raw_count})."
            )

        logger.info(
            "Writing %d curated rows (dropped %d) to BigQuery table %s via direct write.",
            curated_count,
            raw_count - curated_count,
            curated_table,
        )
        (
            df.write.format("bigquery")
            .option("table", curated_table)
            .option("writeMethod", "direct")
            .mode("overwrite")
            .save()
        )
        logger.info("Successfully wrote curated BigQuery table %s.", curated_table)
    finally:
        spark.stop()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_curation_job(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
