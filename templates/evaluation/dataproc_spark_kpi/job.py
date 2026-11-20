"""Self-contained PySpark Stage 3 distributed Pandas KPI job for Dataproc Serverless.

Reads an exported Parquet snapshot from GCS, groups records by YAML-configured dimensions,
runs `applyInPandas` to compute descriptive and operational KPIs in Pandas on Spark executors,
and appends the resulting KPI table to BigQuery (`direct` write, `append` mode).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import sys

import pandas as pd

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


def build_kpi_output_column_specs(
    group_by_cols: list[str],
    numeric_kpi_cols: list[str],
) -> list[tuple[str, str]]:
    """Returns deterministic `(column_name, spark_type)` pairs for `applyInPandas` schema."""
    specs: list[tuple[str, str]] = [
        ("run_id", "string"),
        ("model_name", "string"),
        ("computed_at_ts", "timestamp"),
        ("window_start_ts", "timestamp"),
        ("window_end_ts", "timestamp"),
    ]
    for col in group_by_cols:
        specs.append((validate_column_name(col), "string"))
    specs.extend(
        [
            ("record_count", "long"),
            ("positive_count", "long"),
            ("positive_rate", "double"),
        ]
    )
    for col in numeric_kpi_cols:
        safe_col = validate_column_name(col)
        specs.append((f"{safe_col}_mean", "double"))
        specs.append((f"{safe_col}_p50", "double"))
        specs.append((f"{safe_col}_p95", "double"))
    return specs


def compute_group_kpis(
    pdf: pd.DataFrame,
    *,
    group_by_cols: list[str],
    numeric_kpi_cols: list[str],
    target_col: str,
    timestamp_col: str,
    model_name: str,
    run_id: str,
    computed_at_iso: str,
) -> pd.DataFrame:
    """Computes descriptive and outcome KPIs for one group partition using Pandas."""
    specs = build_kpi_output_column_specs(group_by_cols, numeric_kpi_cols)
    ordered_cols = [name for name, _ in specs]
    if pdf.empty:
        return pd.DataFrame(columns=ordered_cols)

    computed_at = pd.to_datetime(computed_at_iso, utc=True)
    ts_series = pd.to_datetime(pdf[timestamp_col], utc=True, errors="coerce").dropna()
    window_start = ts_series.min() if not ts_series.empty else pd.NaT
    window_end = ts_series.max() if not ts_series.empty else pd.NaT

    target_numeric = pd.to_numeric(pdf[target_col], errors="coerce").fillna(0.0)
    record_count = int(len(pdf))
    positive_count = int((target_numeric > 0).sum())
    positive_rate = float(positive_count / record_count) if record_count > 0 else 0.0

    row: dict[str, object] = {
        "run_id": str(run_id),
        "model_name": str(model_name),
        "computed_at_ts": computed_at,
        "window_start_ts": window_start,
        "window_end_ts": window_end,
        "record_count": record_count,
        "positive_count": positive_count,
        "positive_rate": round(positive_rate, 6),
    }
    for col in group_by_cols:
        val = pdf[col].iloc[0]
        row[col] = "" if pd.isna(val) else str(val)

    for col in numeric_kpi_cols:
        vals = pd.to_numeric(pdf[col], errors="coerce").dropna()
        if vals.empty:
            row[f"{col}_mean"] = float("nan")
            row[f"{col}_p50"] = float("nan")
            row[f"{col}_p95"] = float("nan")
        else:
            row[f"{col}_mean"] = round(float(vals.mean()), 6)
            row[f"{col}_p50"] = round(float(vals.quantile(0.50)), 6)
            row[f"{col}_p95"] = round(float(vals.quantile(0.95)), 6)

    return pd.DataFrame([row], columns=ordered_cols)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataproc Serverless Stage 3 Pandas KPI job.")
    parser.add_argument("--input-gcs-uri", required=True)
    parser.add_argument("--output-kpi-table", required=True)
    parser.add_argument("--group-by-columns-json", required=True)
    parser.add_argument("--numeric-kpi-columns-json", default="[]")
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--timestamp-column", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args(argv)


def run_kpi_job(args: argparse.Namespace) -> None:
    """Executes distributed Pandas KPI aggregation on Dataproc Serverless and appends to BigQuery."""
    from pyspark.sql import SparkSession
    from pyspark.sql import types as T

    input_uri = str(args.input_gcs_uri).strip()
    if not input_uri.startswith("gs://"):
        raise ValueError(f"input_gcs_uri must start with gs://; got '{input_uri}'")
    output_table = validate_table_name(args.output_kpi_table)
    group_by_cols = [validate_column_name(c) for c in json.loads(args.group_by_columns_json)]
    if not group_by_cols:
        raise ValueError("group_by_columns must contain at least one column.")
    numeric_kpi_cols = [
        validate_column_name(c) for c in json.loads(args.numeric_kpi_columns_json or "[]")
    ]
    target_col = validate_column_name(args.target_column)
    ts_col = validate_column_name(args.timestamp_column)
    model_name = str(args.model_name).strip()
    run_id = str(args.run_id).strip()
    computed_at_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    type_map = {
        "string": T.StringType(),
        "timestamp": T.TimestampType(),
        "long": T.LongType(),
        "double": T.DoubleType(),
    }
    schema_specs = build_kpi_output_column_specs(group_by_cols, numeric_kpi_cols)
    output_schema = T.StructType(
        [T.StructField(col_name, type_map[col_type], nullable=True) for col_name, col_type in schema_specs]
    )

    spark = SparkSession.builder.appName("mdk-spark-kpi").getOrCreate()
    try:
        logger.info("Reading exported Parquet dataset from %s", input_uri)
        df = spark.read.parquet(input_uri)
        required_cols = list(dict.fromkeys(group_by_cols + numeric_kpi_cols + [target_col, ts_col]))
        df = df.select(*required_cols)

        def _compute_partition_kpis(pdf: pd.DataFrame) -> pd.DataFrame:
            return compute_group_kpis(
                pdf,
                group_by_cols=group_by_cols,
                numeric_kpi_cols=numeric_kpi_cols,
                target_col=target_col,
                timestamp_col=ts_col,
                model_name=model_name,
                run_id=run_id,
                computed_at_iso=computed_at_iso,
            )

        kpi_df = df.groupBy(*group_by_cols).applyInPandas(_compute_partition_kpis, schema=output_schema)
        kpi_count = kpi_df.count()
        if kpi_count == 0:
            raise ValueError(f"KPI aggregation produced 0 groups from '{input_uri}'.")

        logger.info(
            "Appending %d grouped KPI rows (run_id=%s) to BigQuery table %s.",
            kpi_count,
            run_id,
            output_table,
        )
        (
            kpi_df.write.format("bigquery")
            .option("table", output_table)
            .option("writeMethod", "direct")
            .mode("append")
            .save()
        )
        logger.info("Successfully appended KPI metrics to %s.", output_table)
    finally:
        spark.stop()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_kpi_job(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
