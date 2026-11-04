"""Composable `preprocess` slot: Vertex AI FeatureGroup sync and point-in-time split."""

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
    fetch_point_in_time_training_df,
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
    """Syncs FeatureGroup metadata, runs a point-in-time query, and splits chronologically."""
    _ = pipeline_config_filename
    gcp_cfg = mdk.config.GCPConfig.from_yaml_file(gcp_config_filename)
    general_cfg = mdk.config.readAndMergeYAMLConfig(
        config_filename=general_config_filename,
        environment=gcp_cfg.deployment_environment,
    )
    prep_cfg = dict(general_cfg["preprocessing"])
    fs_cfg = dict(general_cfg.get("feature_store", {}) or {})

    raw_source_table = str(
        fs_cfg.get("source_bq_table") or prep_cfg["source_bq_table"]
    ).format(
        project_id=gcp_cfg.project_id,
        bq_dataset_id=gcp_cfg.bq_dataset_id,
    )
    raw_baseline_table = prep_cfg["baseline_bq_table"].format(
        project_id=gcp_cfg.project_id,
        bq_dataset_id=gcp_cfg.bq_dataset_id,
    )

    source_table = validate_bq_table_identifier(raw_source_table)
    baseline_table = validate_bq_table_identifier(raw_baseline_table)

    prep_cfg["source_bq_table"] = source_table
    fs_cfg["source_bq_table"] = source_table
    resolved_cfg = dict(general_cfg)
    resolved_cfg["preprocessing"] = prep_cfg
    resolved_cfg["feature_store"] = fs_cfg

    contract = FeatureContract.from_general_config(
        resolved_cfg,
        default_project_id=gcp_cfg.project_id,
        default_dataset_id=gcp_cfg.bq_dataset_id,
    )
    if not contract.entity_id_columns:
        raise ValueError(
            f"Model '{general_cfg.get('general', {}).get('model_name', 'unknown')}' must configure "
            "`preprocessing.id_columns` or `feature_store.entity_id_columns` to use `vertex_feature_store`."
        )

    if bool(fs_cfg.get("register_feature_group_on_run", True)):
        fg_info = get_or_create_feature_group(
            contract=contract,
            project_id=gcp_cfg.project_id,
            region=gcp_cfg.region,
        )
        logger.info("Synchronized Vertex AI FeatureGroup: %s", fg_info)

    entity_obs_table = fs_cfg.get("entity_observations_table")
    if entity_obs_table:
        entity_obs_table = str(entity_obs_table).format(
            project_id=gcp_cfg.project_id,
            bq_dataset_id=gcp_cfg.bq_dataset_id,
        )

    bq_client = bigquery.Client(project=gcp_cfg.project_id)
    df = fetch_point_in_time_training_df(
        bq_client=bq_client,
        contract=contract,
        entity_observations_table=entity_obs_table,
        limit=prep_cfg.get("rolling_window_rows"),
    )
    if df.empty:
        raise ValueError(
            f"Vertex AI FeatureGroup '{contract.feature_group_id}' ({contract.bq_uri}) returned 0 rows."
        )

    missing_counts = df[contract.feature_names].isna().sum().to_dict()
    logger.info(
        "FeatureStore preprocess row count=%d | feature missing counts=%s",
        len(df),
        missing_counts,
    )

    df = df.sort_values(contract.feature_timestamp_column, kind="mergesort").reset_index(drop=True)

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
        attach_kfp_dataset_lineage(
            kfp_dataset=artifact,
            contract=contract,
            row_count=len(frame),
            extra_metadata={"split": split_name, "slot_template": "vertex_feature_store"},
        )

    baseline_uri = (
        baseline_table if baseline_table.startswith("bq://") else f"bq://{baseline_table}"
    )
    pathlib.Path(baseline_dataset_uri).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(baseline_dataset_uri).write_text(baseline_uri, encoding="utf-8")
