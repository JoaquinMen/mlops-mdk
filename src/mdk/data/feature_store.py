"""Native Vertex AI Feature Store (BigQuery-backed FeatureGroup & FeatureView) and Lineage utilities.

Implements ADR-006 (Zero-Copy BigQuery Feature Store) and Governance Controls GOV-01 & GOV-02:
  - Declarative `FeatureContract` parsed from either `config.yml` (`preprocessing` + `feature_store`
    sections) or a standalone `features.yml` contract.
  - Zero-copy `FeatureGroup` and `Feature` registration over BigQuery tables/views.
  - Point-in-time (`AS OF`) temporal join SQL builder and DataFrame loader to prevent data leakage.
  - Online `FeatureOnlineStore` / `FeatureView` entity lookup helper for real-time serving enrichment.
  - Deterministic SHA-256 contract digest and Vertex ML Metadata / Dataplex lineage stamping on KFP Datasets.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Literal

import pandas as pd
from google.cloud import bigquery
from pydantic import BaseModel, Field

from mdk.data.db import validate_bq_table_identifier

logger = logging.getLogger(__name__)


class FeatureSpec(BaseModel):
    """Single governed feature column specification."""

    name: str
    dtype: str = "FLOAT64"
    role: Literal["numeric", "categorical"] = "numeric"
    description: str = ""
    version_Column_name: str | None = None


class FeatureContract(BaseModel):
    """Declarative contract for a BigQuery-backed Vertex AI Feature Group."""

    feature_group_id: str = Field(..., min_length=1)
    source_bq_table: str = Field(
        ...,
        description="BigQuery table or view backing the FeatureGroup (project.dataset.table or bq://...).",
    )
    entity_id_columns: list[str] = Field(default_factory=lambda: ["shipment_id"])
    feature_timestamp_column: str = Field(default="dispatch_timestamp")
    target_column: str = Field(default="is_delayed")
    features: list[FeatureSpec] = Field(default_factory=list)
    online_store_name: str | None = None
    feature_view_id: str | None = None
    point_in_time_join: bool = True
    register_feature_group_on_run: bool = False

    @property
    def normalized_bq_table_id(self) -> str:
        """Returns validated `project.dataset.table` identifier."""
        return validate_bq_table_identifier(self.source_bq_table)

    @property
    def bq_uri(self) -> str:
        """Returns canonical `bq://project.dataset.table` URI."""
        return f"bq://{self.normalized_bq_table_id}"

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def numeric_features(self) -> list[str]:
        return [f.name for f in self.features if f.role == "numeric"]

    @property
    def categorical_features(self) -> list[str]:
        return [f.name for f in self.features if f.role == "categorical"]

    def contract_sha256(self) -> str:
        """Computes a deterministic SHA-256 digest of the feature contract for lineage auditing."""
        canonical = {
            "feature_group_id": self.feature_group_id,
            "source_bq_table": self.normalized_bq_table_id,
            "entity_id_columns": list(self.entity_id_columns),
            "feature_timestamp_column": self.feature_timestamp_column,
            "target_column": self.target_column,
            "features": [
                {"name": f.name, "dtype": f.dtype, "role": f.role}
                for f in sorted(self.features, key=lambda x: x.name)
            ],
        }
        payload = json.dumps(canonical, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_general_config(
        cls,
        general_cfg: dict[str, Any],
        default_project_id: str,
        default_dataset_id: str = "ml_dataset",
    ) -> "FeatureContract":
        """Constructs a `FeatureContract` directly from MDK's `config.yml` (`preprocessing` + `feature_store`)."""
        prep = general_cfg.get("preprocessing", {}) or {}
        fs_cfg = general_cfg.get("feature_store", {}) or {}

        raw_source = str(
            fs_cfg.get("source_bq_table")
            or prep.get("source_bq_table")
            or f"{default_project_id}.{default_dataset_id}.shipment_delays_train"
        ).strip()
        if raw_source.startswith("bq://"):
            raw_source = raw_source[len("bq://") :]
        parts = raw_source.split(".")
        if len(parts) == 1:
            raw_source = f"{default_project_id}.{default_dataset_id}.{parts[0]}"
        elif len(parts) == 2:
            raw_source = f"{default_project_id}.{parts[0]}.{parts[1]}"

        entity_cols = fs_cfg.get("entity_id_columns")
        if not entity_cols:
            single_entity = fs_cfg.get("entity_id_column")
            if single_entity:
                entity_cols = [str(single_entity)]
            else:
                entity_cols = list(prep.get("id_columns", ["shipment_id"]))

        ts_col = str(
            fs_cfg.get("feature_timestamp_column")
            or prep.get("timestamp_column")
            or "dispatch_timestamp"
        )
        target_col = str(
            fs_cfg.get("target_column")
            or prep.get("target_column")
            or "is_delayed"
        )

        features: list[FeatureSpec] = []
        for col in prep.get("numeric_features", []):
            features.append(
                FeatureSpec(
                    name=str(col),
                    dtype="FLOAT64",
                    role="numeric",
                    description=f"Numeric feature '{col}' governed by MDK FeatureContract",
                )
            )
        for col in prep.get("categorical_features", []):
            features.append(
                FeatureSpec(
                    name=str(col),
                    dtype="STRING",
                    role="categorical",
                    description=f"Categorical feature '{col}' governed by MDK FeatureContract",
                )
            )

        model_name = (
            general_cfg.get("general", {}).get("model_name", "mdk_model")
            .replace("-", "_")
        )
        fg_id = str(fs_cfg.get("feature_group_id") or f"{model_name}_fg")

        return cls(
            feature_group_id=fg_id,
            source_bq_table=raw_source,
            entity_id_columns=[str(c) for c in entity_cols],
            feature_timestamp_column=ts_col,
            target_column=target_col,
            features=features,
            online_store_name=fs_cfg.get("online_store_name"),
            feature_view_id=fs_cfg.get("feature_view_id"),
            point_in_time_join=bool(fs_cfg.get("point_in_time_join", True)),
            register_feature_group_on_run=bool(fs_cfg.get("register_feature_group_on_run", False)),
        )

    @classmethod
    def from_features_config(
        cls,
        features_cfg: dict[str, Any],
        default_project_id: str,
        default_dataset_id: str = "ml_dataset",
    ) -> "FeatureContract":
        """Constructs a `FeatureContract` from a standalone `features.yml` dictionary."""
        if "preprocessing" in features_cfg and "features" not in features_cfg:
            return cls.from_general_config(
                features_cfg,
                default_project_id=default_project_id,
                default_dataset_id=default_dataset_id,
            )

        fs_block = features_cfg.get("feature_store", features_cfg)
        raw_source = str(
            fs_block.get("source_bq_table", f"{default_project_id}.{default_dataset_id}.shipment_delays_train")
        ).strip()
        if raw_source.startswith("bq://"):
            raw_source = raw_source[len("bq://") :]
        parts = raw_source.split(".")
        if len(parts) == 1:
            raw_source = f"{default_project_id}.{default_dataset_id}.{parts[0]}"
        elif len(parts) == 2:
            raw_source = f"{default_project_id}.{parts[0]}.{parts[1]}"

        raw_features = features_cfg.get("features", fs_block.get("features", []))
        specs: list[FeatureSpec] = []
        for item in raw_features:
            if isinstance(item, str):
                specs.append(FeatureSpec(name=item))
            elif isinstance(item, dict):
                specs.append(FeatureSpec(**item))
            elif isinstance(item, FeatureSpec):
                specs.append(item)

        entity_cols = fs_block.get("entity_id_columns") or [
            fs_block.get("entity_id_column", "shipment_id")
        ]
        return cls(
            feature_group_id=str(fs_block.get("feature_group_id", "shipment_delays_fg")),
            source_bq_table=raw_source,
            entity_id_columns=[str(c) for c in entity_cols],
            feature_timestamp_column=str(
                fs_block.get("feature_timestamp_column", "dispatch_timestamp")
            ),
            target_column=str(fs_block.get("target_column", "is_delayed")),
            features=specs,
            online_store_name=fs_block.get("online_store_name"),
            feature_view_id=fs_block.get("feature_view_id"),
            point_in_time_join=bool(fs_block.get("point_in_time_join", True)),
            register_feature_group_on_run=bool(fs_block.get("register_feature_group_on_run", False)),
        )


def get_or_create_feature_group(
    contract: FeatureContract,
    project_id: str,
    region: str,
) -> dict[str, Any]:
    """Registers or synchronizes a zero-copy Vertex AI FeatureGroup and its Feature definitions over BigQuery."""
    import vertexai
    from vertexai.resources.preview import feature_store as vertex_fs

    vertexai.init(project=project_id, location=region)
    try:
        fg = vertex_fs.FeatureGroup(contract.feature_group_id)
        _ = fg.resource_name
        created = False
    except Exception:
        fg = vertex_fs.FeatureGroup.create(
            name=contract.feature_group_id,
            source=vertex_fs.utils.avanade_bq_source(contract.bq_uri, contract.entity_id_columns)
            if hasattr(vertex_fs, "utils") and hasattr(vertex_fs.utils, "avanade_bq_source")
            else None,
            big_query_uri=contract.bq_uri,
            entity_id_columns=contract.entity_id_columns,
            description=f"MDK Zero-Copy FeatureGroup ({contract.feature_group_id}) over {contract.bq_uri}",
        )
        created = True

    registered_features: list[str] = []
    for spec in contract.features:
        try:
            fg.get_feature(spec.name)
        except Exception:
            fg.create_feature(
                name=spec.name,
                version_column_name=spec.version_Column_name or spec.name,
                description=spec.description or f"Governed feature {spec.name} ({spec.dtype})",
            )
        registered_features.append(spec.name)

    return {
        "feature_group_id": contract.feature_group_id,
        "resource_name": getattr(fg, "resource_name", f"projects/{project_id}/locations/{region}/featureGroups/{contract.feature_group_id}"),
        "source_bq_uri": contract.bq_uri,
        "entity_id_columns": contract.entity_id_columns,
        "registered_features": registered_features,
        "created": created,
    }


def build_point_in_time_sql(
    contract: FeatureContract,
    entity_observations_table: str | None = None,
    limit: int | None = None,
) -> str:
    """Builds a leak-free BigQuery point-in-time (`AS OF`) SQL query for offline training dataset extraction.

    - When `entity_observations_table` is provided, performs a temporal `AS OF` join matching each
      observation `(entity_id, event_timestamp)` in `e` with the latest feature record in `f` where
      `f.feature_timestamp <= e.event_timestamp` (`ROW_NUMBER() OVER (PARTITION BY ... ORDER BY f.ts DESC) = 1`).
    - When `entity_observations_table` is omitted, deduplicates the FeatureGroup source table by
      `(entity_id, feature_timestamp)` taking the latest record per entity observation in chronological order.
    """
    feature_table = contract.normalized_bq_table_id
    entity_col = contract.entity_id_columns[0]
    ts_col = contract.feature_timestamp_column
    target_col = contract.target_column
    feature_cols_sql = ", ".join(f"f.`{col}`" for col in contract.feature_names)

    limit_clause = f"\nLIMIT {int(limit)}" if limit is not None and int(limit) > 0 else ""

    if entity_observations_table:
        obs_table = validate_bq_table_identifier(entity_observations_table)
        return (
            "WITH point_in_time_joined AS (\n"
            f"  SELECT\n"
            f"    e.`{entity_col}`,\n"
            f"    e.`{ts_col}`,\n"
            f"    {feature_cols_sql},\n"
            f"    e.`{target_col}`,\n"
            f"    ROW_NUMBER() OVER (\n"
            f"      PARTITION BY e.`{entity_col}`, e.`{ts_col}`\n"
            f"      ORDER BY f.`{ts_col}` DESC\n"
            f"    ) AS _pit_rn\n"
            f"  FROM `{obs_table}` AS e\n"
            f"  INNER JOIN `{feature_table}` AS f\n"
            f"    ON e.`{entity_col}` = f.`{entity_col}`\n"
            f"   AND f.`{ts_col}` <= e.`{ts_col}`\n"
            ")\n"
            "SELECT * EXCEPT(_pit_rn)\n"
            "FROM point_in_time_joined\n"
            "WHERE _pit_rn = 1\n"
            f"ORDER BY `{ts_col}` ASC{limit_clause}"
        )

    return (
        "WITH latest_entity_state AS (\n"
        f"  SELECT\n"
        f"    f.`{entity_col}`,\n"
        f"    f.`{ts_col}`,\n"
        f"    {feature_cols_sql},\n"
        f"    f.`{target_col}`,\n"
        f"    ROW_NUMBER() OVER (\n"
        f"      PARTITION BY f.`{entity_col}`, f.`{ts_col}`\n"
        f"      ORDER BY f.`{ts_col}` DESC\n"
        f"    ) AS _pit_rn\n"
        f"  FROM `{feature_table}` AS f\n"
        ")\n"
        "SELECT * EXCEPT(_pit_rn)\n"
        "FROM latest_entity_state\n"
        "WHERE _pit_rn = 1\n"
        f"ORDER BY `{ts_col}` ASC{limit_clause}"
    )


def fetch_point_in_time_training_df(
    bq_client: bigquery.Client,
    contract: FeatureContract,
    entity_observations_table: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Executes the point-in-time (`AS OF`) BigQuery query and returns a chronologically sorted DataFrame."""
    sql = build_point_in_time_sql(
        contract=contract,
        entity_observations_table=entity_observations_table,
        limit=limit,
    )
    df = bq_client.query(sql).to_dataframe()
    if contract.feature_timestamp_column in df.columns:
        df = df.sort_values(contract.feature_timestamp_column, ascending=True).reset_index(drop=True)
    return df


def fetch_online_features(
    project_id: str,
    region: str,
    online_store_name: str,
    feature_view_id: str,
    entity_keys: list[str],
) -> list[dict[str, Any]]:
    """Fetches low-latency online feature vectors from a Vertex AI FeatureOnlineStore FeatureView."""
    import vertexai
    from vertexai.resources.preview import feature_store as vertex_fs

    vertexai.init(project=project_id, location=region)
    fv = vertex_fs.FeatureView(
        name=feature_view_id,
        feature_online_store_id=online_store_name,
    )
    records: list[dict[str, Any]] = []
    for key in entity_keys:
        resp = fv.read(key=[str(key)])
        row_dict: dict[str, Any] = {"entity_id": str(key)}
        if hasattr(resp, "to_dict"):
            data = resp.to_dict()
            for feat in data.get("data", {}).get("key_values", {}).get("features", []):
                fname = feat.get("name")
                val_obj = feat.get("value", {})
                if fname and isinstance(val_obj, dict) and val_obj:
                    row_dict[fname] = next(iter(val_obj.values()))
        records.append(row_dict)
    return records


def build_lineage_metadata(
    contract: FeatureContract,
    row_count: int,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Constructs standardized GOV-01 & GOV-02 lineage metadata dictionary for Vertex ML Metadata."""
    metadata: dict[str, Any] = {
        "feature_group_id": contract.feature_group_id,
        "source_bq_uri": contract.bq_uri,
        "entity_id_columns": json.dumps(contract.entity_id_columns),
        "feature_timestamp_column": contract.feature_timestamp_column,
        "target_column": contract.target_column,
        "feature_names": json.dumps(contract.feature_names),
        "feature_count": len(contract.features),
        "feature_contract_sha256": contract.contract_sha256(),
        "point_in_time_correct": contract.point_in_time_join,
        "dataplex_lineage_enabled": True,
        "row_count": int(row_count),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return metadata


def attach_kfp_dataset_lineage(
    kfp_dataset: Any,
    contract: FeatureContract,
    row_count: int,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stamps full GOV-01 & GOV-02 Feature Store and BigQuery provenance onto a KFP Dataset artifact."""
    lineage = build_lineage_metadata(
        contract=contract,
        row_count=row_count,
        extra_metadata=extra_metadata,
    )
    target_meta = getattr(kfp_dataset, "metadata", None)
    if isinstance(target_meta, dict):
        target_meta.update(lineage)
    return lineage
