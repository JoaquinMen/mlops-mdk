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

"""Domain-agnostic Vertex AI Feature Store and artifact lineage helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Literal

import pandas as pd
from google.cloud import bigquery
from pydantic import BaseModel, Field

from mdk.data.db import validate_bq_table_identifier

logger = logging.getLogger(__name__)

_COLUMN_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_column_identifier(col: str) -> str:
    """Validates a BigQuery column identifier before quoting in backticks."""
    cleaned = col.strip()
    if not _COLUMN_IDENTIFIER_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe BigQuery column identifier: '{col}'")
    return cleaned


def _qualify_bq_table_id(
    raw_table: str,
    default_project_id: str,
    default_dataset_id: str,
) -> str:
    """Resolves `{project_id}` / `{bq_dataset_id}` placeholders and expands 1- or 2-part table names."""
    rendered = raw_table.strip()
    if not rendered:
        raise ValueError("FeatureContract requires a non-empty `source_bq_table`.")
    if "{project_id}" in rendered or "{bq_dataset_id}" in rendered:
        rendered = rendered.format(
            project_id=default_project_id,
            bq_dataset_id=default_dataset_id,
        )
    if rendered.startswith("bq://"):
        rendered = rendered.removeprefix("bq://")
    parts = rendered.split(".")
    if len(parts) == 1:
        rendered = f"{default_project_id}.{default_dataset_id}.{parts[0]}"
    elif len(parts) == 2:
        rendered = f"{default_project_id}.{parts[0]}.{parts[1]}"
    return validate_bq_table_identifier(rendered)


class FeatureSpec(BaseModel):
    """Single feature column specification."""

    name: str = Field(..., min_length=1)
    dtype: str = "FLOAT64"
    role: Literal["numeric", "categorical"] = "numeric"
    description: str = ""
    version_column_name: str | None = None


class FeatureContract(BaseModel):
    """Contract for a BigQuery-backed Vertex AI Feature Group."""

    feature_group_id: str = Field(..., min_length=1)
    source_bq_table: str = Field(..., min_length=1)
    entity_id_columns: list[str] = Field(default_factory=list)
    feature_timestamp_column: str = Field(..., min_length=1)
    target_column: str = Field(..., min_length=1)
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
    ) -> FeatureContract:
        """Constructs a `FeatureContract` from MDK's `config.yml` (`preprocessing` + optional `feature_store`)."""
        prep = general_cfg.get("preprocessing", {}) or {}
        fs_cfg = general_cfg.get("feature_store", {}) or {}

        raw_source = str(
            fs_cfg.get("source_bq_table") or prep.get("source_bq_table") or ""
        ).strip()
        qualified_source = _qualify_bq_table_id(
            raw_source,
            default_project_id=default_project_id,
            default_dataset_id=default_dataset_id,
        )

        entity_cols = fs_cfg.get("entity_id_columns")
        if entity_cols is None:
            single_entity = fs_cfg.get("entity_id_column")
            if single_entity:
                entity_cols = [str(single_entity)]
            else:
                entity_cols = list(prep.get("id_columns") or [])

        ts_col = str(
            fs_cfg.get("feature_timestamp_column") or prep.get("timestamp_column") or ""
        ).strip()
        if not ts_col:
            raise ValueError(
                "FeatureContract requires `preprocessing.timestamp_column` or "
                "`feature_store.feature_timestamp_column`."
            )

        target_col = str(
            fs_cfg.get("target_column") or prep.get("target_column") or ""
        ).strip()
        if not target_col:
            raise ValueError(
                "FeatureContract requires `preprocessing.target_column` or `feature_store.target_column`."
            )

        features: list[FeatureSpec] = []
        for col in prep.get("numeric_features") or []:
            features.append(
                FeatureSpec(
                    name=str(col),
                    dtype="FLOAT64",
                    role="numeric",
                    description=f"Numeric feature '{col}'",
                )
            )
        for col in prep.get("categorical_features") or []:
            features.append(
                FeatureSpec(
                    name=str(col),
                    dtype="STRING",
                    role="categorical",
                    description=f"Categorical feature '{col}'",
                )
            )

        raw_model_name = str(
            (general_cfg.get("general") or {}).get("model_name") or "mdk_model"
        )
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_model_name).strip("_") or "mdk_model"
        fg_id = str(fs_cfg.get("feature_group_id") or f"{slug}_fg").strip()

        return cls(
            feature_group_id=fg_id,
            source_bq_table=qualified_source,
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
    ) -> FeatureContract:
        """Constructs a `FeatureContract` from a standalone `features.yml` mapping."""
        if "preprocessing" in features_cfg and "features" not in features_cfg:
            return cls.from_general_config(
                features_cfg,
                default_project_id=default_project_id,
                default_dataset_id=default_dataset_id,
            )

        fs_block = features_cfg.get("feature_store", features_cfg) or {}
        raw_source = str(fs_block.get("source_bq_table") or "").strip()
        qualified_source = _qualify_bq_table_id(
            raw_source,
            default_project_id=default_project_id,
            default_dataset_id=default_dataset_id,
        )

        fg_id = str(fs_block.get("feature_group_id") or "").strip()
        if not fg_id:
            raise ValueError("Standalone features config requires `feature_group_id`.")

        ts_col = str(fs_block.get("feature_timestamp_column") or "").strip()
        if not ts_col:
            raise ValueError("Standalone features config requires `feature_timestamp_column`.")

        target_col = str(fs_block.get("target_column") or "").strip()
        if not target_col:
            raise ValueError("Standalone features config requires `target_column`.")

        raw_features = features_cfg.get("features", fs_block.get("features", []))
        specs: list[FeatureSpec] = []
        for item in raw_features or []:
            if isinstance(item, str):
                specs.append(FeatureSpec(name=item))
            elif isinstance(item, dict):
                specs.append(FeatureSpec(**item))
            elif isinstance(item, FeatureSpec):
                specs.append(item)

        entity_cols = fs_block.get("entity_id_columns")
        if entity_cols is None:
            single_entity = fs_block.get("entity_id_column")
            entity_cols = [str(single_entity)] if single_entity else []

        return cls(
            feature_group_id=fg_id,
            source_bq_table=qualified_source,
            entity_id_columns=[str(c) for c in entity_cols],
            feature_timestamp_column=ts_col,
            target_column=target_col,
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
    """Registers or syncs a Vertex AI FeatureGroup and its Feature definitions over BigQuery."""
    if not contract.entity_id_columns:
        raise ValueError(
            f"FeatureContract '{contract.feature_group_id}' requires at least one `entity_id_columns` "
            "entry to register a Vertex AI FeatureGroup."
        )

    from google.api_core import exceptions as api_exceptions
    from google.cloud import aiplatform_v1

    client = aiplatform_v1.FeatureRegistryServiceClient(
        client_options={"api_endpoint": f"{region}-aiplatform.googleapis.com"}
    )
    parent = f"projects/{project_id}/locations/{region}"
    fg_name = f"{parent}/featureGroups/{contract.feature_group_id}"
    try:
        fg = client.get_feature_group(name=fg_name)
        created = False
    except api_exceptions.NotFound:
        bq_spec = aiplatform_v1.FeatureGroup.BigQuery(
            big_query_source=aiplatform_v1.BigQuerySource(input_uri=contract.bq_uri),
            entity_id_columns=list(contract.entity_id_columns),
            time_series=aiplatform_v1.FeatureGroup.BigQuery.TimeSeries(
                timestamp_column=contract.feature_timestamp_column,
            ),
        )
        fg_proto = aiplatform_v1.FeatureGroup(
            description=f"MDK FeatureGroup ({contract.feature_group_id}) over {contract.bq_uri}",
            big_query=bq_spec,
        )
        fg = client.create_feature_group(
            parent=parent,
            feature_group=fg_proto,
            feature_group_id=contract.feature_group_id,
        ).result()
        created = True

    registered_features: list[str] = []
    for spec in contract.features:
        feat_name = f"{fg.name}/features/{spec.name}"
        try:
            client.get_feature(name=feat_name)
        except api_exceptions.NotFound:
            feat_proto = aiplatform_v1.Feature(
                description=spec.description or f"Feature {spec.name} ({spec.dtype})",
                version_column_name=spec.version_column_name or spec.name,
            )
            client.create_feature(
                parent=fg.name,
                feature=feat_proto,
                feature_id=spec.name,
            ).result()
        registered_features.append(spec.name)

    return {
        "feature_group_id": contract.feature_group_id,
        "resource_name": fg.name,
        "source_bq_uri": contract.bq_uri,
        "entity_id_columns": list(contract.entity_id_columns),
        "feature_timestamp_column": contract.feature_timestamp_column,
        "registered_features": registered_features,
        "created": created,
    }


def build_point_in_time_sql(
    contract: FeatureContract,
    entity_observations_table: str | None = None,
    limit: int | None = None,
) -> str:
    """Builds a BigQuery point-in-time SQL query for training extraction."""
    if not contract.entity_id_columns:
        raise ValueError(
            f"FeatureContract '{contract.feature_group_id}' requires non-empty `entity_id_columns` "
            "for Point-in-Time SQL extraction."
        )
    if not contract.features:
        raise ValueError(
            f"FeatureContract '{contract.feature_group_id}' requires at least one feature in `features`."
        )

    feature_table = contract.normalized_bq_table_id
    entity_cols = [_validate_column_identifier(c) for c in contract.entity_id_columns]
    ts_col = _validate_column_identifier(contract.feature_timestamp_column)
    target_col = _validate_column_identifier(contract.target_column)
    feat_cols = [_validate_column_identifier(c) for c in contract.feature_names]

    feature_cols_sql = ", ".join(f"f.`{col}`" for col in feat_cols)
    limit_clause = f"\nLIMIT {int(limit)}" if limit is not None and int(limit) > 0 else ""

    if entity_observations_table:
        obs_table = validate_bq_table_identifier(entity_observations_table)
        obs_entity_select = ", ".join(f"e.`{c}`" for c in entity_cols)
        obs_partition = ", ".join([*(f"e.`{c}`" for c in entity_cols), f"e.`{ts_col}`"])
        join_predicates = " AND ".join(f"e.`{c}` = f.`{c}`" for c in entity_cols)
        return (
            "WITH point_in_time_joined AS (\n"
            f"  SELECT\n"
            f"    {obs_entity_select},\n"
            f"    e.`{ts_col}`,\n"
            f"    {feature_cols_sql},\n"
            f"    e.`{target_col}`,\n"
            f"    ROW_NUMBER() OVER (\n"
            f"      PARTITION BY {obs_partition}\n"
            f"      ORDER BY f.`{ts_col}` DESC\n"
            f"    ) AS _pit_rn\n"
            f"  FROM `{obs_table}` AS e\n"
            f"  INNER JOIN `{feature_table}` AS f\n"
            f"    ON {join_predicates}\n"
            f"   AND f.`{ts_col}` <= e.`{ts_col}`\n"
            ")\n"
            "SELECT * EXCEPT(_pit_rn)\n"
            "FROM point_in_time_joined\n"
            "WHERE _pit_rn = 1\n"
            f"ORDER BY `{ts_col}` ASC{limit_clause}"
        )

    self_entity_select = ", ".join(f"f.`{c}`" for c in entity_cols)
    self_partition = ", ".join([*(f"f.`{c}`" for c in entity_cols), f"f.`{ts_col}`"])
    return (
        "WITH latest_entity_state AS (\n"
        f"  SELECT\n"
        f"    {self_entity_select},\n"
        f"    f.`{ts_col}`,\n"
        f"    {feature_cols_sql},\n"
        f"    f.`{target_col}`,\n"
        f"    ROW_NUMBER() OVER (\n"
        f"      PARTITION BY {self_partition}\n"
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
        df = df.sort_values(contract.feature_timestamp_column, ascending=True, kind="mergesort").reset_index(
            drop=True
        )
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
    """Builds standardized lineage metadata for Vertex ML Metadata."""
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
    """Stamps Feature Store and BigQuery provenance onto a KFP Dataset artifact."""
    lineage = build_lineage_metadata(
        contract=contract,
        row_count=row_count,
        extra_metadata=extra_metadata,
    )
    target_meta = getattr(kfp_dataset, "metadata", None)
    if isinstance(target_meta, dict):
        target_meta.update(lineage)
    return lineage
