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

"""Deterministic baseline and winter-storm drifted Logistics Shipment Delay generators."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "distance_miles",
    "package_weight_lbs",
    "weather_severity_index",
    "hub_utilization_pct",
]

CATEGORICAL_FEATURES = [
    "carrier_tier",
    "origin_region",
    "destination_region",
]

REGIONS = ["MIDWEST", "NORTHEAST", "SOUTH", "WEST"]
CARRIER_TIERS = ["TIER_1_DEDICATED", "TIER_2_REGIONAL", "TIER_3_SPOT"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_baseline_shipments(
    n_rows: int = 6000,
    seed: int = 42,
    start_time: datetime | None = None,
) -> pd.DataFrame:
    """Generates normal-season baseline shipment records ordered chronologically by `dispatch_timestamp`."""
    if n_rows < 20:
        raise ValueError("n_rows must be >= 20.")

    rng = np.random.default_rng(seed)
    base_ts = start_time or datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
    offsets_sec = np.sort(rng.integers(0, 30 * 24 * 3600, size=n_rows))
    timestamps = [base_ts + timedelta(seconds=int(s)) for s in offsets_sec]

    distance_miles = np.clip(rng.gamma(shape=3.2, scale=210.0, size=n_rows), 50.0, 2800.0)
    package_weight_lbs = np.clip(rng.lognormal(mean=2.7, sigma=0.75, size=n_rows), 0.5, 150.0)
    weather_severity_index = np.clip(rng.beta(a=2.0, b=7.5, size=n_rows), 0.01, 0.99)
    hub_utilization_pct = np.clip(rng.normal(loc=60.0, scale=9.5, size=n_rows), 25.0, 94.0)

    carrier_tier = rng.choice(CARRIER_TIERS, size=n_rows, p=[0.60, 0.28, 0.12])
    origin_region = rng.choice(REGIONS, size=n_rows, p=[0.28, 0.26, 0.24, 0.22])
    destination_region = rng.choice(REGIONS, size=n_rows, p=[0.25, 0.27, 0.25, 0.23])

    # Normal-season delay risk: long distance + high hub utilization + TIER_3_SPOT carrier
    logit = (
        -4.2
        + 0.0028 * distance_miles
        + 0.025 * package_weight_lbs
        + 4.5 * weather_severity_index
        + 0.075 * (hub_utilization_pct - 55.0)
        + np.where(carrier_tier == "TIER_3_SPOT", 2.2, 0.0)
        + np.where(carrier_tier == "TIER_1_DEDICATED", -1.4, 0.0)
    )
    probs = _sigmoid(logit)
    is_delayed = (rng.random(n_rows) < probs).astype(int)

    return pd.DataFrame(
        {
            "shipment_id": [f"SHP-BASE-{i:06d}" for i in range(n_rows)],
            "dispatch_timestamp": pd.to_datetime(timestamps, utc=True),
            "distance_miles": np.round(distance_miles, 2),
            "package_weight_lbs": np.round(package_weight_lbs, 2),
            "weather_severity_index": np.round(weather_severity_index, 4),
            "hub_utilization_pct": np.round(hub_utilization_pct, 2),
            "carrier_tier": carrier_tier,
            "origin_region": origin_region,
            "destination_region": destination_region,
            "is_delayed": is_delayed,
        }
    )


def generate_drifted_shipments(
    n_rows: int = 500,
    seed: int = 99,
    start_time: datetime | None = None,
) -> pd.DataFrame:
    """Generates winter-storm shifted shipment records with both covariate and regime shift."""
    if n_rows < 10:
        raise ValueError("n_rows must be >= 10.")

    rng = np.random.default_rng(seed)
    storm_ts = start_time or datetime(2026, 10, 2, 0, 0, 0, tzinfo=timezone.utc)
    offsets_sec = np.sort(rng.integers(0, 7 * 24 * 3600, size=n_rows))
    timestamps = [storm_ts + timedelta(seconds=int(s)) for s in offsets_sec]

    distance_miles = np.clip(rng.gamma(shape=3.5, scale=230.0, size=n_rows), 50.0, 2800.0)
    package_weight_lbs = np.clip(rng.lognormal(mean=2.9, sigma=0.80, size=n_rows), 0.5, 150.0)
    # Severe winter storm shift: weather_severity_index ~0.79 (vs ~0.21 baseline) & hub_utilization ~87% (vs ~60%)
    weather_severity_index = np.clip(rng.beta(a=7.5, b=2.0, size=n_rows), 0.35, 0.999)
    hub_utilization_pct = np.clip(rng.normal(loc=87.5, scale=5.5, size=n_rows), 65.0, 99.9)

    carrier_tier = rng.choice(CARRIER_TIERS, size=n_rows, p=[0.42, 0.33, 0.25])
    origin_region = rng.choice(REGIONS, size=n_rows, p=[0.38, 0.37, 0.13, 0.12])
    destination_region = rng.choice(REGIONS, size=n_rows, p=[0.35, 0.38, 0.14, 0.13])

    # Winter-storm regime dynamics:
    # Snowbound Northeast/Midwest air/linehaul hubs (`TIER_1_DEDICATED`) suffer severe de-icing backlogs
    # when hub_utilization_pct > 86%, whereas agile regional ground reroutes (`TIER_2_REGIONAL`, <900 mi) avoid delays!
    northern_corridor = np.isin(origin_region, ["NORTHEAST", "MIDWEST"]) | np.isin(
        destination_region, ["NORTHEAST", "MIDWEST"]
    )
    storm_gridlock = (
        np.where(northern_corridor & (carrier_tier == "TIER_1_DEDICATED"), 3.8, -2.2)
        + np.where((carrier_tier == "TIER_2_REGIONAL") & (distance_miles < 950.0), -3.0, 1.5)
        + 0.22 * (hub_utilization_pct - 87.5)
        - 0.0025 * (distance_miles - 800.0)
    )
    probs = _sigmoid(storm_gridlock)
    is_delayed = (rng.random(n_rows) < probs).astype(int)

    return pd.DataFrame(
        {
            "shipment_id": [f"SHP-STORM-{i:06d}" for i in range(n_rows)],
            "dispatch_timestamp": pd.to_datetime(timestamps, utc=True),
            "distance_miles": np.round(distance_miles, 2),
            "package_weight_lbs": np.round(package_weight_lbs, 2),
            "weather_severity_index": np.round(weather_severity_index, 4),
            "hub_utilization_pct": np.round(hub_utilization_pct, 2),
            "carrier_tier": carrier_tier,
            "origin_region": origin_region,
            "destination_region": destination_region,
            "is_delayed": is_delayed,
        }
    )
