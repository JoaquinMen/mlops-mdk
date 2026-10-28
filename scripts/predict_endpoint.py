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

"""Demo script: Send live online prediction requests to the Vertex AI Endpoint.

Usage:
    uv run scripts/predict_endpoint.py
    uv run scripts/predict_endpoint.py --project fedex-mlops --region us-central1
    uv run scripts/predict_endpoint.py --scenario storm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from google.cloud import aiplatform

# Synthetic shipment scenarios for client demonstration
SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "description": "Regional ground route under normal operating conditions (Low Delay Risk)",
        "instance": {
            "distance_miles": 320.0,
            "package_weight_lbs": 8.5,
            "weather_severity_index": 0.12,
            "hub_utilization_pct": 58.0,
            "carrier_tier": "TIER_2_REGIONAL",
            "origin_region": "SOUTH",
            "destination_region": "WEST",
        },
    },
    "storm": {
        "description": "Northeast/Midwest linehaul during severe winter storm & hub gridlock (High Delay Risk)",
        "instance": {
            "distance_miles": 680.0,
            "package_weight_lbs": 42.0,
            "weather_severity_index": 0.89,
            "hub_utilization_pct": 94.5,
            "carrier_tier": "TIER_1_DEDICATED",
            "origin_region": "MIDWEST",
            "destination_region": "NORTHEAST",
        },
    },
    "spot_longhaul": {
        "description": "Cross-country spot carrier shipment under moderate hub load",
        "instance": {
            "distance_miles": 1850.0,
            "package_weight_lbs": 35.0,
            "weather_severity_index": 0.45,
            "hub_utilization_pct": 78.0,
            "carrier_tier": "TIER_3_SPOT",
            "origin_region": "WEST",
            "destination_region": "SOUTH",
        },
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demo script: Send live online predictions to Vertex AI endpoint."
    )
    parser.add_argument(
        "--project",
        default="fedex-mlops",
        help="Google Cloud Project ID (default: fedex-mlops)",
    )
    parser.add_argument(
        "--region",
        default="us-central1",
        help="Vertex AI region (default: us-central1)",
    )
    parser.add_argument(
        "--endpoint-name",
        default="shipment-delay-endpoint",
        help="Display name of the Vertex AI Endpoint (default: shipment-delay-endpoint)",
    )
    parser.add_argument(
        "--endpoint-id",
        default=None,
        help="Optional explicit Endpoint resource ID (e.g. 3327822024801255424)",
    )
    parser.add_argument(
        "--scenario",
        choices=["all", "normal", "storm", "spot_longhaul"],
        default="all",
        help="Demo scenario to run: 'all', 'normal', 'storm', or 'spot_longhaul' (default: all)",
    )
    return parser.parse_args(argv)


def get_endpoint(
    project: str,
    region: str,
    endpoint_name: str,
    endpoint_id: str | None = None,
) -> aiplatform.Endpoint:
    aiplatform.init(project=project, location=region)
    if endpoint_id:
        return aiplatform.Endpoint(
            endpoint_name=f"projects/{project}/locations/{region}/endpoints/{endpoint_id}"
        )

    endpoints = aiplatform.Endpoint.list(filter=f'display_name="{endpoint_name}"')
    if not endpoints:
        print(f"\n[ERROR] No Vertex AI Endpoint named '{endpoint_name}' found in {project}/{region}.")
        print("Please verify the endpoint display name or pass --endpoint-id.")
        sys.exit(1)

    return endpoints[0]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=" * 70)
    print(" 🚀  Vertex AI Online Prediction Demo")
    print("=" * 70)
    print(f" • Project:       {args.project}")
    print(f" • Region:        {args.region}")
    print(f" • Endpoint Name: {args.endpoint_name}")

    print("\n🔍 Connecting to Vertex AI Endpoint...")
    endpoint = get_endpoint(
        project=args.project,
        region=args.region,
        endpoint_name=args.endpoint_name,
        endpoint_id=args.endpoint_id,
    )

    print(" ✓ Connected successfully!")
    print(f"   Resource URI: {endpoint.resource_name}")

    # Inspect deployed model replicas and traffic
    deployed_models = endpoint.list_models()
    traffic_split = endpoint.traffic_split
    print(f"   Deployed Models ({len(deployed_models)}):")
    for dm in deployed_models:
        pct = traffic_split.get(dm.id, 0)
        print(f"    - DeployedModel ID: {dm.id}")
        print(f"      Model ID:         {dm.model}")
        print(f"      Model Version ID: {dm.model_version_id}")
        print(f"      Traffic Share:    {pct}%")

    # Select scenarios
    scenarios_to_run = (
        list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
    )

    print("\n" + "=" * 70)
    print(f" 📦  Running Live Prediction Requests ({len(scenarios_to_run)} scenario(s))")
    print("=" * 70)

    for name in scenarios_to_run:
        meta = SCENARIOS[name]
        instance = meta["instance"]
        description = meta["description"]

        print(f"\n▶ Scenario: [{name.upper()}] — {description}")
        print("  Input Features (JSON Payload):")
        print("  " + json.dumps(instance, indent=4).replace("\n", "\n  "))

        # Measure roundtrip inference latency
        t0 = time.perf_counter()
        response = endpoint.predict(instances=[instance])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_pred = response.predictions[0]
        # In custom tabular server, prediction is float probability of delay [0.0 - 1.0]
        prob_delay = float(raw_pred) if isinstance(raw_pred, (int, float)) else float(raw_pred[0])
        pct_delay = prob_delay * 100.0

        if prob_delay >= 0.50:
            status_icon = "⚠️"
            status_label = "HIGH RISK OF DELAY"
        else:
            status_icon = "✅"
            status_label = "ON TIME / LOW RISK"

        print("\n  Inference Result:")
        print(f"   • Prediction (Delay Probability): {prob_delay:.4f} ({pct_delay:.1f}%)")
        print(f"   • Operational Status:             {status_icon}  {status_label}")
        print(f"   • Roundtrip Latency:              {elapsed_ms:.1f} ms")
        print(f"   • Model Deployed ID:              {response.deployed_model_id}")

    print("\n" + "=" * 70)
    print(" ✅  Endpoint is online, healthy, and serving predictions correctly.")
    print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
