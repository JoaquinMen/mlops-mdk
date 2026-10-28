#!/usr/bin/env python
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

"""Top-level `mdk` CLI dispatcher for the Agnostic MLOps Template Framework."""

from __future__ import annotations

import argparse
import logging
import sys

import mdk.cli.init
import mdk.cli.list
import mdk.cli.run
import mdk.cli.validate

logger = logging.getLogger(__name__)


def _dispatch_infra(**kwargs):
    from mdk.cli import infra

    return infra.infra(**kwargs)


def _dispatch_seed_data(**kwargs):
    from mdk.cli import seed_data

    return seed_data.seed_data(**kwargs)


def _dispatch_simulate_drift(**kwargs):
    from mdk.cli import simulate_drift

    return simulate_drift.simulate_drift(**kwargs)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint invoked by the `mdk` console script."""
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    effective_argv = argv if argv is not None else sys.argv
    clargs = parseCommandLine(effective_argv)
    args_dict = vars(clargs)

    func = args_dict.pop("func", None)
    args_dict.pop("subcommand", None)
    if func is None:
        logger.error("No command specified.")
        return 1
    func(**args_dict)
    return 0


def parseCommandLine(argv: list[str]) -> argparse.Namespace:
    """Parses `mdk` CLI subcommands and options."""
    parser = argparse.ArgumentParser(
        prog="mdk",
        description="MLOps Development Kit (MDK-Lightweight) — Composable Slot & Continuous Training CLI.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # 1. mdk init <model_name>
    parser_init = subparsers.add_parser(
        "init",
        help="Scaffold a new config-only model instance under models/<model_name>/.",
    )
    parser_init.set_defaults(func=mdk.cli.init.init)
    parser_init.add_argument(
        "model_name",
        help="Snake_case identifier for the new model directory under models/.",
    )
    parser_init.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing config files if present.",
    )

    # 2. mdk list
    parser_list = subparsers.add_parser(
        "list",
        help="List all configured models, pipelines, and bound template slots.",
    )
    parser_list.set_defaults(func=mdk.cli.list.list)

    # 3. mdk validate
    parser_validate = subparsers.add_parser(
        "validate",
        help="Validate config-only model purity, YAML schemas, and Slot I/O contracts.",
    )
    parser_validate.set_defaults(func=mdk.cli.validate.validate)
    parser_validate.add_argument(
        "--model",
        "-m",
        default=None,
        help="Optional model name under models/ (defaults to validating all discovered models).",
    )

    # 4. mdk run
    parser_run = subparsers.add_parser(
        "run",
        help="Build images (Cloud Build default), compile KFP v2 spec into .build/, and submit PipelineJob.",
    )
    parser_run.set_defaults(func=mdk.cli.run.run)
    parser_run.add_argument(
        "pipeline_name",
        nargs="?",
        default=None,
        help="Model folder name (e.g. shipment_delay_demo) or pipeline key.",
    )
    parser_run.add_argument(
        "--environment",
        "--env",
        "-e",
        dest="environment",
        choices=("dev", "stage", "prod"),
        default="dev",
        help="Target deployment environment (reads models/<name>/state/<env>.yml).",
    )
    parser_run.add_argument(
        "--local",
        "-l",
        action="store_true",
        default=False,
        help="Run pipeline locally with kfp.local.DockerRunner instead of Vertex AI Pipelines.",
    )
    parser_run.add_argument(
        "--local-docker",
        action="store_true",
        default=False,
        help="Build and push images using local Docker daemon instead of Google Cloud Build.",
    )
    parser_run.add_argument(
        "--lite",
        action="store_true",
        default=True,
        help="Enable MDK Lite Mode (native Vertex AI Model Registry without Cloud SQL).",
    )
    parser_run.add_argument(
        "--wait",
        action="store_true",
        default=False,
        help="Block until the submitted Vertex AI PipelineJob completes.",
    )

    # 5. mdk infra <up|destroy>
    parser_infra = subparsers.add_parser(
        "infra",
        help="Provision or destroy single-project MDK Lite + Continuous Training infrastructure via Terraform.",
    )
    parser_infra.set_defaults(func=_dispatch_infra)
    parser_infra.add_argument(
        "action",
        choices=("up", "destroy"),
        help="Infrastructure lifecycle action.",
    )
    parser_infra.add_argument(
        "--model",
        "-m",
        default="shipment_delay_demo",
        help="Model instance whose state/<env>.yml will be populated.",
    )
    parser_infra.add_argument(
        "--environment",
        "--env",
        "-e",
        dest="environment",
        choices=("dev", "stage", "prod"),
        default="dev",
        help="Target environment name.",
    )
    parser_infra.add_argument(
        "--project",
        "-p",
        default=None,
        help="Google Cloud project ID (defaults to GOOGLE_CLOUD_PROJECT or gcloud config).",
    )
    parser_infra.add_argument(
        "--region",
        "-r",
        default="us-central1",
        help="Google Cloud region (default: us-central1).",
    )
    parser_infra.add_argument(
        "--auto-approve",
        action="store_true",
        default=True,
        help="Pass -auto-approve to Terraform.",
    )

    # 6. mdk seed-data
    parser_seed = subparsers.add_parser(
        "seed-data",
        help="Generate synthetic baseline Logistics Shipment Delay tables in BigQuery.",
    )
    parser_seed.set_defaults(func=_dispatch_seed_data)
    parser_seed.add_argument(
        "--model",
        "-m",
        default="shipment_delay_demo",
        help="Model instance name.",
    )
    parser_seed.add_argument(
        "--environment",
        "--env",
        "-e",
        dest="environment",
        default="dev",
        help="Target environment name.",
    )
    parser_seed.add_argument(
        "--rows",
        type=int,
        default=6000,
        help="Number of baseline shipment records to seed.",
    )

    # 7. mdk simulate-drift
    parser_drift = subparsers.add_parser(
        "simulate-drift",
        help="Inject winter-storm feature drift, send live endpoint traffic, and trigger Model Monitoring v2.",
    )
    parser_drift.set_defaults(func=_dispatch_simulate_drift)
    parser_drift.add_argument(
        "--model",
        "-m",
        default="shipment_delay_demo",
        help="Model instance name.",
    )
    parser_drift.add_argument(
        "--environment",
        "--env",
        "-e",
        dest="environment",
        default="dev",
        help="Target environment name.",
    )
    parser_drift.add_argument(
        "--rows",
        type=int,
        default=500,
        help="Number of drifted winter-storm records to inject.",
    )
    parser_drift.add_argument(
        "--online-requests",
        type=int,
        default=100,
        help="Number of live Vertex AI Endpoint prediction requests to send.",
    )

    return parser.parse_args(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
