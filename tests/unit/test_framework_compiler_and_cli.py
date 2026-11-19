"""Unit tests for ModelPaths, isolated .build/ KFP compilation, Cloud Build builder, auto_retraining, and CLI."""

from __future__ import annotations

import pathlib
import re
import shutil
from unittest.mock import MagicMock, patch

import pytest
import yaml


def _write_minimal_fixture_repo(root: pathlib.Path) -> pathlib.Path:
    """Creates a minimal synthetic monorepo layout in tmp_path for testing MDK core tools."""
    templates_dir = root / "templates"
    model_dir = root / "models" / "demo_model"
    (model_dir / "config").mkdir(parents=True)
    (model_dir / "state").mkdir(parents=True)
    (templates_dir / "images" / "standard").mkdir(parents=True)
    (templates_dir / "images" / "serving").mkdir(parents=True)
    (templates_dir / "images" / "standard" / "Dockerfile").write_text("FROM python:3.11-slim\n")
    (templates_dir / "images" / "serving" / "Dockerfile").write_text("FROM python:3.11-slim\n")

    # Minimal 5 slot components matching the standardized Slot I/O contract
    slots = {
        "preprocessing/bq_tabular": """
from kfp import dsl
from kfp.dsl import Dataset, Output, OutputPath
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "preprocess"))
def preprocess(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    train_dataset: Output[Dataset],
    val_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    baseline_dataset_uri: OutputPath(str),
):
    with open(baseline_dataset_uri, "w") as f:
        f.write("bq://proj.ds.base")
""",
        "training/xgboost_sklearn": """
from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "train"))
def train(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    train_dataset: Input[Dataset],
    val_dataset: Input[Dataset],
    trained_model: Output[Model],
    train_metrics: Output[Metrics],
):
    pass
""",
        "evaluation/champion_challenger": """
from kfp import dsl
from kfp.dsl import ClassificationMetrics, Dataset, Input, Metrics, Model, Output, OutputPath
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "evaluate"))
def evaluate(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    trained_model: Input[Model],
    test_dataset: Input[Dataset],
    scalar_metrics: Output[Metrics],
    classification_metrics: Output[ClassificationMetrics],
    is_blessed: OutputPath(bool),
):
    with open(is_blessed, "w") as f:
        f.write("true")
""",
        "serving/vertex_online_endpoint": """
from kfp import dsl
from kfp.dsl import Artifact, Input, Metrics, Model, Output
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "serve"))
def serve(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    trained_model: Input[Model],
    scalar_metrics: Input[Metrics],
    registered_model: Output[Artifact],
    serving_target: Output[Artifact],
):
    pass
""",
        "monitoring/vertex_drift_monitor": """
from kfp import dsl
from kfp.dsl import Artifact, Input, Output
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "monitor"))
def monitor(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    serving_target: Input[Artifact],
    baseline_dataset_uri: str,
    monitoring_job: Output[Artifact],
    monitoring_schedule: Output[Artifact],
):
    pass
""",
    }
    for rel_dir, code in slots.items():
        comp_dir = templates_dir / rel_dir
        comp_dir.mkdir(parents=True)
        (comp_dir / "component.py").write_text(code.strip() + "\n")

    pipe_dir = templates_dir / "pipelines" / "e2e_ct_pipeline"
    pipe_dir.mkdir(parents=True)
    (pipe_dir / "pipeline.py").write_text(
        """
import os
import pathlib
from kfp import dsl
import mdk.util.framework

# Slot I/O contract owned by this pipeline template (read statically by `mdk validate`).
SLOT_CONTRACTS = {
    "preprocess": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "train_dataset", "val_dataset", "test_dataset", "baseline_dataset_uri"},
    "train": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "train_dataset", "val_dataset", "trained_model", "train_metrics"},
    "evaluate": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "trained_model", "test_dataset", "scalar_metrics", "classification_metrics", "is_blessed"},
    "serve": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "pipeline_job_name", "trained_model", "scalar_metrics", "registered_model", "serving_target"},
    "monitor": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "serving_target", "baseline_dataset_uri", "monitoring_job", "monitoring_schedule"},
}

@dsl.pipeline(name="test-e2e-ct-pipeline")
def pipeline(environment: str = "dev"):
    active_model_dir = pathlib.Path(os.environ["MDK_ACTIVE_MODEL_DIR"])
    paths = mdk.util.framework.ModelPaths(model_dir=active_model_dir)
    gcp_cfg = paths.get_gcp_config(environment)
    gen_cfg = paths.get_general_config()
    pipe_cfg = paths.get_pipeline_config()

    preprocess = mdk.util.framework.loadComponentSpec(pipe_cfg, "preprocess")
    train = mdk.util.framework.loadComponentSpec(pipe_cfg, "train")
    evaluate = mdk.util.framework.loadComponentSpec(pipe_cfg, "evaluate")
    serve = mdk.util.framework.loadComponentSpec(pipe_cfg, "serve")
    monitor = mdk.util.framework.loadComponentSpec(pipe_cfg, "monitor")

    p_task = preprocess(gcp_config_filename=gcp_cfg, pipeline_config_filename=pipe_cfg, general_config_filename=gen_cfg)
    t_task = train(gcp_config_filename=gcp_cfg, pipeline_config_filename=pipe_cfg, general_config_filename=gen_cfg, train_dataset=p_task.outputs["train_dataset"], val_dataset=p_task.outputs["val_dataset"])
    e_task = evaluate(gcp_config_filename=gcp_cfg, pipeline_config_filename=pipe_cfg, general_config_filename=gen_cfg, trained_model=t_task.outputs["trained_model"], test_dataset=p_task.outputs["test_dataset"])
    with dsl.If(e_task.outputs["is_blessed"] == True, name="promote-blessed-challenger"):
        s_task = serve(gcp_config_filename=gcp_cfg, pipeline_config_filename=pipe_cfg, general_config_filename=gen_cfg, pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER, trained_model=t_task.outputs["trained_model"], scalar_metrics=e_task.outputs["scalar_metrics"])
        m_task = monitor(gcp_config_filename=gcp_cfg, pipeline_config_filename=pipe_cfg, general_config_filename=gen_cfg, serving_target=s_task.outputs["serving_target"], baseline_dataset_uri=p_task.outputs["baseline_dataset_uri"])
    for name, task in [("preprocess", p_task), ("train", t_task), ("evaluate", e_task), ("serve", s_task), ("monitor", m_task)]:
        mdk.util.framework.apply_resource_settings_to_task(task, pipe_cfg, name)
""".strip()
        + "\n"
    )

    pipeline_cfg = {
        "lite": True,
        "images": {
            "standard": {
                "artifact": "standard:latest",
                "build_config_dir": "templates/images/standard",
                "component_image": True,
            },
            "serving": {
                "artifact": "tabular-serving:latest",
                "build_config_dir": "templates/images/serving",
            },
        },
        "pipelines": {
            "demo_e2e": {
                "description": "Demo E2E pipeline",
                "function": "pipeline",
                "module_path": "templates/pipelines/e2e_ct_pipeline/pipeline.py",
            }
        },
        "components": {
            "preprocess": {
                "function": "preprocess",
                "module_path": "templates/preprocessing/bq_tabular/component.py",
                "image_artifact": "standard:latest",
                "cpu": "2",
                "mem": "8G",
            },
            "train": {
                "function": "train",
                "module_path": "templates/training/xgboost_sklearn/component.py",
                "image_artifact": "standard:latest",
            },
            "evaluate": {
                "function": "evaluate",
                "module_path": "templates/evaluation/champion_challenger/component.py",
                "image_artifact": "standard:latest",
            },
            "serve": {
                "function": "serve",
                "module_path": "templates/serving/vertex_online_endpoint/component.py",
                "image_artifact": "standard:latest",
            },
            "monitor": {
                "function": "monitor",
                "module_path": "templates/monitoring/vertex_drift_monitor/component.py",
                "image_artifact": "standard:latest",
            },
        },
    }
    (model_dir / "config" / "pipeline_config.yml").write_text(yaml.safe_dump(pipeline_cfg))

    # Default model config owned by the pipeline template (copied by `mdk init`).
    scaffold_dir = pipe_dir / "scaffold"
    scaffold_dir.mkdir()
    scaffold_pipeline_cfg = dict(pipeline_cfg)
    scaffold_pipeline_cfg["pipelines"] = {
        "${model_name}_e2e": {
            "description": "Demo E2E pipeline for ${model_name}",
            "function": "pipeline",
            "module_path": "templates/pipelines/e2e_ct_pipeline/pipeline.py",
        }
    }
    (scaffold_dir / "pipeline_config.yml").write_text(
        "# Scaffold owned by the e2e_ct_pipeline template (copied by `mdk init`).\n"
        + yaml.safe_dump(scaffold_pipeline_cfg, sort_keys=False)
    )
    (scaffold_dir / "config.yml").write_text(
        """# Fill in every TODO before `mdk run`.
general:
  model_name: ${model_name_kebab}-predictor
  model_inference_reference: champion

preprocessing:
  source_bq_table: "{project_id}.{bq_dataset_id}.TODO_training_table"

model_monitoring:
  retraining:
    set_up_retraining: true
    training_pipeline_name: ${model_name}_e2e
""",
        encoding="utf-8",
    )
    (model_dir / "config" / "config.yml").write_text(
        yaml.safe_dump(
            {
                "general": {
                    "model_name": "demo-predictor",
                    "model_inference_reference": "champion",
                },
                "training": {"cron_schedule": "0 2 * * 0"},
                "additional_pipeline_labels": {"demo_e2e": {"lifecycle": "ct"}},
            }
        )
    )
    (model_dir / "state" / "dev.yml").write_text(
        yaml.safe_dump(
            {
                "project_id": "fedex-mlops",
                "region": "us-central1",
                "pipeline_service_account": "pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
                "data_bucket": "fedex-mlops-data",
                "pipeline_staging_dir": "gs://fedex-mlops-data/staging",
                "artifact_registry_repo": "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
                "experiment_name": "demo-exp",
                "deployment_environment": "dev",
            }
        )
    )
    return model_dir


def test_model_paths_and_isolated_build_compilation(tmp_path, monkeypatch):
    """Compiling a config-only model must emit specs into models/<name>/.build/ and never touch templates/."""
    monkeypatch.chdir(tmp_path)
    _write_minimal_fixture_repo(tmp_path)

    from mdk.pipeline_tools.compile_pipeline import compile_model_pipeline
    from mdk.util.framework import ModelPaths, resolve_model_and_pipeline

    model_dir, pipeline_name = resolve_model_and_pipeline("demo_model")
    assert model_dir == pathlib.Path("models/demo_model")
    assert pipeline_name == "demo_e2e"

    ar_repo = "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo"
    digest_tag = f"{ar_repo}/standard@sha256:abcdef1234567890"
    compiled_spec = compile_model_pipeline(
        model_dir=model_dir,
        pipeline_name=pipeline_name,
        ar_repo=ar_repo,
        tags=[digest_tag],
    )

    paths = ModelPaths(model_dir=model_dir)
    assert compiled_spec == paths.get_compiled_pipeline_path(pipeline_name)
    assert compiled_spec.exists()

    # Ensure zero generated .yml files were written under templates/ (hand-authored scaffolds excluded)
    template_ymls = [
        p for p in (tmp_path / "templates").rglob("*.yml") if "scaffold" not in p.parts
    ]
    assert template_ymls == []

    spec_data = yaml.safe_load(compiled_spec.read_text())
    raw_spec = compiled_spec.read_text()
    assert digest_tag in raw_spec
    assert "/app/.venv/bin/python" in raw_spec
    assert "deploymentSpec" in spec_data


def test_mdk_validate_passes_valid_slots_and_catches_contract_violation(tmp_path, monkeypatch):
    """mdk validate must verify all 5 Slot I/O signatures and fail when a slot output is missing."""
    monkeypatch.chdir(tmp_path)
    _write_minimal_fixture_repo(tmp_path)

    from mdk.cli.validate import validate_model

    report = validate_model("demo_model")
    assert report["valid"] is True
    assert set(report["validated_slots"]) == {"preprocess", "train", "evaluate", "serve", "monitor"}

    # Break evaluate signature by removing is_blessed
    bad_eval = tmp_path / "templates" / "evaluation" / "champion_challenger" / "component.py"
    bad_eval.write_text(
        """
from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

@dsl.component
def evaluate(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    trained_model: Input[Model],
    test_dataset: Input[Dataset],
    scalar_metrics: Output[Metrics],
):
    pass
""".strip()
        + "\n"
    )

    with pytest.raises(ValueError, match="is_blessed"):
        validate_model("demo_model")


def test_cloud_build_image_builder_generates_temp_cloudbuild_config(tmp_path, monkeypatch):
    """Cloud Build mode must build all images declared in pipeline_config.yml and resolve digests."""
    monkeypatch.chdir(tmp_path)
    model_dir = _write_minimal_fixture_repo(tmp_path)

    from mdk.pipeline_tools.build_images import build_model_images

    ar_repo = "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo"

    def fake_run(cmd, **kwargs):
        res = MagicMock()
        res.returncode = 0
        if "describe" in cmd:
            target = cmd[5]
            base = target.split(":")[0]
            res.stdout = f"{base}@sha256:111122223333"
        else:
            res.stdout = ""
        return res

    with patch("mdk.pipeline_tools.build_images.subprocess.run", side_effect=fake_run) as mock_run:
        digests = build_model_images(
            model_dir=model_dir,
            ar_repo=ar_repo,
            project_id="fedex-mlops",
            local_docker=False,
        )

    assert len(digests) == 2
    assert f"{ar_repo}/standard@sha256:111122223333" in digests
    assert f"{ar_repo}/tabular-serving@sha256:111122223333" in digests
    # Verify gcloud builds submit --config=... was invoked (not --file)
    submit_calls = [c.args[0] for c in mock_run.call_args_list if "builds" in c.args[0]]
    assert len(submit_calls) == 2
    assert any(arg.startswith("--config=") for arg in submit_calls[0])


def test_auto_retraining_writes_monitor_level_config(tmp_path):
    """write_monitor_retraining_config must upload monitor-<ID>/retraining_config.yml with immutable spec URI."""
    from mdk.util.auto_retraining import write_monitor_retraining_config

    uploaded = {}

    def fake_upload(local_path: str, gcs_uri: str):
        uploaded[gcs_uri] = yaml.safe_load(pathlib.Path(local_path).read_text())

    with patch("mdk.util.storage.upload", side_effect=fake_upload):
        uri = write_monitor_retraining_config(
            monitor_id="987654321",
            gcs_bucket_root="gs://fedex-mlops-data",
            pipeline_root="gs://fedex-mlops-data/staging",
            pipeline_runner_sa="pipeline-sa@fedex-mlops.iam.gserviceaccount.com",
            training_pipeline_spec_uri="gs://fedex-mlops-data/pipelines/demo_model/demo_e2e.yml",
            experiment_name="demo-exp",
            project_id="fedex-mlops",
            region="us-central1",
            environment="dev",
            model_dir="models/demo_model",
            pipeline_name="demo_e2e",
        )

    assert uri == "gs://fedex-mlops-data/retraining-configs/monitor-987654321/retraining_config.yml"
    payload = uploaded[uri]
    assert payload["project_id"] == "fedex-mlops"
    assert payload["pipeline_name"] == "demo_e2e"
    assert payload["training_pipeline_spec_uri"] == "gs://fedex-mlops-data/pipelines/demo_model/demo_e2e.yml"
    assert payload["model_dir"] == "models/demo_model"
    assert payload["parameters"]["environment"] == "dev"

    # No silent demo default: callers must always say which pipeline the drift alert retrains.
    with (
        patch("mdk.util.storage.upload") as never_uploaded,
        pytest.raises(TypeError, match="pipeline_name"),
    ):
        write_monitor_retraining_config(  # type: ignore[call-arg]
            monitor_id="1",
            gcs_bucket_root="gs://b",
            pipeline_root="gs://b/staging",
            pipeline_runner_sa="sa@p.iam.gserviceaccount.com",
            training_pipeline_spec_uri="gs://b/pipelines/m/p.yml",
            experiment_name="exp",
            project_id="p",
            region="us-central1",
            environment="dev",
            model_dir="models/m",
        )
    never_uploaded.assert_not_called()


def test_mdk_cli_init_list_validate_and_run_flow(tmp_path, monkeypatch):
    """CLI commands init, list, validate, and run must orchestrate end-to-end without Copier."""
    monkeypatch.chdir(tmp_path)
    _write_minimal_fixture_repo(tmp_path)

    from mdk.cli.main import main

    # 1. mdk list
    assert main(["mdk", "list"]) == 0

    # 2. mdk validate --model demo_model
    assert main(["mdk", "validate", "--model", "demo_model"]) == 0

    # 3. mdk init new_fraud_model (scaffolds config-only skeleton)
    assert main(["mdk", "init", "new_fraud_model"]) == 0
    assert (tmp_path / "models" / "new_fraud_model" / "config" / "pipeline_config.yml").is_file()
    assert (tmp_path / "models" / "new_fraud_model" / "config" / "config.yml").is_file()
    assert list((tmp_path / "models" / "new_fraud_model").rglob("*.py")) == []

    # 4. mdk run demo_model --env dev (with mocked Cloud Build + Vertex AI PipelineJob + Schedule)
    def fake_gcloud_run(cmd, **kwargs):
        res = MagicMock()
        res.returncode = 0
        res.stdout = f"{cmd[5].split(':')[0]}@sha256:999988887777" if "describe" in cmd else ""
        return res

    fake_job = MagicMock()
    fake_job.resource_name = "projects/123/locations/us-central1/pipelineJobs/demo-job-1"

    with (
        patch("mdk.pipeline_tools.build_images.subprocess.run", side_effect=fake_gcloud_run),
        patch("mdk.util.storage.upload"),
        patch("mdk.config.readCloudResourcesConfig", return_value={"tags": {"team": "mlops"}}),
        patch("google.cloud.aiplatform.init"),
        patch("google.cloud.aiplatform.Experiment.get_or_create", return_value=MagicMock()),
        patch("google.cloud.aiplatform.PipelineJobSchedule.list", return_value=[]),
        patch("google.cloud.aiplatform.PipelineJob", return_value=fake_job),
    ):
        rc = main(["mdk", "run", "demo_model", "--env", "dev"])
        step_summary = tmp_path / "github_step_summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))
        rc_skip = main(["mdk", "run", "demo_model", "--env", "dev", "--skip-image-build"])

    assert rc == 0
    assert rc_skip == 0
    assert "Vertex AI Retrain & Challenge Pipeline Submitted" in step_summary.read_text(encoding="utf-8")
    fake_job.create_schedule.assert_called()
    assert fake_job.submit.call_count == 2


def test_security_path_traversal_and_local_docker_builder(tmp_path, monkeypatch):
    """ModelPaths and build_images must block path traversal and support --local-docker."""
    monkeypatch.chdir(tmp_path)
    model_dir = _write_minimal_fixture_repo(tmp_path)

    from mdk.pipeline_tools.build_images import _validate_relative_repo_path, build_model_images
    from mdk.util.framework import ModelPaths, get_pipeline_mapping, getPipelineSpecFilename

    with pytest.raises(ValueError, match="Unsafe path traversal"):
        ModelPaths(model_dir=pathlib.Path("../outside"))

    with pytest.raises(ValueError, match="Unsafe build_config_dir"):
        _validate_relative_repo_path("/etc/passwd")

    with pytest.raises(ValueError, match="Unsafe build_config_dir"):
        _validate_relative_repo_path("templates/../../secret")

    mapping = get_pipeline_mapping()
    assert mapping == {"demo_e2e": pathlib.Path("models/demo_model")}
    assert getPipelineSpecFilename("demo_e2e") == "models/demo_model/.build/pipelines/demo_e2e.yml"

    ar_repo = "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo"

    def fake_docker(cmd, **kwargs):
        res = MagicMock()
        res.returncode = 0
        if "inspect" in cmd:
            target = cmd[2].split(":")[0]
            res.stdout = f"[{target}@sha256:deadbeef1234]"
        else:
            res.stdout = ""
        return res

    with patch("mdk.pipeline_tools.build_images.subprocess.run", side_effect=fake_docker):
        digests = build_model_images(
            model_dir=model_dir,
            ar_repo=ar_repo,
            project_id="fedex-mlops",
            local_docker=True,
        )
    assert f"{ar_repo}/standard@sha256:deadbeef1234" in digests


def test_schedule_update_kfp_registry_and_legacy_pipeline_paths(tmp_path, monkeypatch):
    """Covers existing PipelineJobSchedule update, KFP AR registry upload, and legacy PipelinePaths."""
    monkeypatch.chdir(tmp_path)
    model_dir = _write_minimal_fixture_repo(tmp_path)

    from mdk.config import GCPConfig
    from mdk.pipeline_tools.execute_pipeline import (
        _sync_pipeline_schedule,
        upload_immutable_pipeline_spec,
    )
    from mdk.util.auto_retraining import set_up_retraining_via_model_monitoring
    from mdk.util.framework import (
        ACTIVE_MODEL_ENV_VAR,
        ModelPaths,
        PipelinePaths,
        resolve_model_and_pipeline,
    )

    # Single-model default resolution (target=None)
    resolved_dir, resolved_pipe = resolve_model_and_pipeline(None)
    assert resolved_dir.resolve() == model_dir.resolve()
    assert resolved_pipe == "demo_e2e"

    # Legacy PipelinePaths with MDK_ACTIVE_MODEL_DIR
    monkeypatch.setenv(ACTIVE_MODEL_ENV_VAR, "models/demo_model")
    legacy_paths = PipelinePaths(base=tmp_path / "templates" / "pipelines" / "e2e_ct_pipeline")
    assert legacy_paths.get_gcp_config("dev") == "models/demo_model/state/dev.yml"
    assert legacy_paths.get_general_config() == "models/demo_model/config/config.yml"
    assert legacy_paths.get_pipeline_config() == "models/demo_model/config/pipeline_config.yml"

    # Existing schedule update branch
    existing_sched = MagicMock()
    existing_sched.resource_name = "projects/1/locations/us-central1/schedules/s1"
    with patch("google.cloud.aiplatform.PipelineJobSchedule.list", return_value=[existing_sched]):
        _sync_pipeline_schedule(
            job=MagicMock(),
            schedule_display_name="demo-cron",
            cron_schedule="0 4 * * *",
            service_account="sa@fedex-mlops.iam.gserviceaccount.com",
        )
    existing_sched.update.assert_called_once_with(cron="0 4 * * *")

    # KFP Artifact Registry template upload branch + auto_retraining backward-compat wrapper
    spec_file = tmp_path / "dummy_spec.yml"
    spec_file.write_text("pipelineInfo:\n  name: demo\n")
    gcp_cfg = GCPConfig(
        project_id="fedex-mlops",
        region="us-central1",
        pipeline_service_account="sa@fedex-mlops.iam.gserviceaccount.com",
        data_bucket="fedex-mlops-data",
        pipeline_staging_dir="gs://fedex-mlops-data/staging",
        artifact_registry_repo="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
        kfp_artifact_registry_repo="https://us-central1-kfp.pkg.dev/fedex-mlops/kfp-repo",
        experiment_name="exp",
    )
    fake_reg = MagicMock()
    fake_reg.upload_pipeline.return_value = ("demo-e2e", "sha256:abc")
    with (
        patch("mdk.util.storage.upload"),
        patch("mdk.pipeline_tools.execute_pipeline.RegistryClient", return_value=fake_reg),
    ):
        gcs_uri = upload_immutable_pipeline_spec(ModelPaths(model_dir), "demo_e2e", spec_file, gcp_cfg)
        retrain_uri = set_up_retraining_via_model_monitoring(
            monitor_id="mon42",
            gcs_bucket_root="fedex-mlops-data",
            pipeline_root="fedex-mlops-data/staging",
            pipeline_runner_sa="sa@fedex-mlops.iam.gserviceaccount.com",
            training_pipeline_name="demo_e2e",
            inference_pipeline_name=None,
            experiment_name="exp",
            region="us-central1",
            ar_repo="us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo",
            environment="dev",
        )
    assert gcs_uri == "gs://fedex-mlops-data/pipelines/demo_model/demo_e2e.yml"
    assert retrain_uri == "gs://fedex-mlops-data/retraining-configs/monitor-mon42/retraining_config.yml"
    fake_reg.upload_pipeline.assert_called_once()


def _write_ready_to_run_demo_config(model_dir: pathlib.Path) -> None:
    """Upgrades the fixture model config.yml with serving + monitoring + CT sections (hand-authored layout)."""
    (model_dir / "config" / "config.yml").write_text(
        """general:
  model_name: demo-predictor
  model_inference_reference: champion

preprocessing:
  source_bq_table: "{project_id}.{bq_dataset_id}.demo_train"
  target_column: is_fraud

training:
  cron_schedule: "0 2 * * 0"
  hyperparameters:
    n_estimators: 40
    learning_rate: 0.1

deployment:
  endpoint_name: demo-endpoint
  machine_type: n1-standard-2

model_monitoring:
  model_monitor_display_name: demo-monitor
  model_monitor_job_display_name: demo-drift-job
  cron_schedule: "0 */6 * * *"
  retraining:
    set_up_retraining: true
    training_pipeline_name: demo_e2e

additional_pipeline_labels:
  demo_e2e:
    lifecycle: ct
""",
        encoding="utf-8",
    )


def test_mdk_init_from_existing_model_clones_ready_to_run_config(tmp_path, monkeypatch):
    """`mdk init <new> --from <existing>` must clone configs + GCP state with unique, renamed resources."""
    monkeypatch.chdir(tmp_path)
    src_dir = _write_minimal_fixture_repo(tmp_path)
    _write_ready_to_run_demo_config(src_dir)
    (src_dir / ".build" / "pipelines").mkdir(parents=True)
    (src_dir / ".build" / "pipelines" / "demo_e2e.yml").write_text("stale: true\n")

    from mdk.cli.init import init
    from mdk.cli.main import main
    from mdk.cli.validate import validate_model
    from mdk.util.framework import discover_models, get_pipeline_mapping

    assert main(["mdk", "init", "fraud_rf", "--from", "demo_model"]) == 0

    new_dir = tmp_path / "models" / "fraud_rf"
    pipe_text = (new_dir / "config" / "pipeline_config.yml").read_text()
    pipe_cfg = yaml.safe_load(pipe_text)
    src_pipe_cfg = yaml.safe_load((src_dir / "config" / "pipeline_config.yml").read_text())
    # Pipeline keys must be unique across models/ -> renamed to `<new_model>_e2e`; slots stay identical.
    assert list(pipe_cfg["pipelines"]) == ["fraud_rf_e2e"]
    assert pipe_cfg["pipelines"]["fraud_rf_e2e"] == src_pipe_cfg["pipelines"]["demo_e2e"]
    assert pipe_cfg["components"] == src_pipe_cfg["components"]
    assert pipe_cfg["images"] == src_pipe_cfg["images"]

    gen_text = (new_dir / "config" / "config.yml").read_text()
    gen_cfg = yaml.safe_load(gen_text)
    assert gen_cfg["general"]["model_name"] == "fraud-rf-predictor"
    assert gen_cfg["deployment"]["endpoint_name"] == "fraud-rf-endpoint"
    assert gen_cfg["model_monitoring"]["model_monitor_display_name"] == "fraud-rf-monitor"
    assert gen_cfg["model_monitoring"]["model_monitor_job_display_name"] == "fraud-rf-drift-job"
    assert gen_cfg["model_monitoring"]["retraining"]["training_pipeline_name"] == "fraud_rf_e2e"
    assert list(gen_cfg["additional_pipeline_labels"]) == ["fraud_rf_e2e"]
    # Domain knowledge (data source, target, hyperparameters, schedules) is inherited verbatim.
    assert gen_cfg["preprocessing"] == {
        "source_bq_table": "{project_id}.{bq_dataset_id}.demo_train",
        "target_column": "is_fraud",
    }
    assert gen_cfg["training"]["hyperparameters"] == {"n_estimators": 40, "learning_rate": 0.1}
    # Hand-authored layout (blank lines + double quotes) is preserved for live editing.
    assert "\n\ndeployment:\n  endpoint_name: fraud-rf-endpoint\n" in gen_text
    assert 'cron_schedule: "0 2 * * 0"' in gen_text

    # Shared single-project GCP bindings are inherited; the experiment is re-rooted on the new model
    # name while keeping the source's own naming (`demo-exp` -> `fraud-rf-exp`).
    src_state = yaml.safe_load((src_dir / "state" / "dev.yml").read_text())
    new_state = yaml.safe_load((new_dir / "state" / "dev.yml").read_text())
    assert new_state["experiment_name"] == "fraud-rf-exp"
    assert {k: v for k, v in new_state.items() if k != "experiment_name"} == {
        k: v for k, v in src_state.items() if k != "experiment_name"
    }

    # Compiled specs are never cloned and the model folder stays config-only.
    assert not (new_dir / ".build").exists()
    assert list(new_dir.rglob("*.py")) == []
    assert set(discover_models()) == {"demo_model", "fraud_rf"}
    assert get_pipeline_mapping() == {
        "demo_e2e": pathlib.Path("models/demo_model"),
        "fraud_rf_e2e": pathlib.Path("models/fraud_rf"),
    }
    assert validate_model("fraud_rf")["pipelines"] == ["fraud_rf_e2e"]

    # Safety guards
    with pytest.raises(FileExistsError, match="--overwrite"):
        init(model_name="fraud_rf", from_model="demo_model")
    with pytest.raises(ValueError, match="not found"):
        init(model_name="churn_model", from_model="ghost_model")
    with pytest.raises(ValueError, match="different"):
        init(model_name="churn_model", from_model="churn_model")
    with pytest.raises(ValueError, match="Invalid"):
        init(model_name="churn_model", from_model="../templates")
    assert not (tmp_path / "models" / "churn_model" / "config" / "config.yml").exists()


def test_mdk_rm_removes_config_only_model_with_safety_guards(tmp_path, monkeypatch, caplog):
    """`mdk rm` must delete only discovered config-only models, require confirmation, and keep cloud resources."""
    monkeypatch.chdir(tmp_path)
    src_dir = _write_minimal_fixture_repo(tmp_path)
    _write_ready_to_run_demo_config(src_dir)

    import mdk.cli.rm
    from mdk.cli.main import main
    from mdk.util.framework import discover_models

    assert main(["mdk", "init", "fraud_rf", "--from", "demo_model"]) == 0
    fraud_dir = tmp_path / "models" / "fraud_rf"
    (fraud_dir / ".build" / "pipelines").mkdir(parents=True)

    # 1. Non-interactive session without --yes must refuse (CI-safe).
    monkeypatch.setattr(mdk.cli.rm, "_stdin_is_interactive", lambda: False)
    with pytest.raises(RuntimeError, match="--yes"):
        mdk.cli.rm.rm(model_name="fraud_rf")
    assert fraud_dir.is_dir()

    # 2. Interactive decline keeps everything.
    monkeypatch.setattr(mdk.cli.rm, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert mdk.cli.rm.rm(model_name="fraud_rf") is None
    assert fraud_dir.is_dir()

    # 3. Interactive accept removes config/, state/ and compiled .build/ specs.
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    with caplog.at_level("INFO"):
        assert mdk.cli.rm.rm(model_name="fraud_rf") == pathlib.Path("models/fraud_rf")
    assert not fraud_dir.exists()
    assert set(discover_models()) == {"demo_model"}
    # Transparently reports the Vertex AI resources that are intentionally NOT deleted.
    assert "fraud-rf-endpoint" in caplog.text
    assert "fraud-rf-predictor" in caplog.text

    # 4. `mdk rm <model> --yes` via CLI + re-init works for repeatable demos.
    assert main(["mdk", "init", "fraud_rf", "--from", "demo_model"]) == 0
    assert main(["mdk", "rm", "fraud_rf", "--yes"]) == 0
    assert not fraud_dir.exists()

    # 5. Guards: unknown models, non-model folders, path traversal, and symlink escapes are refused.
    with pytest.raises(ValueError, match="not found"):
        mdk.cli.rm.rm(model_name="ghost_model", yes=True)
    (tmp_path / "models" / "notes").mkdir()
    with pytest.raises(ValueError, match="not found"):
        mdk.cli.rm.rm(model_name="notes", yes=True)
    assert (tmp_path / "models" / "notes").is_dir()
    with pytest.raises(ValueError, match="Invalid"):
        mdk.cli.rm.rm(model_name="../templates", yes=True)
    outside_model = tmp_path / "outside_model"
    (outside_model / "config").mkdir(parents=True)
    (outside_model / "config" / "pipeline_config.yml").write_text("lite: true\n")
    (tmp_path / "models" / "linked_model").symlink_to(outside_model, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        mdk.cli.rm.rm(model_name="linked_model", yes=True)
    assert (outside_model / "config" / "pipeline_config.yml").is_file()
    assert (tmp_path / "templates").is_dir()





def _write_batch_scoring_pipeline_template(root: pathlib.Path) -> None:
    """Adds a second pipeline template with a different slot shape (preprocess + batch_predict) and its own scaffold."""
    comp_dir = root / "templates" / "serving" / "batch_predict"
    comp_dir.mkdir(parents=True)
    (comp_dir / "component.py").write_text(
        """
from kfp import dsl
from kfp.dsl import Artifact, Dataset, Input, Output
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "batch_predict"))
def batch_predict(
    gcp_config_filename: str,
    general_config_filename: str,
    scoring_dataset: Input[Dataset],
    predictions: Output[Artifact],
):
    pass
""".strip()
        + "\n"
    )
    pipe_dir = root / "templates" / "pipelines" / "batch_scoring"
    (pipe_dir / "scaffold").mkdir(parents=True)
    (pipe_dir / "pipeline.py").write_text(
        """
import os
import pathlib
from kfp import dsl
import mdk.util.framework

SLOT_CONTRACTS: dict[str, set[str]] = {
    "preprocess": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "test_dataset"},
    "batch_predict": {"gcp_config_filename", "general_config_filename", "scoring_dataset", "predictions"},
}

@dsl.pipeline(name="test-batch-scoring-pipeline")
def pipeline(environment: str = "dev"):
    paths = mdk.util.framework.ModelPaths(model_dir=pathlib.Path(os.environ["MDK_ACTIVE_MODEL_DIR"]))
    pipe_cfg = paths.get_pipeline_config()
    preprocess = mdk.util.framework.loadComponentSpec(pipe_cfg, "preprocess")
    batch_predict = mdk.util.framework.loadComponentSpec(pipe_cfg, "batch_predict")
    p_task = preprocess(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config())
    batch_predict(gcp_config_filename=paths.get_gcp_config(environment), general_config_filename=paths.get_general_config(), scoring_dataset=p_task.outputs["test_dataset"])
""".strip()
        + "\n"
    )
    (pipe_dir / "scaffold" / "pipeline_config.yml").write_text(
        """# Batch scoring scaffold: a different pipeline shape with its own base image name.
lite: true
images:
  base:
    artifact: ml-base:latest
    build_config_dir: templates/images/standard
    component_image: true
pipelines:
  ${model_name}_nightly_scoring:
    description: Nightly batch scoring for ${model_name}
    function: pipeline
    module_path: templates/pipelines/batch_scoring/pipeline.py
components:
  preprocess:
    function: preprocess
    module_path: templates/preprocessing/bq_tabular/component.py
    image_artifact: ml-base:latest
  batch_predict:
    function: batch_predict
    module_path: templates/serving/batch_predict/component.py
    image_artifact: ml-base:latest
""",
        encoding="utf-8",
    )
    (pipe_dir / "scaffold" / "config.yml").write_text(
        "general:\n  model_name: ${model_name_kebab}-scorer\n  model_inference_reference: champion\n",
        encoding="utf-8",
    )


def test_validate_enforces_contracts_declared_by_each_pipeline_template(tmp_path, monkeypatch, caplog):
    """`mdk validate` must enforce the slot contract owned by each bound pipeline template (no fixed 5-slot shape)."""
    monkeypatch.chdir(tmp_path)
    _write_minimal_fixture_repo(tmp_path)
    _write_batch_scoring_pipeline_template(tmp_path)

    from mdk.cli.main import main
    from mdk.cli.validate import validate_model
    from mdk.util.framework import read_pipeline_slot_contracts

    batch_pipeline = tmp_path / "templates" / "pipelines" / "batch_scoring" / "pipeline.py"
    # Contracts are parsed statically: importing a KFP pipeline module would trace its DAG.
    assert read_pipeline_slot_contracts(batch_pipeline) == {
        "preprocess": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "test_dataset"},
        "batch_predict": {"gcp_config_filename", "general_config_filename", "scoring_dataset", "predictions"},
    }

    # A model bound to the batch pipeline only needs that pipeline's slots...
    assert main(["mdk", "init", "churn_scoring", "--pipeline", "batch_scoring"]) == 0
    report = validate_model("churn_scoring")
    assert report["pipelines"] == ["churn_scoring_nightly_scoring"]
    assert report["validated_slots"] == ["preprocess", "batch_predict"]
    # ...while e2e models keep validating against the e2e contract.
    assert validate_model("demo_model")["validated_slots"] == [
        "preprocess",
        "train",
        "evaluate",
        "serve",
        "monitor",
    ]

    # Pipelines that declare no contract still validate (components must load and the DAG must compile).
    legacy_dir = tmp_path / "templates" / "pipelines" / "legacy_pipeline"
    legacy_dir.mkdir()
    e2e_source = (tmp_path / "templates" / "pipelines" / "e2e_ct_pipeline" / "pipeline.py").read_text()
    (legacy_dir / "pipeline.py").write_text(
        re.sub(r"SLOT_CONTRACTS = \{.*?\n\}\n", "", e2e_source, flags=re.S)
    )
    legacy_model = tmp_path / "models" / "legacy_model"
    shutil.copytree(tmp_path / "models" / "demo_model", legacy_model, ignore=shutil.ignore_patterns(".build"))
    legacy_cfg = yaml.safe_load((legacy_model / "config" / "pipeline_config.yml").read_text())
    legacy_cfg["pipelines"] = {
        "legacy_e2e": {"function": "pipeline", "module_path": "templates/pipelines/legacy_pipeline/pipeline.py"}
    }
    (legacy_model / "config" / "pipeline_config.yml").write_text(yaml.safe_dump(legacy_cfg))
    with caplog.at_level("WARNING"):
        assert validate_model("legacy_model")["valid"] is True
    assert "declares no SLOT_CONTRACTS" in caplog.text

    # Contract violations name the missing parameter.
    batch_component = tmp_path / "templates" / "serving" / "batch_predict" / "component.py"
    batch_component.write_text(
        batch_component.read_text().replace("    predictions: Output[Artifact],\n", "")
    )
    with pytest.raises(ValueError, match="predictions"):
        validate_model("churn_scoring")

    # Slots required by the pipeline template must be bound in pipeline_config.yml.
    churn_cfg_path = tmp_path / "models" / "churn_scoring" / "config" / "pipeline_config.yml"
    churn_cfg = yaml.safe_load(churn_cfg_path.read_text())
    del churn_cfg["components"]["batch_predict"]
    churn_cfg_path.write_text(yaml.safe_dump(churn_cfg))
    with pytest.raises(ValueError, match="missing required slot 'batch_predict'.*batch_scoring"):
        validate_model("churn_scoring")


def test_mdk_init_scaffold_is_owned_by_pipeline_templates(tmp_path, monkeypatch):
    """Plain `mdk init` copies the pipeline template's own scaffold; src/mdk hardcodes no slots, paths, or names."""
    monkeypatch.chdir(tmp_path)
    _write_minimal_fixture_repo(tmp_path)

    from mdk.cli.init import init
    from mdk.cli.main import main
    from mdk.cli.validate import validate_model

    # 1. A single scaffold in the catalog is selected automatically.
    assert main(["mdk", "init", "fraud_model"]) == 0
    model_dir = tmp_path / "models" / "fraud_model"
    cfg_text = (model_dir / "config" / "config.yml").read_text()
    pipe_text = (model_dir / "config" / "pipeline_config.yml").read_text()
    assert list(yaml.safe_load(pipe_text)["pipelines"]) == ["fraud_model_e2e"]
    assert "model_name: fraud-model-predictor" in cfg_text
    assert "training_pipeline_name: fraud_model_e2e" in cfg_text
    # Runtime placeholders are untouched and scaffold comments are preserved.
    assert '"{project_id}.{bq_dataset_id}.TODO_training_table"' in cfg_text
    assert cfg_text.startswith("# Fill in every TODO")
    assert pipe_text.startswith("# Scaffold owned by the e2e_ct_pipeline template")
    assert (model_dir / "state").is_dir()
    assert list(model_dir.rglob("*.py")) == []
    assert validate_model("fraud_model")["valid"] is True

    # 2. With several pipeline templates, the user picks one explicitly.
    _write_batch_scoring_pipeline_template(tmp_path)
    with pytest.raises(ValueError, match="--pipeline"):
        init(model_name="ambiguous_model")
    with pytest.raises(ValueError, match="not found"):
        init(model_name="ghost_model", pipeline="ghost_pipeline")
    with pytest.raises(ValueError, match="either"):
        init(model_name="both_model", from_model="demo_model", pipeline="batch_scoring")
    with pytest.raises(SystemExit):
        main(["mdk", "init", "both_model", "--from", "demo_model", "--pipeline", "batch_scoring"])
    assert main(["mdk", "init", "churn_scoring", "--pipeline", "batch_scoring"]) == 0
    churn_pipe = yaml.safe_load(
        (tmp_path / "models" / "churn_scoring" / "config" / "pipeline_config.yml").read_text()
    )
    assert list(churn_pipe["pipelines"]) == ["churn_scoring_nightly_scoring"]

    # 3. Without any scaffold, `mdk init` points to `--from` instead of inventing a config.
    shutil.rmtree(tmp_path / "templates" / "pipelines" / "e2e_ct_pipeline" / "scaffold")
    shutil.rmtree(tmp_path / "templates" / "pipelines" / "batch_scoring" / "scaffold")
    with pytest.raises(ValueError, match="--from"):
        init(model_name="no_scaffold_model")
    for name in ("ambiguous_model", "ghost_model", "both_model", "no_scaffold_model"):
        assert not (tmp_path / "models" / name).exists()


def test_mdk_init_from_rebases_names_without_imposing_conventions(tmp_path, monkeypatch):
    """`--from` must keep the client's naming (no hardcoded `_e2e` / `-predictor` / `-endpoint` suffixes)."""
    monkeypatch.chdir(tmp_path)
    demo_dir = _write_minimal_fixture_repo(tmp_path)
    src_dir = tmp_path / "models" / "churn"
    (src_dir / "config").mkdir(parents=True)
    (src_dir / "state").mkdir()
    pipe_cfg = yaml.safe_load((demo_dir / "config" / "pipeline_config.yml").read_text())
    pipe_cfg["pipelines"] = {"nightly_retrain": pipe_cfg["pipelines"]["demo_e2e"]}
    (src_dir / "config" / "pipeline_config.yml").write_text(yaml.safe_dump(pipe_cfg))
    (src_dir / "config" / "config.yml").write_text(
        yaml.safe_dump(
            {
                "general": {"model_name": "churn", "model_inference_reference": "champion"},
                "deployment": {"endpoint_name": "churn-online"},
                "model_monitoring": {
                    "model_monitor_display_name": "drift-watch",
                    "retraining": {"set_up_retraining": True, "training_pipeline_name": "nightly_retrain"},
                },
                "additional_pipeline_labels": {"nightly_retrain": {"team": "growth"}},
            }
        )
    )
    state = yaml.safe_load((demo_dir / "state" / "dev.yml").read_text())
    state["experiment_name"] = "ml-experiments"
    (src_dir / "state" / "dev.yml").write_text(yaml.safe_dump(state))

    from mdk.cli.main import main
    from mdk.cli.validate import validate_model

    assert main(["mdk", "init", "churn_v2", "--from", "churn"]) == 0
    new_dir = tmp_path / "models" / "churn_v2"
    new_pipe = yaml.safe_load((new_dir / "config" / "pipeline_config.yml").read_text())
    new_cfg = yaml.safe_load((new_dir / "config" / "config.yml").read_text())
    new_state = yaml.safe_load((new_dir / "state" / "dev.yml").read_text())
    assert list(new_pipe["pipelines"]) == ["churn_v2_nightly_retrain"]
    assert new_cfg["general"]["model_name"] == "churn-v2"
    assert new_cfg["deployment"]["endpoint_name"] == "churn-v2-online"
    assert new_cfg["model_monitoring"]["model_monitor_display_name"] == "churn-v2-drift-watch"
    assert new_cfg["model_monitoring"]["retraining"]["training_pipeline_name"] == "churn_v2_nightly_retrain"
    assert list(new_cfg["additional_pipeline_labels"]) == ["churn_v2_nightly_retrain"]
    assert new_state["experiment_name"] == "churn-v2-ml-experiments"
    assert validate_model("churn_v2")["pipelines"] == ["churn_v2_nightly_retrain"]


def test_compile_uses_declared_component_images_not_a_hardcoded_name(tmp_path, monkeypatch):
    """Any image flagged `component_image: true` can run slot components; undeclared images fail fast."""
    monkeypatch.chdir(tmp_path)
    model_dir = _write_minimal_fixture_repo(tmp_path)
    cfg_path = model_dir / "config" / "pipeline_config.yml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["images"]["standard"]["artifact"] = "ml-base:latest"
    for component in cfg["components"].values():
        component["image_artifact"] = "ml-base:latest"
    cfg_path.write_text(yaml.safe_dump(cfg))

    from mdk.pipeline_tools.compile_pipeline import compile_model_pipeline

    ar_repo = "us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo"
    digest = f"{ar_repo}/ml-base@sha256:abc123"
    spec = compile_model_pipeline(model_dir=model_dir, pipeline_name="demo_e2e", ar_repo=ar_repo, tags=[digest])
    assert digest in spec.read_text()

    cfg["components"]["train"]["image_artifact"] = "tabular-serving:latest"
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="component_image") as excinfo:
        compile_model_pipeline(model_dir=model_dir, pipeline_name="demo_e2e", ar_repo=ar_repo, tags=[digest])
    # The error names the exact file and image key to fix.
    assert "models/demo_model/config/pipeline_config.yml" in str(excinfo.value)
    assert "images.serving" in str(excinfo.value)


def test_compile_accepts_legacy_configs_without_component_image_flags(tmp_path, monkeypatch, caplog):
    """Configs written before `component_image` existed keep working: images used by components are inferred, with a warning."""
    monkeypatch.chdir(tmp_path)
    model_dir = _write_minimal_fixture_repo(tmp_path)
    cfg_path = model_dir / "config" / "pipeline_config.yml"
    cfg = yaml.safe_load(cfg_path.read_text())
    del cfg["images"]["standard"]["component_image"]
    cfg_path.write_text(yaml.safe_dump(cfg))

    from mdk.cli.validate import validate_model

    with caplog.at_level("WARNING"):
        assert validate_model("demo_model")["valid"] is True
    assert "component_image: true" in caplog.text
    assert "images.standard" in caplog.text


def test_infra_model_is_never_defaulted_to_a_demo_name(tmp_path, monkeypatch):
    """`mdk infra up` targets the only configured model or requires --model (no hardcoded demo default)."""
    monkeypatch.chdir(tmp_path)
    _write_minimal_fixture_repo(tmp_path)

    from mdk.cli.infra import resolve_infra_model
    from mdk.cli.main import parseCommandLine

    assert parseCommandLine(["mdk", "infra", "up"]).model is None
    assert resolve_infra_model(None) == "demo_model"
    assert resolve_infra_model("explicit_model") == "explicit_model"

    second = tmp_path / "models" / "second_model" / "config"
    second.mkdir(parents=True)
    (second / "pipeline_config.yml").write_text("lite: true\n")
    with pytest.raises(ValueError, match="--model"):
        resolve_infra_model(None)


def test_multi_pipeline_schedules_sibling_spec_upload_and_init_from_batch_cloning(tmp_path, monkeypatch):
    """Verifies schedules.<pipeline> resolution, null schedule cleanup, sibling spec uploads, and --from batch cloning."""
    monkeypatch.chdir(tmp_path)
    demo_dir = _write_minimal_fixture_repo(tmp_path)

    # Add register and batch_predict minimal slots + dual pipeline definitions in fixture repo
    reg_dir = tmp_path / "templates" / "registration" / "vertex_model_registry"
    reg_dir.mkdir(parents=True)
    (reg_dir / "component.py").write_text(
        """
from kfp import dsl
from kfp.dsl import Artifact, Input, Metrics, Model, Output
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "register"))
def register(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    trained_model: Input[Model],
    scalar_metrics: Input[Metrics],
    registered_model: Output[Artifact],
):
    pass
""".strip()
        + "\n"
    )
    bp_dir = tmp_path / "templates" / "serving" / "vertex_batch_prediction"
    bp_dir.mkdir(parents=True)
    (bp_dir / "component.py").write_text(
        """
from kfp import dsl
from kfp.dsl import Artifact, Output, OutputPath
import mdk.util.framework

@dsl.component(target_image=mdk.util.framework.getTargetImage(__file__, "batch_predict"))
def batch_predict(
    gcp_config_filename: str,
    pipeline_config_filename: str,
    general_config_filename: str,
    pipeline_job_name: str,
    batch_job_artifact: Output[Artifact],
    serving_target: Output[Artifact],
    run_monitoring: OutputPath(bool),
):
    with open(run_monitoring, "w") as f:
        f.write("true")
""".strip()
        + "\n"
    )
    train_pipe_dir = tmp_path / "templates" / "pipelines" / "ct_training_pipeline"
    train_pipe_dir.mkdir(parents=True)
    (train_pipe_dir / "pipeline.py").write_text(
        """
import os, pathlib
from kfp import dsl
import mdk.util.framework

SLOT_CONTRACTS = {
    "preprocess": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "train_dataset", "val_dataset", "test_dataset", "baseline_dataset_uri"},
    "train": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "train_dataset", "val_dataset", "trained_model", "train_metrics"},
    "evaluate": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "trained_model", "test_dataset", "scalar_metrics", "classification_metrics", "is_blessed"},
    "register": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "pipeline_job_name", "trained_model", "scalar_metrics", "registered_model"},
}

@dsl.pipeline(name="test-ct-train")
def pipeline(environment: str = "dev"):
    paths = mdk.util.framework.ModelPaths(model_dir=pathlib.Path(os.environ["MDK_ACTIVE_MODEL_DIR"]))
    pipe_cfg = paths.get_pipeline_config()
    p = mdk.util.framework.loadComponentSpec(pipe_cfg, "preprocess")(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config())
    t = mdk.util.framework.loadComponentSpec(pipe_cfg, "train")(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config(), train_dataset=p.outputs["train_dataset"], val_dataset=p.outputs["val_dataset"])
    e = mdk.util.framework.loadComponentSpec(pipe_cfg, "evaluate")(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config(), trained_model=t.outputs["trained_model"], test_dataset=p.outputs["test_dataset"])
    with dsl.If(e.outputs["is_blessed"] == True):
        mdk.util.framework.loadComponentSpec(pipe_cfg, "register")(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config(), pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER, trained_model=t.outputs["trained_model"], scalar_metrics=e.outputs["scalar_metrics"])
""".strip()
        + "\n"
    )
    batch_pipe_dir = tmp_path / "templates" / "pipelines" / "batch_inference_pipeline"
    batch_pipe_dir.mkdir(parents=True)
    (batch_pipe_dir / "pipeline.py").write_text(
        """
import os, pathlib
from kfp import dsl
import mdk.util.framework

SLOT_CONTRACTS = {
    "batch_predict": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "pipeline_job_name", "batch_job_artifact", "serving_target", "run_monitoring"},
    "monitor": {"gcp_config_filename", "pipeline_config_filename", "general_config_filename", "serving_target", "baseline_dataset_uri", "monitoring_job", "monitoring_schedule"},
}

@dsl.pipeline(name="test-batch-infer")
def pipeline(environment: str = "dev"):
    paths = mdk.util.framework.ModelPaths(model_dir=pathlib.Path(os.environ["MDK_ACTIVE_MODEL_DIR"]))
    pipe_cfg = paths.get_pipeline_config()
    bp = mdk.util.framework.loadComponentSpec(pipe_cfg, "batch_predict")(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config(), pipeline_job_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER)
    with dsl.If(bp.outputs["run_monitoring"] == True):
        mdk.util.framework.loadComponentSpec(pipe_cfg, "monitor")(gcp_config_filename=paths.get_gcp_config(environment), pipeline_config_filename=pipe_cfg, general_config_filename=paths.get_general_config(), serving_target=bp.outputs["serving_target"], baseline_dataset_uri="")
""".strip()
        + "\n"
    )

    # Create a dual-pipeline batch source model 'churn'
    churn_dir = tmp_path / "models" / "churn"
    (churn_dir / "config").mkdir(parents=True)
    (churn_dir / "state").mkdir(parents=True)
    shutil.copy(demo_dir / "state" / "dev.yml", churn_dir / "state" / "dev.yml")

    base_pipe = yaml.safe_load((demo_dir / "config" / "pipeline_config.yml").read_text())
    del base_pipe["components"]["serve"]
    base_pipe["components"]["register"] = {
        "function": "register",
        "module_path": "templates/registration/vertex_model_registry/component.py",
        "image_artifact": "standard:latest",
    }
    base_pipe["components"]["batch_predict"] = {
        "function": "batch_predict",
        "module_path": "templates/serving/vertex_batch_prediction/component.py",
        "image_artifact": "standard:latest",
    }
    base_pipe["pipelines"] = {
        "churn_training": {
            "function": "pipeline",
            "module_path": "templates/pipelines/ct_training_pipeline/pipeline.py",
        },
        "churn_inference": {
            "function": "pipeline",
            "module_path": "templates/pipelines/batch_inference_pipeline/pipeline.py",
        },
    }
    (churn_dir / "config" / "pipeline_config.yml").write_text(yaml.safe_dump(base_pipe))
    (churn_dir / "config" / "config.yml").write_text(
        yaml.safe_dump(
            {
                "environments": {
                    "prod": {
                        "schedules": {
                            "churn_training": "0 2 * * 0",
                            "churn_inference": "0 * * * *",
                        }
                    }
                },
                "general": {"model_name": "churn-predictor", "model_inference_reference": "champion"},
                "training": {"cron_schedule": "0 4 * * 1"},
                "schedules": {
                    "churn_training": None,
                    "churn_inference": "0 */4 * * *",
                },
                "batch_prediction": {
                    "input_uri": "bq://{project_id}.{bq_dataset_id}.churn_unlabeled",
                    "output_uri": "bq://{project_id}.{bq_dataset_id}.churn_predictions",
                },
                "model_monitoring": {
                    "model_monitor_display_name": "churn-monitor",
                    "retraining": {
                        "set_up_retraining": True,
                        "training_pipeline_name": "churn_training",
                        "inference_pipeline_name": "churn_inference",
                    },
                },
                "additional_pipeline_labels": {
                    "churn_training": {"role": "train"},
                    "churn_inference": {"role": "batch"},
                },
            }
        )
    )

    # 1. Verify `mdk init churn_v2 --from churn` re-keys schedules (top + environments) and output_uri table
    from mdk.cli.main import main
    from mdk.cli.run import run as cli_run
    from mdk.pipeline_tools.execute_pipeline import submit_model_pipeline
    from mdk.util.framework import ModelPaths

    assert main(["mdk", "init", "churn_v2", "--from", "churn"]) == 0
    cloned_cfg = yaml.safe_load((tmp_path / "models" / "churn_v2" / "config" / "config.yml").read_text())
    assert cloned_cfg["schedules"] == {
        "churn_v2_training": None,
        "churn_v2_inference": "0 */4 * * *",
    }
    assert cloned_cfg["environments"]["prod"]["schedules"] == {
        "churn_v2_training": "0 2 * * 0",
        "churn_v2_inference": "0 * * * *",
    }
    assert cloned_cfg["batch_prediction"]["output_uri"] == (
        "bq://{project_id}.{bq_dataset_id}.churn_v2_predictions"
    )

    # 2. Verify `mdk run churn_inference --skip-image-build` compiles BOTH sibling pipelines & uploads BOTH specs,
    #    and syncs ONLY churn_inference's schedule ('0 */4 * * *'), while running churn_training deletes stale schedule!
    uploaded_uris: list[str] = []
    fake_job = MagicMock()
    fake_job.resource_name = "projects/p/locations/us-central1/pipelineJobs/j1"
    stale_sched = MagicMock()
    stale_sched.resource_name = "projects/p/locations/us-central1/schedules/s-old"

    with (
        patch(
            "mdk.pipeline_tools.build_images.resolve_existing_model_images",
            return_value=["us-central1-docker.pkg.dev/fedex-mlops/ml-pipelines-repo/standard@sha256:111"],
        ),
        patch("mdk.util.storage.upload", side_effect=lambda src, dst: uploaded_uris.append(dst)),
        patch("google.cloud.aiplatform.init"),
        patch("google.cloud.aiplatform.Experiment.get_or_create", return_value=MagicMock()),
        patch("google.cloud.aiplatform.PipelineJob", return_value=fake_job),
        patch("google.cloud.aiplatform.PipelineJobSchedule.list", return_value=[]),
    ):
        cli_run(
            pipeline_name="churn_inference",
            environment="dev",
            local=False,
            lite=True,
            skip_image_build=True,
            wait=False,
        )

    churn_paths = ModelPaths(churn_dir)
    assert churn_paths.get_compiled_pipeline_path("churn_inference").is_file()
    assert churn_paths.get_compiled_pipeline_path("churn_training").is_file()
    assert any(u.endswith("/pipelines/churn/churn_inference.yml") for u in uploaded_uris)
    assert any(u.endswith("/pipelines/churn/churn_training.yml") for u in uploaded_uris)
    fake_job.create_schedule.assert_called_once()
    assert fake_job.create_schedule.call_args.kwargs["cron"] == "0 */4 * * *"
    assert fake_job.create_schedule.call_args.kwargs["max_concurrent_run_count"] == 1

    # Submitting churn_training (where schedules.churn_training is explicitly None) deletes any stale schedule
    fake_job.reset_mock()
    with (
        patch("mdk.util.storage.upload"),
        patch("google.cloud.aiplatform.init"),
        patch("google.cloud.aiplatform.Experiment.get_or_create", return_value=MagicMock()),
        patch("google.cloud.aiplatform.PipelineJob", return_value=fake_job),
        patch("google.cloud.aiplatform.PipelineJobSchedule.list", return_value=[stale_sched]),
    ):
        submit_model_pipeline(
            paths=churn_paths,
            pipeline_name="churn_training",
            compiled_spec=churn_paths.get_compiled_pipeline_path("churn_training"),
            environment="dev",
            display_name="churn-training-1",
            labels={},
            wait=False,
        )
    stale_sched.delete.assert_called_once()
    fake_job.create_schedule.assert_not_called()


def test_infra_up_exports_optional_spark_subnetwork_uri_to_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mdk infra up` writes spark_subnetwork_uri from Terraform outputs into state/<env>.yml."""
    import json

    _write_minimal_fixture_repo(tmp_path)
    (tmp_path / "infra" / "terraform-lite").mkdir(parents=True)
    (tmp_path / "services" / "ct_submission_service").mkdir(parents=True)
    (tmp_path / "services" / "ct_submission_service" / "Dockerfile").write_text("FROM scratch\n")
    monkeypatch.chdir(tmp_path)

    from mdk.cli.infra import infra

    tf_outputs = {
        "project_id": {"value": "test-proj"},
        "region": {"value": "us-central1"},
        "pipeline_service_account": {"value": "sa@test-proj.iam.gserviceaccount.com"},
        "data_bucket": {"value": "test-proj-dev-mdk-data"},
        "pipeline_staging_dir": {"value": "gs://test-proj-dev-mdk-data/staging"},
        "artifact_registry_repo": {"value": "us-central1-docker.pkg.dev/test-proj/ml-pipelines-repo"},
        "kfp_artifact_registry_repo": {"value": "https://us-central1-kfp.pkg.dev/test-proj/kfp-pipelines-repo"},
        "retrain_notification_channel": {"value": "projects/test-proj/notificationChannels/1"},
        "spark_subnetwork_uri": {
            "value": "projects/test-proj/regions/us-central1/subnetworks/mdk-spark-dev-subnet"
        },
    }

    def _fake_run_tf(_tf_dir, args, capture_json=False):
        if capture_json:
            return json.dumps(tf_outputs)
        return ""

    with (
        patch("mdk.cli.infra._run_tf", side_effect=_fake_run_tf),
        patch("mdk.cli.infra.build_and_push_image", return_value="img@sha256:abc"),
        patch("mdk.cli.infra.get_repo_root", return_value=tmp_path),
    ):
        state_path = infra(action="up", model="demo_model", environment="dev", project="test-proj")

    assert state_path is not None
    saved = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    assert (
        saved["spark_subnetwork_uri"]
        == "projects/test-proj/regions/us-central1/subnetworks/mdk-spark-dev-subnet"
    )


