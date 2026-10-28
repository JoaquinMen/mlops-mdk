"""Unit tests for ModelPaths, isolated .build/ KFP compilation, Cloud Build builder, auto_retraining, and CLI."""

from __future__ import annotations

import pathlib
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

    # Ensure zero .yml files were written under templates/
    template_ymls = list((tmp_path / "templates").rglob("*.yml"))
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
        )

    assert uri == "gs://fedex-mlops-data/retraining-configs/monitor-987654321/retraining_config.yml"
    payload = uploaded[uri]
    assert payload["project_id"] == "fedex-mlops"
    assert payload["training_pipeline_spec_uri"] == "gs://fedex-mlops-data/pipelines/demo_model/demo_e2e.yml"
    assert payload["model_dir"] == "models/demo_model"
    assert payload["parameters"]["environment"] == "dev"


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



