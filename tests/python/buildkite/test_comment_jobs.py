"""Native PR-comment selection reuses the existing Buildkite test jobs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".buildkite/scripts"))
import skip_docs  # noqa: E402
import upload_pipeline  # noqa: E402

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
BOOTSTRAP = ROOT / ".buildkite/bootstrap-upload-steps.yml"


@pytest.fixture
def comment_run(monkeypatch):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "issue_comment")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_LABELS", raising=False)
    monkeypatch.delenv("ROCM_ONLY", raising=False)
    monkeypatch.setattr(
        skip_docs,
        "docs_only_change",
        lambda env: pytest.fail("an explicit comment must bypass docs-only detection"),
    )
    monkeypatch.setattr(
        upload_pipeline,
        "resolve_changed_files",
        lambda env: pytest.fail("an explicit comment must bypass path filtering"),
    )
    uploads = []

    def upload(command, *, input, text, check):
        assert command == ["buildkite-agent", "pipeline", "upload"]
        assert text and check
        uploads.append(yaml.safe_load(input))

    monkeypatch.setattr(upload_pipeline.subprocess, "run", upload)

    def run(body, *, action="created", bootstrap=False):
        uploads.clear()

        def webhook(command, **kwargs):
            assert command == [
                "buildkite-agent",
                "meta-data",
                "get",
                "buildkite:webhook",
            ]
            return json.dumps({"action": action, "comment": {"body": body}})

        monkeypatch.setattr(upload_pipeline.subprocess, "check_output", webhook)
        if bootstrap:
            with pytest.raises(SystemExit) as result:
                skip_docs.main()
            return result.value.code, uploads
        result = upload_pipeline.main(
            ["--upload", "--filter-pr-changes", str(BOOTSTRAP)]
        )
        return result, uploads

    return run


@pytest.mark.parametrize(
    "selector,expected,image",
    [
        ("pd-disagg-smoke", "pd-disagg-smoke", True),
        ("ready/grpc-pd-disagg-smoke", "grpc-pd-disagg-smoke", True),
        ("kv-aware-hybrid-smoke", "kv-aware-hybrid-smoke", True),
        ("nightly/pd-disagg-test", "pd-disagg-test", True),
        ("grpc-pd-disagg-test", "grpc-pd-disagg-test", True),
        ("grpc-perf-e2e", "grpc-perf-e2e", True),
        ("router-policy-perf-e2e", "router-policy-perf-e2e", True),
        ("router-policy-pd-disagg-perf-e2e", "router-policy-pd-disagg-perf-e2e", True),
        ("l1-encode-perf-e2e", "l1-encode-perf-e2e", True),
        ("pd-disagg-moriio-smoke-job", "pd-disagg-moriio-smoke-job", False),
        ("pd-disagg-moriio-rdma-smoke", "pd-disagg-moriio-rdma-smoke", False),
        ("ready/:rust: Rust Unit Tests", ":rust: Rust Unit Tests", False),
        ("ready/:rust: Rust Integration Tests", ":rust: Rust Integration Tests", False),
        ("ready/:python: Python Tests", ":python: Python Tests", False),
        ("nightly/:rust: Rust Unit Tests", ":rust: Rust Unit Tests", False),
        (
            "nightly/:rust: Rust Integration Tests",
            ":rust: Rust Integration Tests",
            False,
        ),
        ("nightly/:python: Python Tests", ":python: Python Tests", False),
    ],
)
def test_native_comment_selects_one_existing_test_and_prerequisites(
    selector, expected, image, comment_run
):
    result, uploads = comment_run(f"/ci {selector}", bootstrap=True)
    assert result == 0
    (pipeline,) = uploads
    *prerequisites, job = pipeline["steps"]
    assert expected in (job.get("key"), job.get("label"))
    assert [step["key"] for step in prerequisites] == (
        ["build", "image-build"] if image else ["build"]
    )
    assert "RUST_IMAGE" in pipeline["env"]
    assert set(job["depends_on"]) == ({"build", "image-build"} if image else {"build"})
    assert "source_file_dependencies" not in job
    assert "mirror_hardwares" not in job
    assert "pull_request.labels" not in job.get("if", "")
    if image:
        assert prerequisites[-1]["if"] == 'build.env("ROCM_ONLY") != "1"'
        assert "ROCM_ONLY" in job["if"]


def test_exact_label_selects_the_two_gpu_smoke(comment_run):
    result, uploads = comment_run(
        "/ci :satellite: gRPC P/D Disaggregation Smoke (2 GPUs)"
    )
    assert result == 0
    job = uploads[0]["steps"][-1]
    assert job["key"] == "grpc-pd-disagg-smoke"
    container = job["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
    assert container["resources"]["requests"]["nvidia.com/gpu"] == 2
    assert "ready and L4 and cards_2" in str(job["command"])


def test_multiple_gpu_jobs_share_builds_without_serializing_tests(comment_run):
    result, uploads = comment_run(
        "/ci ready/pd-disagg-smoke\n/ci ready/grpc-pd-disagg-smoke",
        bootstrap=True,
    )
    assert result == 0
    (pipeline,) = uploads
    assert [step["key"] for step in pipeline["steps"]] == [
        "build",
        "image-build",
        "pd-disagg-smoke",
        "grpc-pd-disagg-smoke",
    ]
    for job in pipeline["steps"][2:]:
        assert set(job["depends_on"]) == {"build", "image-build"}


def test_one_comment_can_select_cpu_cuda_and_rocm_across_tiers(comment_run):
    result, uploads = comment_run(
        "/ci ready/:rust: Rust Unit Tests\n"
        "/ci merge/pd-disagg-moriio-smoke-job\n"
        "/ci nightly/grpc-pd-disagg-test",
        bootstrap=True,
    )
    assert result == 0
    (pipeline,) = uploads
    build, image, cpu, rocm, cuda = pipeline["steps"]
    assert (build["key"], image["key"]) == ("build", "image-build")
    assert cpu["label"] == ":rust: Rust Unit Tests"
    assert rocm["key"] == "pd-disagg-moriio-smoke-job"
    assert cuda["key"] == "grpc-pd-disagg-test"
    assert cpu["depends_on"] == rocm["depends_on"] == ["build"]
    assert set(cuda["depends_on"]) == {"build", "image-build"}
    assert "RUST_IMAGE" in pipeline["env"]
    assert "ROCM_VLLM_IMAGE" in pipeline["env"]


def test_multiple_cpu_jobs_do_not_add_an_image_build(comment_run):
    result, uploads = comment_run(
        "/ci ready/:rust: Rust Unit Tests\n/ci nightly/:rust: Rust Unit Tests"
    )
    assert result == 0
    (pipeline,) = uploads
    build, ready, nightly = pipeline["steps"]
    assert build["key"] == "build"
    assert ready["label"] == nightly["label"] == ":rust: Rust Unit Tests"
    assert ready["depends_on"] == nightly["depends_on"] == ["build"]
    assert "if" not in nightly


def test_repeated_keys_tier_prefixes_and_labels_select_each_job_once(comment_run):
    result, uploads = comment_run(
        "/ci grpc-pd-disagg-smoke\n"
        "/ci ready/grpc-pd-disagg-smoke\n"
        "/ci :satellite: gRPC P/D Disaggregation Smoke (2 GPUs)"
    )
    assert result == 0
    (pipeline,) = uploads
    assert [step["key"] for step in pipeline["steps"]] == [
        "build",
        "image-build",
        "grpc-pd-disagg-smoke",
    ]


def test_multiline_comments_allow_blank_lines_crlf_and_outer_whitespace(comment_run):
    result, uploads = comment_run(
        " \r\n /ci pd-disagg-smoke \r\n\r\n\t/ci grpc-pd-disagg-smoke\t\r\n"
    )
    assert result == 0
    assert [step["key"] for step in uploads[0]["steps"][-2:]] == [
        "pd-disagg-smoke",
        "grpc-pd-disagg-smoke",
    ]


@pytest.mark.parametrize(
    "invalid",
    ["unknown-job", ":rust: Rust Unit Tests", "pd-disagg-moriio-test"],
)
@pytest.mark.parametrize("invalid_first", [False, True])
def test_one_invalid_selection_rejects_the_entire_batch(
    invalid, invalid_first, comment_run
):
    lines = ["/ci pd-disagg-smoke", f"/ci {invalid}"]
    if invalid_first:
        lines.reverse()
    result, uploads = comment_run("\n".join(lines), bootstrap=True)
    assert result == 1
    assert not uploads


def test_rocm_only_rejects_the_whole_cpu_and_cuda_batch(comment_run, monkeypatch):
    monkeypatch.setenv("ROCM_ONLY", "1")
    result, uploads = comment_run(
        "/ci ready/:rust: Rust Unit Tests\n/ci pd-disagg-smoke"
    )
    assert result == 1
    assert not uploads


@pytest.mark.parametrize("python_tiers", [("ready", "nightly"), ("nightly", "ready")])
def test_python_jobs_sharing_artifacts_cannot_run_together(
    python_tiers, comment_run, capsys
):
    body = "/ci pd-disagg-smoke\n" + "\n".join(
        f"/ci {tier}/:python: Python Tests" for tier in python_tiers
    )
    result, uploads = comment_run(body, bootstrap=True)
    assert result == 1
    assert not uploads
    assert "share a build directory" in capsys.readouterr().err


def test_one_python_job_can_be_deduplicated_and_combined_with_other_tests(comment_run):
    result, uploads = comment_run(
        "/ci ready/:python: Python Tests\n"
        "/ci ready/:python: Python Tests\n"
        "/ci nightly/:rust: Rust Unit Tests\n"
        "/ci grpc-pd-disagg-smoke"
    )
    assert result == 0
    (pipeline,) = uploads
    assert len(pipeline["steps"]) == 5
    python, rust, cuda = pipeline["steps"][2:]
    assert python["label"] == ":python: Python Tests"
    assert rust["label"] == ":rust: Rust Unit Tests"
    assert cuda["key"] == "grpc-pd-disagg-smoke"


@pytest.mark.parametrize(
    "body",
    [
        "/ci",
        "/ci list",
        "/ci unknown-job",
        "/ci :rust: Rust Unit Tests",
        "/ci pd-disagg-moriio-test",
        "/ci pd-disagg-moriio-rdma-test",
        "/ci pd-disagg-smoke\nthanks",
        "/ci pd-disagg-smoke\n/ci",
        "/ci pd-disagg-smoke grpc-pd-disagg-smoke",
        "please /ci pd-disagg-smoke",
        "/ci-cuda pd-disagg-smoke",
    ],
)
def test_invalid_or_nonindependent_requests_do_not_upload_anything(
    body, comment_run, capsys
):
    result, uploads = comment_run(body, bootstrap=True)
    assert result == 1
    assert not uploads
    assert "Comment CI:" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["edited", "deleted"])
def test_only_new_comments_can_upload(action, comment_run):
    result, uploads = comment_run("/ci pd-disagg-smoke", action=action)
    assert result == 1
    assert not uploads


def test_non_pr_comment_fails_before_reading_webhook(comment_run, monkeypatch):
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    result, uploads = comment_run("/ci pd-disagg-smoke")
    assert result == 1
    assert not uploads


def test_nvidia_request_preserves_rocm_only_exclusion(comment_run, monkeypatch):
    monkeypatch.setenv("ROCM_ONLY", "1")
    result, uploads = comment_run("/ci pd-disagg-smoke")
    assert result == 1
    assert not uploads


def test_metadata_failure_cannot_fall_back_to_the_full_pipeline(monkeypatch, capsys):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "issue_comment")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")

    def unavailable(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(upload_pipeline.subprocess, "check_output", unavailable)
    monkeypatch.setattr(
        upload_pipeline.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("metadata failure cannot upload anything"),
    )
    assert upload_pipeline.main(["--upload", str(BOOTSTRAP)]) == 1
    assert "Comment CI:" in capsys.readouterr().err


@pytest.mark.parametrize("event", ["pull_request", "push", "schedule"])
def test_regular_events_still_upload_the_original_bootstrap(event, monkeypatch):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", event)
    monkeypatch.setattr(skip_docs, "docs_only_change", lambda env: False)
    calls = []
    monkeypatch.setattr(
        skip_docs.subprocess, "run", lambda *args, **kwargs: calls.append(args[0])
    )
    skip_docs.main()
    assert calls == [["buildkite-agent", "pipeline", "upload", str(BOOTSTRAP)]]


@pytest.mark.parametrize(
    "extra,error",
    [
        ({"depends_on": "another-test"}, "other test steps"),
        ({"if": 'build.source == "schedule"'}, "condition"),
        ({"if": False}, "condition"),
        ({"skip": True}, "skipped"),
        ({"parallelism": 2}, "multiple jobs"),
    ],
)
def test_selection_rejects_unsupported_target(tmp_path, extra, error):
    step = {"key": "example", "command": "true", **extra}
    for tier in ("ready", "merge", "nightly"):
        (tmp_path / f"test-{tier}.yml").write_text(
            yaml.safe_dump({"steps": [step] if tier == "ready" else []}),
            encoding="utf-8",
        )
    bootstrap = tmp_path / "bootstrap-upload-steps.yml"
    bootstrap.write_text("steps: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        upload_pipeline.render_comment_jobs(["example"], bootstrap)


@pytest.fixture
def sample_pipelines(tmp_path):
    bootstrap = tmp_path / "bootstrap-upload-steps.yml"
    bootstrap.write_text(
        yaml.safe_dump({"env": {"VALUE": "bootstrap"}, "steps": []}),
        encoding="utf-8",
    )
    for tier in ("ready", "merge", "nightly"):
        (tmp_path / f"test-{tier}.yml").write_text(
            yaml.safe_dump(
                {
                    "env": {"VALUE": "pipeline"},
                    "steps": [
                        {
                            "group": tier,
                            "env": {"VALUE": "group", "GROUP": tier},
                            "steps": [
                                {
                                    "key": f"{tier}-job",
                                    "label": f"{tier} example",
                                    "command": "true",
                                    "env": {"VALUE": "job"},
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    return bootstrap


def test_each_selected_job_preserves_its_inherited_environment(sample_pipelines):
    pipeline = yaml.safe_load(
        upload_pipeline.render_comment_jobs(
            ["ready/ready-job", "nightly/nightly-job"], sample_pipelines
        )
    )
    assert pipeline["env"] == {"VALUE": "pipeline"}
    ready, nightly = pipeline["steps"]
    assert ready["env"] == {"VALUE": "job", "GROUP": "ready"}
    assert nightly["env"] == {"VALUE": "job", "GROUP": "nightly"}


def test_conflicting_tier_environment_rejects_a_batch(sample_pipelines):
    path = sample_pipelines.with_name("test-nightly.yml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["env"]["VALUE"] = "different"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting environment"):
        upload_pipeline.render_comment_jobs(
            ["ready/ready-job", "nightly/nightly-job"], sample_pipelines
        )


def test_environment_declared_in_only_one_tier_cannot_leak_to_other_jobs(
    sample_pipelines,
):
    path = sample_pipelines.with_name("test-nightly.yml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["env"]["NIGHTLY_ONLY"] = "1"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting environment"):
        upload_pipeline.render_comment_jobs(
            ["ready/ready-job", "nightly/nightly-job"], sample_pipelines
        )


def test_conflicting_step_keys_are_not_deduplicated(sample_pipelines):
    path = sample_pipelines.with_name("test-nightly.yml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["steps"][0]["steps"][0]["key"] = "ready-job"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting keys"):
        upload_pipeline.render_comment_jobs(
            ["ready/ready-job", "nightly/ready-job"], sample_pipelines
        )
