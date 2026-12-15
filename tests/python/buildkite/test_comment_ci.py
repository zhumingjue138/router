"""Comment CI discovery, authorization, and single-test pipeline regression cases."""

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".buildkite/scripts"))
import comment_ci  # noqa: E402
import skip_docs  # noqa: E402

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

COMMIT = "a" * 40


@pytest.fixture
def request_env():
    return {
        "BUILDKITE_GITHUB_EVENT": "issue_comment",
        "BUILDKITE_PULL_REQUEST": "123",
        "BUILDKITE_COMMIT": COMMIT,
        "BUILDKITE_REPO": "https://github.com/example/router.git",
        "CI_COMMENT_GITHUB_TOKEN": "test-token",
    }


@pytest.fixture
def payload():
    return {
        "action": "created",
        "repository": {"full_name": "example/router"},
        "issue": {"number": 123, "pull_request": {}},
        "comment": {"body": "/ci", "user": {"login": "committer"}},
    }


@pytest.fixture
def github(monkeypatch):
    calls = []

    def request(method, path, token, body=None):
        assert token == "test-token"
        calls.append((method, path, body))
        if method == "POST":
            assert path == "/repos/example/router/issues/123/comments"
            return {"id": 456}
        if path.endswith("/permission"):
            return {"permission": "write", "role_name": "write"}
        assert path == "/repos/example/router/pulls/123"
        return {"head": {"sha": COMMIT}}

    monkeypatch.setattr(comment_ci, "github_request", request)
    return calls


@pytest.fixture
def uploads(monkeypatch):
    pipelines = []

    def run(command, *, input, text, check):
        assert command == ["buildkite-agent", "pipeline", "upload"]
        assert text and check
        pipelines.append(yaml.safe_load(input))

    monkeypatch.setattr(comment_ci.subprocess, "run", run)
    return pipelines


@pytest.mark.parametrize("body", ["/ci", " /ci\n", "/ci list"])
def test_list_current_jobs_without_builds(body, payload, request_env, github, uploads):
    payload["comment"]["body"] = body
    assert comment_ci.handle_comment(payload, request_env) == "listed"
    assert not uploads
    reply = github[-1][2]["body"]
    assert "/ci ready/grpc-pd-disagg-smoke" in reply
    assert "/ci ready/pd-disagg-smoke" in reply
    assert "/ci nightly/router-policy-perf-e2e" in reply
    assert COMMIT[:12] in reply
    assert "expands to multiple jobs" in reply


@pytest.mark.parametrize(
    "selector", ["grpc-pd-disagg-smoke", "ready/grpc-pd-disagg-smoke"]
)
def test_run_only_selected_smoke_and_original_build_prerequisites(
    selector, payload, request_env, github, uploads
):
    payload["comment"]["body"] = f"/ci {selector}"
    assert comment_ci.handle_comment(payload, request_env) == "scheduled"
    (pipeline,) = uploads
    assert [step["key"] for step in pipeline["steps"]] == [
        "build",
        "image-build",
        "grpc-pd-disagg-smoke",
    ]
    build, image, job = pipeline["steps"]
    assert build["group"] == ":hammer: Build"
    assert image["if"] == comment_ci.NVIDIA_IF
    assert image["depends_on"] == "build"
    assert set(job["depends_on"]) == {"build", "image-build"}
    assert "ROCM_ONLY" in job["if"]
    assert "labels" not in job["if"]
    assert "source_file_dependencies" not in job
    assert "mirror_hardwares" not in job
    container = job["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
    assert container["resources"]["requests"]["nvidia.com/gpu"] == 2
    assert job["agents"]["queue"] == "l4-k8s"
    assert "CI_COMMENT_GITHUB_TOKEN" not in json.dumps(pipeline)
    assert "scheduled" in github[-1][2]["body"]


def test_plugin_only_cpu_test_is_selectable_without_an_image_build(
    payload, request_env, github, uploads
):
    payload["comment"]["body"] = "/ci ready/:rust: Rust Unit Tests"
    assert comment_ci.handle_comment(payload, request_env) == "scheduled"
    (pipeline,) = uploads
    assert len(pipeline["steps"]) == 2
    build, job = pipeline["steps"]
    assert build["key"] == "build"
    assert job["label"] == ":rust: Rust Unit Tests"
    assert job["depends_on"] == ["build"]
    assert "RUST_IMAGE" in pipeline["env"]


@pytest.mark.parametrize("permission", ["none", "read", "triage"])
def test_membership_cannot_replace_repository_write_permission(
    permission, payload, request_env, uploads, monkeypatch
):
    payload["comment"]["author_association"] = "MEMBER"
    calls = []

    def request(method, path, token, body=None):
        calls.append(path)
        return {"permission": permission}

    monkeypatch.setattr(comment_ci, "github_request", request)
    with pytest.raises(ValueError, match="write access"):
        comment_ci.handle_comment(payload, request_env)
    assert calls == ["/repos/example/router/collaborators/committer/permission"]
    assert not uploads


def test_stale_pr_head_does_not_run_or_reply(payload, request_env, github, uploads):
    request_env["BUILDKITE_COMMIT"] = "b" * 40
    with pytest.raises(ValueError, match="PR head changed"):
        comment_ci.handle_comment(payload, request_env)
    assert not uploads
    assert all(call[0] == "GET" for call in github)


@pytest.mark.parametrize(
    "selector,error",
    [
        ("nonexistent-job", "unknown job"),
        (":rust: Rust Unit Tests", "ambiguous job"),
        ("nightly/pd-disagg-moriio-test", "expands to multiple jobs"),
    ],
)
def test_bad_selection_replies_without_uploading_full_ci(
    selector, error, payload, request_env, github, uploads
):
    payload["comment"]["body"] = f"/ci {selector}"
    with pytest.raises(ValueError, match=error):
        comment_ci.handle_comment(payload, request_env)
    assert not uploads
    assert error in github[-1][2]["body"]


@pytest.mark.parametrize(
    "body",
    ["ordinary comment", "please /ci", "/ci a\n/ci b", "/ci-cuda grpc-pd-disagg-smoke"],
)
def test_unrelated_or_multiline_comments_are_ignored(
    body, payload, request_env, github, uploads
):
    payload["comment"]["body"] = body
    assert comment_ci.handle_comment(payload, request_env) == "ignored"
    assert not github and not uploads


def test_comment_edits_are_ignored(payload, request_env, github, uploads):
    payload["action"] = "edited"
    assert comment_ci.handle_comment(payload, request_env) == "ignored"
    assert not github and not uploads


@pytest.mark.parametrize(
    "change,error",
    [
        ({"CI_COMMENT_GITHUB_TOKEN": ""}, "TOKEN is required"),
        ({"BUILDKITE_PULL_REQUEST": "124"}, "this build's pull request"),
        ({"BUILDKITE_REPO": "git@github.com:different/router.git"}, "does not match"),
    ],
)
def test_bad_context_is_rejected_before_api_calls(
    change, error, payload, request_env, github, uploads
):
    with pytest.raises(ValueError, match=error):
        comment_ci.handle_comment(payload, {**request_env, **change})
    assert not github and not uploads


def test_nvidia_job_does_not_bypass_rocm_only(payload, request_env, github, uploads):
    payload["comment"]["body"] = "/ci grpc-pd-disagg-smoke"
    request_env["ROCM_ONLY"] = "1"
    with pytest.raises(ValueError, match="ROCM_ONLY"):
        comment_ci.handle_comment(payload, request_env)
    assert not uploads


def test_new_yaml_job_automatically_appears_in_listing(tmp_path):
    document = {"steps": [{"label": "New test", "key": "new-test", "command": "true"}]}
    (tmp_path / "test-ready.yml").write_text(yaml.safe_dump(document), encoding="utf-8")
    jobs = comment_ci.catalog(tmp_path)
    assert "/ci ready/new-test" in comment_ci.list_reply(jobs, COMMIT)
    assert comment_ci.select_job("new-test", jobs)["step"]["command"] == "true"


@pytest.mark.parametrize(
    "extra,reason",
    [
        ({"depends_on": "another-test"}, "other test steps"),
        ({"if": 'build.source == "schedule"'}, "condition"),
        ({"skip": True}, "skipped"),
        ({"parallelism": 2}, "multiple jobs"),
    ],
)
def test_unsupported_jobs_are_listed_with_a_reason_and_cannot_run(
    tmp_path, extra, reason
):
    step = {"key": "test", "command": "true", **extra}
    (tmp_path / "test-ready.yml").write_text(
        yaml.safe_dump({"steps": [step]}), encoding="utf-8"
    )
    jobs = comment_ci.catalog(tmp_path)
    assert reason in comment_ci.list_reply(jobs, COMMIT)
    with pytest.raises(ValueError, match=reason):
        comment_ci.select_job("test", jobs)


def test_selection_does_not_mutate_original_job():
    jobs = comment_ci.catalog()
    original = copy.deepcopy(jobs)
    comment_ci.render_job(comment_ci.select_job("grpc-pd-disagg-smoke", jobs))
    assert jobs == original


def test_comment_bootstrap_bypasses_docs_only_and_normal_upload(
    payload, request_env, github, uploads, monkeypatch
):
    for key, value in request_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        skip_docs,
        "docs_only_change",
        lambda env: pytest.fail("comment cannot be filtered by changed paths"),
    )

    def webhook(command, **kwargs):
        assert command == ["buildkite-agent", "meta-data", "get", "buildkite:webhook"]
        return json.dumps(payload)

    monkeypatch.setattr(comment_ci.subprocess, "check_output", webhook)
    skip_docs.main()
    assert not uploads
    assert "grpc-pd-disagg-smoke" in github[-1][2]["body"]


def test_trusted_precheckout_gate_only_reads_permissions_and_pr_head(
    payload, request_env, github, uploads, monkeypatch, capsys
):
    for key, value in request_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        comment_ci.subprocess,
        "check_output",
        lambda *args, **kwargs: json.dumps(payload),
    )
    comment_ci.main(["--authorize-only"])
    assert "authorized" in capsys.readouterr().out
    assert len(github) == 2
    assert all(call[0] == "GET" for call in github)
    assert not uploads
