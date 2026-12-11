"""CPU validation for the L4 TTL-only manifest-to-runtime-to-evidence path."""

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import (
    case_loader,
    log_summary,
    program_ttl,
    stack_launcher,
)

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture(params=["pd_merge_program_ttl", "pd_disagg_program_ttl"])
def manifest(request):
    path = Path(stack_launcher.__file__).parent / "cases" / f"{request.param}.json"
    return json.loads(path.read_text()), path


def fake_run(tmp_path, raw):
    case = SimpleNamespace(
        router=raw["router_params"],
        policy="consistent_hash",
        prefill_count=raw["workers"].get("prefill_count", 0),
        worker_count=4,
        router_bin="vllm-router",
        worker_protocol=raw["workers"]["protocol"],
        per_worker=raw["workers"]["per_worker"],
        model="selected-small-model",
        served_model_name="selected-small-model",
    )
    for i, capacity in enumerate([10000, 20000, 60000, 50000]):
        (tmp_path / f"engine{i}.log").write_text(
            f"GPU KV cache size: {capacity:,} tokens\n"
        )
    return SimpleNamespace(
        case=case,
        out=tmp_path,
        ports={
            "http": [8000, 8001, 8002, 8003],
            "grpc": [9000, 9001, 9002, 9003],
            "router": 7000,
            "metrics": 7001,
        },
    )


def test_manifests_require_a_selected_model_and_resolve_four_tp1_workers(
    manifest, monkeypatch, tmp_path
):
    raw, path = manifest
    assert raw["runtime"]["model"] is None
    assert raw["workers"]["count"] == 4
    assert raw["workers"]["per_worker"]["tensor_parallel_size"] == 1
    monkeypatch.delenv("MODEL", raising=False)
    with pytest.raises(RuntimeError, match="MODEL"):
        case_loader.load_router_policy_case(path)
    monkeypatch.setenv("MODEL", "selected-small-model")
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "/stub/vllm-rs")
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    case = case_loader.load_router_policy_case(path)
    assert case.model == "selected-small-model"
    assert case.concurrency == 8
    assert case.worker_protocol == "http"
    assert case.prefill_count == raw["workers"].get("prefill_count", 0)


def test_router_command_enables_ttl_without_kv_and_uses_actual_capacity(
    manifest, tmp_path
):
    raw, _ = manifest
    run = fake_run(tmp_path, raw)
    argv = stack_launcher.router_command(run)
    assert argv[argv.index("--policy") + 1] == "consistent_hash"
    assert "--enable-program-scheduling" in argv
    assert "--kv-aware-session-affinity-ttl-secs" not in argv
    config = json.loads(argv[argv.index("--program-scheduling-config-json") + 1])
    assert config["token_capacity_per_dp_rank"] == (
        47500 if run.case.prefill_count else 9500
    )
    assert config["prediction_profile"]["mode"] == "off"
    assert config["pd"]["automatic_ttl"] is False
    expected_workers = range(run.case.prefill_count, 4)
    assert set(config["metrics_base_urls"]) == {
        f"http://127.0.0.1:{8000 + i}" for i in expected_workers
    }
    assert (tmp_path / "program-scheduling-resolved.json").is_file()
    if run.case.prefill_count:
        assert argv.count("--prefill") == 2 and argv.count("--decode") == 2
        assert "--vllm-pd-disaggregation" in argv
    else:
        assert "--worker-urls" in argv
        assert "--vllm-pd-disaggregation" not in argv


def test_missing_capacity_stops_before_router_start(manifest, tmp_path):
    raw, _ = manifest
    run = fake_run(tmp_path, raw)
    (tmp_path / "engine3.log").write_text("model loaded; no KV capacity\n")
    with pytest.raises(ValueError, match="capacity"):
        stack_launcher.router_command(run)


def test_http_workers_do_not_depend_on_grpc_or_kv_event_discovery(manifest, tmp_path):
    raw, _ = manifest
    run = fake_run(tmp_path, raw)
    for i in range(4):
        argv = stack_launcher.engine_command(run, i)
        assert argv[:3] == ["vllm", "serve", "selected-small-model"]
        assert "--grpc-port" not in argv
        assert "--kv-events-config" not in argv
        if run.case.prefill_count:
            transfer = json.loads(argv[argv.index("--kv-transfer-config") + 1])
            assert transfer["kv_connector"] == "NixlConnector"
            assert transfer["kv_role"] == ("kv_producer" if i < 2 else "kv_consumer")
        else:
            assert "--kv-transfer-config" not in argv
    # No grpc ports are supplied: this would fail if discovery were attempted.
    stack_launcher._require_resolved_kv_events(SimpleNamespace(case=run.case))


@pytest.mark.parametrize(
    "change",
    [
        {"policy": "kv_aware"},
        {"enable_program_scheduling": False},
        {"request_ttl_seconds": 0},
        {"request_ttl_seconds": math.nan},
    ],
)
def test_unsupported_or_silently_disabled_ttl_settings_fail(change, manifest):
    raw, _ = manifest
    router = copy.deepcopy(raw["router_params"])
    router.update(change)
    with pytest.raises(ValueError):
        program_ttl.ttl_settings(
            router, prefill_count=raw["workers"].get("prefill_count", 0)
        )


def test_program_pd_requires_http_and_explicit_ttl():
    path = Path(stack_launcher.__file__).parent / "cases/pd_disagg_program_ttl.json"
    router = json.loads(path.read_text())["router_params"]
    router["protocol"] = "grpc"
    with pytest.raises(ValueError, match="HTTP"):
        program_ttl.ttl_settings(router, prefill_count=2)
    router["protocol"] = "http"
    router["program_scheduling_config_json"]["pd"]["explicit_ttl"] = False
    with pytest.raises(ValueError, match="explicit_ttl"):
        program_ttl.ttl_settings(router, prefill_count=2)


@pytest.mark.parametrize("encoded", [False, True])
def test_replay_ttl_hint_preserves_identity_prompt_and_sampling(encoded):
    identity = {
        "program_id": "session:lead",
        "task_id": "session",
        "session_id": "session",
        "agent_id": "lead",
        "expected_resume": True,
    }
    payload = {
        "model": "small",
        "prompt": [1, 2, 3],
        "seed": 42,
        "max_tokens": 9,
        "vllm_xargs": {
            "other": "kept",
            "agentic_context": json.dumps(identity) if encoded else identity,
        },
    }

    class Transport:
        def _body(self):
            return copy.deepcopy(payload)

    program_ttl.install_request_ttl(Transport, 2.0)
    actual = Transport()._body()
    context = actual["vllm_xargs"].pop("agentic_context")
    context = json.loads(context) if encoded else context
    assert context == {**identity, "kv_retention_ttl_seconds": 2.0}
    expected = copy.deepcopy(payload)
    expected["vllm_xargs"].pop("agentic_context")
    assert actual == expected


@pytest.mark.parametrize(
    "metrics,accepted",
    [
        (
            'vllm_router_agent_aware_transitions_total{reason="admit"} 2\nvllm_router_agent_aware_armed_ttl_seconds_count{source="request_hint"} 2\nvllm_router_agent_aware_armed_ttl_seconds_sum{source="request_hint"} 4\n',
            True,
        ),
        ('vllm_router_agent_aware_transitions_total{reason="admit"} 2\n', False),
        (
            'vllm_router_agent_aware_transitions_total{reason="admit"} 2\nvllm_router_agent_aware_armed_ttl_seconds_count{other_source="request_hint"} 2\nvllm_router_agent_aware_armed_ttl_seconds_sum{other_source="request_hint"} 4\n',
            False,
        ),
        (
            'vllm_router_agent_aware_transitions_total{reason="admit"} 2\nvllm_router_agent_aware_armed_ttl_seconds_count{source="request_hint"} 2\nvllm_router_agent_aware_armed_ttl_seconds_sum{source="request_hint"} 0\n',
            False,
        ),
        (
            'vllm_router_agent_aware_transitions_total{reason="admit"} 2\nvllm_router_agent_aware_armed_ttl_seconds_count{source="request_hint"} 2\nvllm_router_agent_aware_armed_ttl_seconds_sum{source="request_hint"} 4\nvllm_router_kv_placement_lookups_total{result="hit"} 1\n',
            False,
        ),
    ],
)
def test_publication_requires_positive_ttl_and_no_kv_activity(
    metrics, accepted, tmp_path
):
    after = tmp_path / "after"
    after.mkdir()
    (after / "router.prom").write_text(metrics)
    run = SimpleNamespace(
        case=SimpleNamespace(
            router={"enable_program_scheduling": True, "request_ttl_seconds": 2.0}
        ),
        out=tmp_path,
    )
    checks = log_summary._router_policy_checks(run)
    assert (not checks["errors"]) is accepted


def test_pinned_tracelab_override_cannot_change_the_ci_workload(monkeypatch, tmp_path):
    monkeypatch.setenv("TRACELAB_JSONL_URL", "https://example.invalid/changed-trace")

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Pinned replay must not download an override")

    monkeypatch.setattr(case_loader, "urlopen", unexpected_download)
    trace = tmp_path / "pinned.jsonl"
    content = b"pinned trace\n"
    trace.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    assert (
        case_loader.prepare_trace(trace, out_dir=tmp_path, expected_sha256=digest)
        == trace
    )
    trace.write_bytes(b"changed trace\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        case_loader.prepare_trace(trace, out_dir=tmp_path, expected_sha256=digest)
    assert not (tmp_path / "trace.jsonl").exists()
