"""TTL-only perf controls, resolved capacity, and mechanism evidence."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any


def ttl_settings(
    router: dict[str, Any], *, prefill_count: int
) -> dict[str, Any] | None:
    enabled = router.get("enable_program_scheduling", False)
    if type(enabled) is not bool:
        raise ValueError("enable_program_scheduling must be a boolean")
    config = router.get("program_scheduling_config_json")
    ttl = router.get("request_ttl_seconds")
    if not enabled:
        if config is not None or ttl is not None:
            raise ValueError(
                "Program config / request TTL requires enable_program_scheduling"
            )
        return None
    if not isinstance(config, dict):
        raise ValueError("TTL-only perf requires a Program config object")
    if type(ttl) not in (int, float) or not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("request_ttl_seconds must be finite and positive")
    if (
        router.get("policy") != "consistent_hash"
        or router.get("kv_aware_session_affinity_ttl_secs") is not None
    ):
        raise ValueError("TTL-only perf uses consistent_hash without KV-aware affinity")
    if prefill_count and router.get("protocol", "grpc") != "http":
        raise ValueError("Program P/D on the target Router revision requires HTTP")
    prediction = config.get("prediction_profile")
    if not isinstance(prediction, dict) or prediction.get("mode") != "off":
        raise ValueError("TTL-only perf requires workflow prediction off")
    if config.get("enable_batch_gain_admission") is not False or config.get(
        "binding_only", False
    ):
        raise ValueError(
            "TTL-only perf requires full scheduling with batch gain disabled"
        )
    maximum = config.get("max_acting_ttl_seconds")
    if type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < ttl:
        raise ValueError("max_acting_ttl_seconds must cover the request TTL")
    pd = config.get("pd", {})
    if not isinstance(pd, dict):
        raise ValueError("pd settings must be an object")
    if any(
        pd.get(key, False)
        for key in ("warm_remote", "local_append", "automatic_ttl", "kv_events")
    ):
        raise ValueError(
            "TTL-only perf disables warm/local/automatic-PD/KV-event features"
        )
    if prefill_count and pd.get("explicit_ttl") is not True:
        raise ValueError("P/D fixed TTL requires pd.explicit_ttl=true")
    return copy.deepcopy(config)


def resolved_program_config(run) -> dict[str, Any] | None:
    config = ttl_settings(run.case.router, prefill_count=run.case.prefill_count)
    if config is None:
        return None
    capacity = config.get("token_capacity_per_dp_rank")
    observed = {}
    if capacity == "auto":
        for worker in range(run.case.prefill_count, run.case.worker_count):
            path = run.out / f"engine{worker}.log"
            values = re.findall(
                r"(?:GPU|NPU) KV cache size:\s*([\d,]+)\s+tokens",
                path.read_text(encoding="utf-8", errors="replace"),
            )
            if not values or any(int(value.replace(",", "")) <= 0 for value in values):
                raise ValueError(
                    f"Missing positive per-rank KV token capacity in {path}"
                )
            observed[str(worker)] = min(int(value.replace(",", "")) for value in values)
        capacity = math.floor(0.95 * min(observed.values()))
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("Program capacity must be 'auto' or a positive token count")
    config["token_capacity_per_dp_rank"] = capacity
    scheme = run.case.router.get("protocol", "grpc")
    key = "http" if scheme == "http" else "grpc"
    config["metrics_base_urls"] = {
        f"{scheme}://127.0.0.1:{run.ports[key][i]}": f"http://127.0.0.1:{run.ports['http'][i]}"
        for i in range(run.case.prefill_count, run.case.worker_count)
    }
    (run.out / "program-scheduling-resolved.json").write_text(
        json.dumps(
            {
                "request_ttl_seconds": run.case.router["request_ttl_seconds"],
                "observed_capacity_tokens": observed,
                "config": config,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return config


def install_request_ttl(transport, seconds: float) -> None:
    """Add a hint to the existing canonical identity; preserve every other field."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid replay TTL")
    original = transport._body

    def body(self, *args, **kwargs):
        payload = original(self, *args, **kwargs)
        context = payload["vllm_xargs"]["agentic_context"]
        encoded = isinstance(context, str)
        context = json.loads(context) if encoded else dict(context)
        if not isinstance(context, dict) or not context.get("program_id"):
            raise ValueError("TTL replay requires the original Program identity")
        context["kv_retention_ttl_seconds"] = seconds
        payload["vllm_xargs"]["agentic_context"] = (
            json.dumps(context) if encoded else context
        )
        return payload

    transport._body = body


def mechanism_checks(path: Path, *, expected_ttl_seconds: float) -> dict[str, Any]:
    counters = {
        "program_transitions": 0.0,
        "hint_ttl_count": 0.0,
        "hint_ttl_seconds": 0.0,
        "kv_lookups": 0.0,
    }
    errors = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {"errors": [f"TTL metrics snapshot unavailable: {exc}"]}
    names = {
        "vllm_router_agent_aware_transitions_total": "program_transitions",
        "vllm_router_agent_aware_armed_ttl_seconds_count": "hint_ttl_count",
        "vllm_router_agent_aware_armed_ttl_seconds_sum": "hint_ttl_seconds",
        "vllm_router_kv_placement_lookups_total": "kv_lookups",
    }
    for line in lines:
        match = re.fullmatch(r"([\w:]+)(\{[^}]*\})?\s+(\S+)(?:\s+\S+)?", line.strip())
        if not match or match[1] not in names:
            continue
        field = names[match[1]]
        labels = dict(re.findall(r'([a-zA-Z_][\w]*)="([^"\\]*)"', match[2] or ""))
        if field.startswith("hint_ttl") and labels.get("source") != "request_hint":
            continue
        try:
            value = float(match[3])
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0:
            errors.append(f"Invalid TTL mechanism counter: {match[1]}")
        else:
            counters[field] += value
    if any(not math.isfinite(value) for value in counters.values()):
        errors.append("TTL mechanism counter overflow")
    if not all(
        counters[field] > 0
        for field in ("program_transitions", "hint_ttl_count", "hint_ttl_seconds")
    ):
        errors.append(
            "TTL-only requires Program activity and a positive armed request-hint TTL"
        )
    elif not math.isclose(
        counters["hint_ttl_seconds"] / counters["hint_ttl_count"],
        expected_ttl_seconds,
        rel_tol=1e-6,
    ):
        errors.append("Armed TTL differs from the configured request TTL")
    if counters["kv_lookups"] > 0:
        errors.append("TTL-only unexpectedly exercised KV-aware placement lookups")
    return {"mode": "program_ttl_only", **counters, "errors": errors}
