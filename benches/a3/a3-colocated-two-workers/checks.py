"""Read-only acceptance checks; never infer a pass from HTTP health alone."""

import json
import re
import urllib.request

from mixed_config import DP, url


def fetch(address, timeout=10):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(address, timeout=timeout) as response:
        return response.read().decode()


def metric_samples(text, name):
    pattern = re.compile(r"^" + re.escape(name) + r"(?:\{(.*)\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$")
    result = []
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        labels = {
            key: json.loads('"' + value + '"')
            for key, value in re.findall(r'(\w+)="((?:\\.|[^"\\])*)"', match.group(1) or "")
        }
        result.append((labels, float(match.group(2))))
    return result


def success_count(metrics):
    names = ("vllm:request_success_total", "vllm_request_success_total")
    if not any(name in metrics for name in names):
        raise ValueError("Worker metrics do not expose the vLLM successful-request counter")
    return sum(value for name in names for _, value in metric_samples(metrics, name))


def worker_counts(config):
    return {worker["name"]: success_count(fetch(url(worker) + "/metrics")) for worker in config["workers"]}


def coverage(before, after):
    if set(before) != set(after) or len(before) != 2:
        raise ValueError("Coverage requires both worker counters")
    deltas = {name: after[name] - before[name] for name in before}
    if any(value < 0 for value in deltas.values()):
        raise ValueError("Worker request counter reset during this experiment")
    return {
        "before": before,
        "after": after,
        "deltas": deltas,
        "both_workers_used": all(value > 0 for value in deltas.values()),
    }


def registry_check(config, arm, payload):
    scheme = "grpc" if arm == "both" else "http"
    expected = {f"{url(worker, scheme)}@{rank}" for worker in config["workers"] for rank in range(DP)}
    workers = payload.get("workers", [])
    actual = [worker.get("url") for worker in workers]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Expected exactly 8 DP targets, got {actual}")
    if any(worker.get("worker_type") != "regular" or worker.get("is_healthy") is not True for worker in workers):
        raise ValueError("All eight registry entries must be healthy regular workers")
    return {"expected": sorted(expected), "observed": payload, "verified": True}


def both_features(metrics):
    transitions = sum(value for _, value in metric_samples(metrics, "vllm_router_agent_aware_transitions_total"))
    hits = sum(
        value
        for labels, value in metric_samples(metrics, "vllm_router_kv_placement_lookups_total")
        if labels.get("result") == "hit"
    )
    return {
        "program_transitions": transitions,
        "verified_placement_hit_lookups": hits,
        "program_observed": transitions > 0,
        "kv_hit_observed": hits > 0,
    }
