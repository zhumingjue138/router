"""Shared A3 P4/PCP4 -> D16 configuration; no model libraries imported."""

import json
import re
from pathlib import Path

from make_router_layout import verified_ranks

KIT = Path(__file__).resolve().parent


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def worker_command(role, config, root):
    return [
        config.get("worker_python", "python3"),
        str(KIT / "workers/pd_workers.py"),
        role,
        "--ip",
        config[f"{role}_ip"],
        "--interface",
        config.get("interface", "enp196s0f0"),
        "--model",
        config["model"],
        "--max-model-len",
        "1048576",
        "--kv-base-port",
        str(config.get(f"{role}_kv_base", 31000 if role == "prefill" else 30100)),
        "--output-root",
        str(root),
    ]


def capacity(decode_run):
    values = []
    remote = Path(decode_run) / "remote-capacities.json"
    observed = read(remote) if remote.exists() else None
    for rank in range(16):
        log = Path(decode_run) / f"rank-{rank:02d}.log"
        found = (
            observed.get(log.name, [])
            if observed is not None
            else re.findall(r"\bKV cache size:\s*([\d,]+)\s+tokens", log.read_text(errors="replace"))
        )
        if not found:
            raise ValueError(f"Missing Decode capacity in {log}")
        values.append(min(int(item.replace(",", "")) for item in found))
    if min(values) <= 0:
        raise ValueError("Decode capacity must be positive")
    return min(values), values


def router_configuration(arm, binary, config, run, prefill_run=None, decode_run=None):
    run = Path(run)
    grpc = arm == "both"
    schema, base = ("grpc", 17100) if grpc else ("http", 7100)
    pools = {
        role: [f"{schema}://{config[role + '_ip']}:{base + r}" + (f"@{r}" if grpc else "") for r in range(count)]
        for role, count in (("prefill", 4), ("decode", 16))
    }
    policy = (
        {"default": "kv_aware", "program": "kv_aware", "prefill": "kv_aware", "native_decode": "kv_aware"}
        if grpc
        else "consistent_hash"
    )
    argv = [
        str(binary),
        "--host",
        "127.0.0.1",
        "--port",
        "18490",
        "--prometheus-host",
        "127.0.0.1",
        "--prometheus-port",
        "28510",
        "--vllm-pd-disaggregation",
        "--kv-connector",
        "nixl",
        "--intra-node-data-parallel-size",
        "16" if grpc else "1",
        "--max-payload-size",
        "33554432",
        "--request-timeout-secs",
        "3300",
        "--policy",
        json.dumps(policy) if grpc else policy,
    ]
    for role, urls in pools.items():
        for url in urls:
            argv += ["--" + role, url]
    # Pinned gRPC URLs are never expanded. The latest Router checks @rank
    # against this fallback bound; use 16 so D rank 15 is valid. With the
    # generic Nixl pull handoff, P's fallback dp_size is not transfer metadata:
    # the real P4/PCP4 geometry comes from the worker handoff JSON unchanged.
    extra = {
        "RUST_LOG": "info",
        "PYTHONUNBUFFERED": "1",
        "VLLM_ROUTER_PD_WSPT_PREFILL_TOKENS": "0",
        "VLLM_ROUTER_PD_WSPT_MAX_WAIT_SECONDS": "0",
    }
    program = None
    if grpc:
        if not prefill_run or not decode_run:
            raise ValueError("both needs the current P and D run directories")
        p_plan, d_plan = read(Path(prefill_run) / "plan.json"), read(Path(decode_run) / "plan.json")
        for role, plan, size in (("prefill", p_plan, 4), ("decode", d_plan, 16)):
            if plan["role"] != role or plan["dp"] != size or plan["ip"] != config[f"{role}_ip"]:
                raise ValueError(f"Wrong or stale {role} plan")
        ranks = verified_ranks(Path(prefill_run) / "worker-layout", 4)["ranks"]
        layout = {}
        expectations = {}
        sizes = set()
        for rank, row in enumerate(ranks):
            url = pools["prefill"][rank]
            base_url = url.rsplit("@", 1)[0]
            row = dict(row, model="dsv41", prefix_caching=True)
            sizes.add(row["hash_block_size"])
            layout[base_url] = {"ranks": [row]}
            # The global DP rank is pinned explicitly. Each URL hosts one engine,
            # not four/sixteen replicas; endpoint rank is not silently remapped to 0.
            command = read(Path(prefill_run) / f"rank-{rank:02d}-command.json")["argv"]
            event_config = json.loads(command[command.index("--kv-events-config") + 1])
            event = event_config["endpoint"].rsplit(":", 1)
            replay = event_config["replay_endpoint"].rsplit(":", 1)
            expectations[base_url] = {
                "rank": rank,
                "endpoint": f"{event[0]}:{int(event[1]) + rank}",
                "replay_endpoint": f"{replay[0]}:{int(replay[1]) + rank}",
                "topic": p_plan["topic"],
            }
        if len(sizes) != 1:
            raise ValueError(f"P hash block sizes differ: {sizes}")
        layout_path = run / "router-layout.json"
        save(layout_path, layout)
        save(run / "kv-event-expectations.json", expectations)
        # P/D's supervisor refreshes by BASE URL. Declare geometry by base and
        # let vLLM 0.32 Control.GetKvEventSources report the live global rank,
        # endpoints and boot topic. Rank-pinned static P/D sources would be
        # missed by this Router revision; manually indexing a one-item source
        # under a base would instead mislabel every nonzero rank as rank 0.
        argv += [
            "--kv-hybrid-layout",
            str(layout_path),
            "--kv-event-model",
            "dsv41",
            "--kv-event-block-size",
            str(sizes.pop()),
        ]
        count, per_rank = capacity(decode_run)
        metrics = {
            f"grpc://{config[role + '_ip']}:{17100 + r}": f"http://{config[role + '_ip']}:{7100 + r}"
            for role, size in (("prefill", 4), ("decode", 16))
            for r in range(size)
        }
        program = {
            "token_capacity_per_dp_rank": count,
            "metrics_base_urls": metrics,
            "enable_batch_gain_admission": False,
            "stats_window_size": 4,
            "queue_timeout_seconds": 3250,
            "pd": {
                "kv_events": True,
                "prefill_locality": True,
                "progress_ttl": True,
                "max_prefill_requests_per_target": 1,
                "max_decode_requests_per_target": 0,
                "warm_remote": False,
                "automatic_ttl": False,
                "local_append": False,
            },
        }
        save(run / "decode-capacities.json", per_rank)
        save(run / "program-config.json", program)
        argv += ["--enable-program-scheduling", "--program-scheduling-config-json", json.dumps(program)]
        extra.update(VLLM_ROUTER_TOKENIZER=config["model"], VLLM_ROUTER_L0_CACHE="1", VLLM_ROUTER_L1_CACHE="1")
    else:
        argv += ["--prefill-policy", "consistent_hash", "--decode-policy", "consistent_hash"]
    result = {
        "topology": "pd",
        "arm": arm,
        "connection": "grpc" if grpc else "http",
        "policy": policy,
        "program": program,
        "l0": grpc,
        "l1": grpc,
        "worker_urls": pools,
        "prefix_caching": {"prefill": True, "decode": False},
        "kv_scope": "Prefill cache reuse; Decode cache is disabled, so D KV scoring falls back to load",
        "worker_connector": "MooncakeHybridConnector",
        "router_connector": "nixl (opaque pull handoff)",
        "new_pooled_admission": "default/off; no opt-in override",
        "argv": argv,
        "environment": extra,
    }
    save(run / "configuration.json", result)
    return result


def client_command(config, run, concurrency, duration):
    return [
        config["agentx_bin"],
        "profile",
        "--url",
        "http://127.0.0.1:18490",
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        "dsv41",
        "--tokenizer",
        config["model"],
        "--tokenizer-trust-remote-code",
        "--concurrency",
        str(concurrency),
        "--random-seed",
        "42",
        "--benchmark-duration",
        str(duration),
        "--public-dataset",
        "semianalysis_cc_traces_weka_062126",
        "--max-context-length",
        "150000",
        "--export-level",
        "records",
        "--output-artifact-dir",
        str(Path(run) / "artifacts"),
    ]


def clean_environment(extra):
    import os

    result = dict(os.environ)
    for key in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "VLLM_ROUTER_TOKENIZER",
        "VLLM_ROUTER_L0_CACHE",
        "VLLM_ROUTER_L1_CACHE",
    ):
        result.pop(key, None)
    result.update(extra)
    return result
