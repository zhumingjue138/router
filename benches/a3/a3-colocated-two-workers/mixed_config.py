"""Two independent TP4/DP4 colocated workers; no P/D KV transfer connector."""

import ipaddress
import json
import os
from pathlib import Path

from make_router_layout import verified_ranks

KIT = Path(__file__).resolve().parent
DP, TP = 4, 4
ARMS = ("both", "consistent_hash")
ROUTER_PORTS = [18490, 28510]
STRIP_ENV = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "VLLM_ROUTER_TOKENIZER",
    "VLLM_ROUTER_L0_CACHE",
    "VLLM_ROUTER_L1_CACHE",
    "HCCL_INTRA_ROCE_ENABLE",
    "ASCEND_GLOBAL_RESOURCE_CONFIG",
    "MC_ASCEND_GLOBAL_RESOURCE_CONFIG",
    "MC_FORCE_TCP",
    "MC_USE_TENT",
    "MC_USE_TEV1",
    "HCCL_OP_EXPANSION_MODE",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def clean_environment(extra=None):
    result = dict(os.environ)
    for key in STRIP_ENV:
        result.pop(key, None)
    result.update(extra or {})
    return result


def validate(config):
    workers = config.get("workers", [])
    if len(workers) != 2:
        raise ValueError("This kit requires exactly two colocated workers on distinct A3 hosts")
    if workers[0].get("ssh") or not workers[1].get("ssh"):
        raise ValueError("workers[0] is local; workers[1] requires an SSH destination")
    names, addresses = set(), set()
    for worker in workers:
        name = worker["name"]
        if not name or not all(c.isalnum() or c in "_-" for c in name):
            raise ValueError("Worker names must be simple directory-safe identifiers")
        if name in names or worker["ip"] in addresses:
            raise ValueError("Worker names and host IPs must be distinct")
        names.add(name)
        addresses.add(worker["ip"])
        ip = ipaddress.ip_address(worker["ip"])
        if ip.version != 4 or ip.is_unspecified or ip.is_loopback or ip.is_multicast:
            raise ValueError("Use each host's routable service IPv4 address")
        devices = worker.get("devices", [])
        if len(devices) != TP * DP or len(set(devices)) != TP * DP or any(type(x) is not int or x < 0 for x in devices):
            raise ValueError("Each TP4/DP4 worker requires 16 distinct device IDs")
        if not worker.get("container") or not worker.get("interface"):
            raise ValueError("Each worker requires a container and service interface")
        ports = worker_ports(worker) + (ROUTER_PORTS if worker == workers[0] else [])
        if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
            raise ValueError("Worker/Router TCP ports overlap or are invalid")
    if not config.get("model") or not config.get("agentx_bin"):
        raise ValueError("model and agentx_bin are required")
    environment = config.get("worker_environment", {})
    if not isinstance(environment, dict) or any(not isinstance(v, str) for v in environment.values()):
        raise ValueError("worker_environment must contain string environment values")
    return config


def worker_ports(worker):
    return [
        worker["http_port"],
        worker["grpc_port"],
        *range(worker["event_base"], worker["event_base"] + DP),
        *range(worker["replay_base"], worker["replay_base"] + DP),
    ]


def url(worker, scheme="http"):
    return f"{scheme}://{worker['ip']}:{worker['grpc_port'] if scheme == 'grpc' else worker['http_port']}"


def worker_configuration(config, worker, run, topic):
    run = Path(run)
    events = {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": f"tcp://{worker['ip']}:{worker['event_base']}",
        "replay_endpoint": f"tcp://{worker['ip']}:{worker['replay_base']}",
        "topic": topic,
    }
    additional = {
        "ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": False},
        "enable_cpu_binding": True,
        "enable_fused_mc2": 1,
        "enable_flashcomm1": False,
        "enable_shared_expert_dp": True,
    }
    command = [
        config.get("vllm_bin", "vllm"),
        "serve",
        config["model"],
        "--host",
        "0.0.0.0",
        "--port",
        str(worker["http_port"]),
        "--grpc-port",
        str(worker["grpc_port"]),
        "--max-model-len",
        "150000",
        "--max-num-batched-tokens",
        "8192",
        "--served-model-name",
        "dsv41",
        "--gpu-memory-utilization",
        "0.9",
        "--max-num-seqs",
        "32",
        "--data-parallel-size",
        str(DP),
        "--tensor-parallel-size",
        str(TP),
        "--enable-expert-parallel",
        "--tokenizer-mode",
        "deepseek_v41",
        "--reasoning-parser",
        "deepseek_v41",
        "--tool-call-parser",
        "deepseek_v41",
        "--enable-auto-tool-choice",
        "--safetensors-load-strategy",
        "lazy",
        "--quantization",
        "ascend",
        "--block-size",
        "128",
        "--compilation-config",
        '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "--speculative-config",
        '{"method":"dspark","num_speculative_tokens":5}',
        "--async-scheduling",
        "--no-swa-bounded-replay",
        "--engram-config",
        '{"cpu_offload":true,"dp_shared_memory":true}',
        "--language-model-only",
        "--additional-config",
        json.dumps(additional),
        "--enable-prefix-caching",
        "--prefix-caching-hash-algo",
        "sha256_cbor",
        "--kv-events-config",
        json.dumps(events),
        "--enable-prefill-progress",
    ]
    extra = dict(config.get("worker_environment", {}))
    extra.update(
        {
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, worker["devices"])),
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_USE_RUST_FRONTEND": "1",
            "VLLM_RUST_FRONTEND_PATH": config.get("rust_frontend", "auto"),
            "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
            "VLLM_HOST_IP": worker["ip"],
            "HCCL_IF_IP": worker["ip"],
            "GLOO_SOCKET_IFNAME": worker["interface"],
            "TP_SOCKET_IFNAME": worker["interface"],
            "HCCL_SOCKET_IFNAME": worker["interface"],
            "HCCL_BUFFSIZE": "1024",
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,pinned_reserve_segment_size_mb:256",
            "PYTHONHASHSEED": "42",
            "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": "0",
            "V41_LAYOUT_AUDIT": str(run / "worker-layout"),
            "PYTHONUNBUFFERED": "1",
            "TMPDIR": "/tmp",
        }
    )
    extra["PYTHONPATH"] = os.pathsep.join(filter(None, (str(KIT / "worker-audit"), os.environ.get("PYTHONPATH"))))
    extra["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (os.environ.get("LD_LIBRARY_PATH"), "/usr/local/lib")))
    plan = {
        "topology": "two_colocated_workers",
        "name": worker["name"],
        "ip": worker["ip"],
        "model": config["model"],
        "dp": DP,
        "tp": TP,
        "topic": topic,
        "http_url": url(worker),
        "grpc_url": url(worker, "grpc"),
        "ports": worker_ports(worker),
    }
    return {"argv": command, "environment": extra, "plan": plan}


def router_configuration(arm, binary, config, run, snapshots=None):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    run = Path(run)
    grpc = arm == "both"
    urls = [url(w, "grpc" if grpc else "http") for w in config["workers"]]
    policy = {"default": "kv_aware", "program": "kv_aware"} if grpc else "consistent_hash"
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
        "--intra-node-data-parallel-size",
        str(DP),
        "--max-payload-size",
        "33554432",
        "--request-timeout-secs",
        "3300",
        "--policy",
        json.dumps(policy) if grpc else policy,
        "--worker-urls",
        *urls,
    ]
    extra = {"RUST_LOG": "info", "PYTHONUNBUFFERED": "1"}
    program, expectations = None, {}
    if grpc:
        layouts, capacities, block_sizes = {}, {}, set()
        for worker in config["workers"]:
            observed = (snapshots or {}).get(worker["name"], {})
            plan = observed.get("plan", {})
            if any(
                plan.get(key) != value
                for key, value in {
                    "name": worker["name"],
                    "ip": worker["ip"],
                    "model": config["model"],
                    "dp": DP,
                    "tp": TP,
                    "grpc_url": url(worker, "grpc"),
                    "http_url": url(worker),
                }.items()
            ) or not plan.get("topic"):
                raise ValueError(f"Wrong/stale mixed worker plan for {worker['name']}")
            rows = observed.get("layout", {}).get("ranks", [])
            if [row["rank"] for row in rows] != list(range(DP)):
                raise ValueError(f"Expected all four local DP ranks for {worker['name']}")
            if any(str(row.get("hash_seed")) != "42" for row in rows):
                raise ValueError("Worker hash seed differs from the benchmark seed")
            base = url(worker, "grpc")
            layouts[base] = observed["layout"]
            block_sizes.update(row["hash_block_size"] for row in rows)
            values = observed.get("capacities", [])
            if not values or min(values) <= 0:
                raise ValueError(f"No positive observed KV capacity for {worker['name']}")
            capacities[worker["name"]] = values
            pubs = [f"tcp://{worker['ip']}:{worker['event_base'] + rank}" for rank in range(DP)]
            replays = [f"tcp://{worker['ip']}:{worker['replay_base'] + rank}" for rank in range(DP)]
            topics = [plan["topic"]] * DP
            argv += [
                "--kv-event-source",
                base + "=" + ",".join(pubs),
                "--kv-event-replay-source",
                base + "=" + ",".join(replays),
                "--kv-event-topic",
                base + "=" + ",".join(topics),
            ]
            expectations[base] = {"ranks": list(range(DP)), "publishers": pubs, "replays": replays, "topics": topics}
        if len(block_sizes) != 1:
            raise ValueError(f"Incompatible hash block sizes across workers: {block_sizes}")
        layout_path = run / "router-layout.json"
        save(layout_path, layouts)
        save(run / "kv-event-expectations.json", expectations)
        save(run / "worker-capacities.json", capacities)
        argv += [
            "--kv-hybrid-layout",
            str(layout_path),
            "--kv-event-model",
            "dsv41",
            "--kv-event-block-size",
            str(block_sizes.pop()),
        ]
        program = {
            "token_capacity_per_dp_rank": min(min(v) for v in capacities.values()),
            "metrics_base_urls": {url(w, "grpc"): url(w) for w in config["workers"]},
            "enable_batch_gain_admission": False,
            "stats_window_size": 4,
            "queue_timeout_seconds": 3250,
        }
        argv += ["--enable-program-scheduling", "--program-scheduling-config-json", json.dumps(program)]
        save(run / "program-config.json", program)
        extra.update(VLLM_ROUTER_TOKENIZER=config["model"], VLLM_ROUTER_L0_CACHE="1", VLLM_ROUTER_L1_CACHE="1")
    result = {
        "topology": "two_colocated_workers",
        "arm": arm,
        "worker_urls": urls,
        "dp_per_worker": DP,
        "total_dp_targets": DP * len(urls),
        "connection": "grpc" if grpc else "http",
        "l0": grpc,
        "l1": grpc,
        "policy": policy,
        "program": program,
        "argv": argv,
        "environment": extra,
        "worker_connector": None,
        "cross_node_kv_transfer": False,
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


def snapshot_layout(run):
    return verified_ranks(Path(run) / "worker-layout", DP)
