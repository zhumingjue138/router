#!/usr/bin/env python3
"""Launch one A3 role: Prefill DP4/PCP4/TP1 or Decode DP16/PCP1/TP1."""

import argparse
import datetime as dt
import ipaddress
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

KIT = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("prefill", "decode"))
    parser.add_argument("--ip", required=True, help="local service IPv4 address, not the peer address")
    parser.add_argument("--interface", required=True, help="local NIC returned by ip route get PEER_IP")
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("MODEL_PATH", "/home/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8")))
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "agentx-a3/pd-workers")
    parser.add_argument("--vllm-bin", default="vllm")
    parser.add_argument("--http-base", type=int, default=7100)
    parser.add_argument("--grpc-base", type=int, default=17100)
    parser.add_argument("--dp-rpc-port", type=int, default=12321)
    parser.add_argument("--kv-base-port", type=int,
                        help="override this role's Mooncake handshake base port (uses 16 consecutive ports)")
    parser.add_argument("--max-model-len", type=int, default=1048576,
                        help="worker context limit; defaults to the official A3 P/D value 1048576")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if ipaddress.ip_address(args.ip).version != 4:
        parser.error("use the local IPv4 service address for this initial setup")
    if not 1 <= args.max_model_len <= 1048576:
        parser.error("max-model-len must be in 1..1048576")
    args.model = args.model.resolve()
    args.output_root = args.output_root.resolve()
    for port in role_ports(args):
        if not 1 <= port <= 65535:
            parser.error(f"invalid port {port}")
    if len(role_ports(args)) != len(set(role_ports(args))):
        parser.error("configured ports overlap")
    return args


def topology(role):
    return (4, 4) if role == "prefill" else (16, 1)


def bases(role):
    return (30000, 23500, 23600) if role == "prefill" else (30100, 24500, 24600)


def configured_bases(args):
    kv, event, replay = bases(args.role)
    return (kv if args.kv_base_port is None else args.kv_base_port), event, replay


def role_ports(args):
    dp, _ = topology(args.role)
    kv, event, replay = configured_bases(args)
    return [args.dp_rpc_port, *range(args.http_base, args.http_base + dp),
            *range(args.grpc_base, args.grpc_base + dp), *range(kv, kv + 16),
            *range(event, event + dp), *range(replay, replay + dp)]


def check_ports_available(args):
    failures = []
    for port in role_ports(args):
        try:
            with socket.socket() as sock:
                sock.bind(("0.0.0.0", port))
        except OSError as error:
            failures.append(f"TCP {port}: {error}")
    if failures:
        raise RuntimeError(
            f"{args.role} startup port check failed before launching workers:\n"
            + "\n".join(failures)
            + "\nInspect the owning services before stopping anything or changing ports."
        )


def rank_config(args, rank, run, topic):
    dp, pcp = topology(args.role)
    kv, event, replay = configured_bases(args)
    prefill = args.role == "prefill"
    connector = {"kv_connector": "MooncakeHybridConnector", "kv_role": "kv_producer" if prefill else "kv_consumer",
                 "kv_port": kv, "kv_connector_extra_config": {
                     "prefill": {"dp_size": 4, "tp_size": 1}, "decode": {"dp_size": 16, "tp_size": 1}}}
    additional = ({"enable_cpu_binding": True, "enable_fused_mc2": 2, "enable_flashcomm1": False,
                   "multistream_overlap_shared_expert": False} if prefill else {
                      "ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": False},
                      "enable_cpu_binding": True, "multistream_overlap_shared_expert": True,
                      "recompute_scheduler_enable": True})
    command = [args.vllm_bin, "serve", str(args.model), "--host", "0.0.0.0",
               "--port", str(args.http_base + rank), "--grpc-port", str(args.grpc_base + rank),
               "--data-parallel-size", str(dp), "--data-parallel-size-local", "1",
               "--data-parallel-rank", str(rank), "--data-parallel-address", args.ip,
               "--data-parallel-rpc-port", str(args.dp_rpc_port), "--tensor-parallel-size", "1",
               "--prefill-context-parallel-size", str(pcp), "--enable-expert-parallel", "--seed", "1024",
               "--served-model-name", "dsv41", "--max-model-len", str(args.max_model_len),
               "--max-num-batched-tokens", "8192" if prefill else "512",
               "--max-num-seqs", "16" if prefill else "72",
               "--speculative-config", '{"method":"dspark","num_speculative_tokens":5}',
               "--trust-remote-code", "--block-size", "128", "--tokenizer-mode", "deepseek_v41",
               "--reasoning-parser", "deepseek_v41", "--tool-call-parser", "deepseek_v41",
               "--enable-auto-tool-choice", "--safetensors-load-strategy", "lazy",
               "--gpu-memory-utilization", "0.9" if prefill else "0.95", "--quantization", "ascend",
               "--engram-config", '{"cpu_offload":true,"dp_shared_memory":true}',
               "--additional-config", json.dumps(additional), "--kv-transfer-config", json.dumps(connector),
               "--language-model-only", "--enable-prefill-progress", "--prefix-caching-hash-algo", "sha256_cbor",
               "--kv-events-config", json.dumps({"enable_kv_cache_events": True, "publisher": "zmq",
                   "endpoint": f"tcp://{args.ip}:{event}", "replay_endpoint": f"tcp://{args.ip}:{replay}", "topic": topic})]
    command += (["--enforce-eager", "--swa-bounded-replay", "--enable-prefix-caching"] if prefill else
                ["--async-scheduling", "--no-enable-prefix-caching", "--no-swa-bounded-replay",
                 "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}'])
    additions = {"ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, range(rank * pcp, (rank + 1) * pcp))),
                 "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_USE_RUST_FRONTEND": "1",
                 "VLLM_RUST_FRONTEND_PATH": os.environ.get("VLLM_RUST_FRONTEND_PATH", "auto"),
                 "VLLM_ENGINE_READY_TIMEOUT_S": "36000", "VLLM_HOST_IP": args.ip, "HCCL_IF_IP": args.ip,
                 "GLOO_SOCKET_IFNAME": args.interface, "TP_SOCKET_IFNAME": args.interface,
                 "HCCL_SOCKET_IFNAME": args.interface, "HCCL_BUFFSIZE": "1024" if prefill else "4096",
                 "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,pinned_reserve_segment_size_mb:256",
                 "PYTHONHASHSEED": "42", "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": "0",
                 "V41_LAYOUT_AUDIT": str(run / "worker-layout"), "PYTHONUNBUFFERED": "1"}
    if prefill:
        additions["HCCL_OP_EXPANSION_MODE"] = "AIV"
    environment = dict(os.environ)
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy", "HCCL_OP_EXPANSION_MODE"):
        environment.pop(name, None)
    environment.update(additions)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(KIT / "worker-audit"), environment.get("PYTHONPATH"))))
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (environment.get("LD_LIBRARY_PATH"), "/usr/local/lib")))
    return command, environment, additions


def live_groups(groups):
    live = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            group = int(fields[2])
            if group in groups and fields[0] != "Z":
                live.add(group)
        except (OSError, IndexError, ValueError):
            continue
    return live


def stop(processes, grace_seconds=60):
    for _, process in reversed(processes):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    groups = {process.pid for _, process in processes}
    deadline = time.monotonic() + grace_seconds
    while live_groups(groups) and time.monotonic() < deadline:
        for _, process in processes:
            process.poll()
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    # The child leader can exit before its children. Kill any remaining members
    # of these owned groups, rather than signalling unrelated model services.
    for _, process in reversed(processes):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for _, process in processes:
        process.wait(timeout=15)
    deadline = time.monotonic() + 15
    while live_groups(groups):
        if time.monotonic() >= deadline:
            raise RuntimeError("owned process groups have not stopped")
        time.sleep(0.2)


def main(argv=None):
    args = parse_args(argv)
    if not args.dry_run:
        if sys.platform != "linux":
            raise RuntimeError("run inside the A3 Linux container")
        import fcntl
        lock = Path("/tmp/a3-agentx-matrix.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        socket.if_nametoindex(args.interface)
        with socket.socket() as local:
            local.bind((args.ip, 0))
        if not (args.model / "config.json").is_file():
            raise FileNotFoundError(args.model / "config.json")
        args.vllm_bin = shutil.which(args.vllm_bin) or args.vllm_bin
        check_ports_available(args)
        subprocess.run([sys.executable, "-c", "from mooncake.engine import TransferEngine"], check=True, timeout=60)
        result = subprocess.run([args.vllm_bin, "serve", "--help=all"], capture_output=True, text=True, timeout=120)
        if result.returncode or "--enable-prefill-progress" not in result.stdout:
            raise RuntimeError("the installed vLLM must include the PR68044 backport")
    args.output_root.mkdir(parents=True, exist_ok=True)
    run = args.output_root / (args.role + "-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    run.mkdir()
    (run / "worker-layout").mkdir()
    (run / "controller.pid").write_text(str(os.getpid()) + "\n")
    dp, pcp = topology(args.role)
    topic = f"pd-{args.role}-{uuid.uuid4()}"
    plans = []
    for rank in range(dp):
        command, environment, additions = rank_config(args, rank, run, topic)
        save(run / f"rank-{rank:02d}-command.json", {"argv": command, "environment": additions})
        plans.append((rank, command, environment))
    save(run / "plan.json", {"role": args.role, "dp": dp, "pcp": pcp, "tp": 1,
          "ip": args.ip, "interface": args.interface, "max_model_len": args.max_model_len,
          "kv_base_port": configured_bases(args)[0],
          "http_urls": [f"http://{args.ip}:{args.http_base+i}" for i in range(dp)],
          "grpc_urls": [f"grpc://{args.ip}:{args.grpc_base+i}" for i in range(dp)],
          "topic": topic, "state": "dry_run" if args.dry_run else "starting"})
    (args.output_root / f"latest-{args.role}.txt").write_text(str(run) + "\n")
    print(f"Role directory: {run}; {dp} engines; TP1/PCP{pcp}", flush=True)
    if args.dry_run:
        return 0
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    processes = []
    try:
        for rank, command, environment in plans:
            with (run / f"rank-{rank:02d}.log").open("w") as log:
                process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append((rank, process))
            save(run / "pids.json", {str(rank): p.pid for rank, p in processes})
        print("Workers launched; inspect every rank log and /health endpoint for readiness.", flush=True)
        while True:
            for rank, process in processes:
                if process.poll() is not None:
                    raise RuntimeError(f"rank {rank} exited with {process.returncode}; see rank-{rank:02d}.log")
            time.sleep(2)
    finally:
        stop(processes)
        print("Owned workers stopped on this node.", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
