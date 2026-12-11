#!/usr/bin/env python3
"""Container-side owned job supervisor, accessed through docker exec / SSH."""

import argparse
import contextlib
import importlib.metadata
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from make_router_layout import IncompleteLayout
from mixed_config import KIT, clean_environment, read, save, snapshot_layout, validate, worker_configuration

FAILURE = re.compile(
    r"Mooncake transfer failed|Failed to transfer KV cache|Error handling KV cache transfer|"
    + r"zmq\.error\.Again|Traceback \(most recent call last\)|\bERROR\b|\bFATAL\b",
    re.I,
)
BOOT_PATH = Path("/proc/sys/kernel/random/boot_id")
BOOT_ID = BOOT_PATH.read_text().strip() if BOOT_PATH.exists() else None
SUPERVISORS = {}


def proc_info(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {
            "pid": int(pid),
            "ppid": int(fields[1]),
            "pgrp": int(fields[2]),
            "start": fields[19],
            "state": fields[0],
            "boot_id": BOOT_ID,
        }
    except (OSError, IndexError, ValueError):
        return None


def same_process(info):
    current = proc_info(info["pid"])
    return (
        current is not None
        and current["start"] == info["start"]
        and current["state"] != "Z"
        and info.get("boot_id") == BOOT_ID
    )


def descendants(pid):
    table = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            value = proc_info(path.name)
            if value is not None:
                table[value["pid"]] = value
    selected = {pid}
    while True:
        more = {key for key, row in table.items() if row["ppid"] in selected} - selected
        if not more:
            return [table[key] for key in selected if key in table]
        selected.update(more)


def stop_members(members, grace=90):
    # Signal only PID+start-time identities observed below this job. Separate
    # vLLM rank sessions are covered as well as the launcher process group.
    for info in reversed(members):
        if same_process(info):
            with contextlib.suppress(ProcessLookupError):
                os.kill(info["pid"], signal.SIGTERM)
    deadline = time.monotonic() + grace
    while any(same_process(info) for info in members) and time.monotonic() < deadline:
        time.sleep(0.25)
    for info in reversed(members):
        if same_process(info):
            with contextlib.suppress(ProcessLookupError):
                os.kill(info["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 15
    while any(same_process(info) for info in members):
        if time.monotonic() >= deadline:
            raise RuntimeError("Owned job processes remain after SIGKILL; do not start the next group")
        time.sleep(0.2)


def supervise(directory):
    import fcntl

    spec = read(directory / "spec.json")
    lock = (directory / "supervisor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {"status": "starting", "supervisor": proc_info(os.getpid()), "members": []}
    save(directory / "state.json", state)

    def interrupt(signum, frame):
        raise KeyboardInterrupt()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    child = None
    resource_lock = None
    observed = {}
    exitcode = 1
    try:
        if spec.get("resource_lock"):
            resource_lock = Path(spec["resource_lock"]).open("a+")
            fcntl.flock(resource_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (directory / "stdout.log").open("ab", buffering=0) as log:
            child = subprocess.Popen(
                spec["argv"],
                env=clean_environment(spec.get("environment", {})),
                cwd=spec.get("cwd", str(KIT)),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        state.update(status="running", child=proc_info(child.pid))
        while True:
            for item in descendants(child.pid):
                observed[(item["pid"], item["start"])] = item
            state["members"] = list(observed.values())
            save(directory / "state.json", state)
            code = child.poll()
            if code is not None:
                exitcode = code
                break
            time.sleep(1)
    except KeyboardInterrupt:
        exitcode = 130
    except Exception as error:
        state["error"] = f"{type(error).__name__}: {error}"
    finally:
        # Ignore a second stop signal while cleaning up. Future emergency stop
        # still has the recorded identities and can kill these same members.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if child:
            for item in descendants(child.pid):
                observed[(item["pid"], item["start"])] = item
            if child.poll() is None:
                child.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=90)
            if child.poll() is not None:
                child.wait()
        try:
            stop_members(list(observed.values()), grace=10)
        except Exception as error:
            state["cleanup_error"] = str(error)
            exitcode = 1
        state.update(status="exited", exitcode=exitcode, members=list(observed.values()))
        save(directory / "state.json", state)


def start(directory, spec):
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "spec.json", spec)
    if spec.get("stdout_path"):
        target = Path(spec["stdout_path"]).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        (directory / "stdout.log").symlink_to(target)
    with (directory / "supervisor.log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, str(KIT / "node_control.py"), "supervise", "--job-dir", str(directory)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        SUPERVISORS[process.pid] = process
    deadline = time.monotonic() + 10
    while not (directory / "state.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Job supervisor did not initialize: {directory}")
        time.sleep(0.1)
    return read(directory / "state.json")


def stop(directory):
    if not (directory / "state.json").exists():
        return {"status": "absent"}
    state = read(directory / "state.json")
    owner = state["supervisor"]
    if same_process(owner):
        os.kill(owner["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 115
    while same_process(owner) and time.monotonic() < deadline:
        time.sleep(0.3)
    state = read(directory / "state.json")
    stop_members(state.get("members", []), grace=5)
    if same_process(owner):
        os.kill(owner["pid"], signal.SIGKILL)
    process = SUPERVISORS.pop(owner["pid"], None)
    if process is not None:
        process.wait(timeout=10)
    if any(same_process(item) for item in state.get("members", [])):
        raise RuntimeError("Owned processes still alive")
    return {"status": "stopped", "directory": str(directory), "exitcode": state.get("exitcode")}


def inspect_worker(root):
    run = Path(root)
    if not (run / "plan.json").exists():
        return {"ready": False, "waiting": "worker plan has not been created"}
    plan = read(run / "plan.json")
    failures = []
    for path in run.glob("worker.log"):
        with path.open(errors="replace") as handle:
            for lineno, line in enumerate(handle, 1):
                if FAILURE.search(line):
                    failures.append({"file": path.name, "line": lineno, "text": line.strip()[-2000:]})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    waiting = []
    for url in [plan["http_url"]]:
        try:
            with opener.open(url + "/health", timeout=2) as response:
                if response.status != 200:
                    waiting.append(url)
        except OSError:
            waiting.append(url)
    for url in [plan["grpc_url"]]:
        address, port = url.removeprefix("grpc://").rsplit(":", 1)
        try:
            with socket.create_connection((address, int(port)), timeout=1):
                pass
        except OSError:
            waiting.append(url)
    layout, layout_error = None, None
    try:
        layout = snapshot_layout(run)
    except (IncompleteLayout, OSError) as error:
        layout_error = str(error)
    except ValueError as error:
        failures.append({"file": "worker-layout", "text": str(error)})
        layout_error = str(error)
    return {
        "ready": not waiting and not failures,
        "run": str(run),
        "plan": plan,
        "waiting": waiting,
        "errors": failures[:30],
        "error_count": len(failures),
        "layout_ready": layout is not None,
        "layout_error": layout_error,
    }


def plan_worker(data):
    config = validate(data["config"])
    worker = next(w for w in config["workers"] if w["name"] == data["worker"])
    run = Path(data["run"]).resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / "worker-layout").mkdir()
    cfg = worker_configuration(config, worker, run, "mixed-" + uuid.uuid4().hex)
    save(run / "plan.json", cfg["plan"])
    save(run / "worker-command.json", {"argv": cfg["argv"], "environment": cfg["environment"]})
    return cfg


def worker_snapshot(run):
    run = Path(run)
    files = [run / "plan.json", run / "worker-command.json", *list((run / "worker-layout").glob("*.json"))]
    capacities = [
        int(value.replace(",", ""))
        for value in re.findall(
            r"\bKV cache size:\s*([\d,]+)\s+tokens", (run / "worker.log").read_text(errors="replace")
        )
    ]
    try:
        layout = snapshot_layout(run)
    except IncompleteLayout:
        layout = None
    return {
        "plan": read(run / "plan.json"),
        "layout": layout,
        "capacities": capacities,
        "files": {str(path.relative_to(run)): path.read_text() for path in files},
    }


def check_runtime(config):
    import shutil

    executable = shutil.which(config.get("vllm_bin", "vllm"))
    if not executable:
        raise ValueError("vllm executable is missing in this container")
    if not (Path(config["model"]) / "config.json").is_file():
        raise ValueError("Model config.json is missing")
    worker = next(w for w in config["workers"] if w["name"] == config["selected_worker"])
    socket.if_nametoindex(worker["interface"])
    with socket.socket() as handle:
        handle.bind((worker["ip"], 0))
    missing = [device for device in worker["devices"] if not Path(f"/dev/davinci{device}").exists()]
    if missing:
        raise ValueError(f"Container is missing Ascend device nodes: {missing}")
    result = subprocess.run(
        [executable, "serve", "--help=all"], capture_output=True, text=True, env=clean_environment(), timeout=180
    )
    if result.returncode or "--enable-prefill-progress" not in result.stdout or "--grpc-port" not in result.stdout:
        raise ValueError(
            "vLLM must expose --enable-prefill-progress and --grpc-port; inspect the backport installation"
        )
    from build_routers import sha256

    return {
        "vllm_bin": executable,
        "help_flags_verified": True,
        "model_config_sha256": sha256(Path(config["model"]) / "config.json"),
        "tokenizer_sha256": sha256(Path(config["model"]) / "tokenizer.json"),
    }


def package_versions():
    names = ["vllm", "vllm-ascend", "torch", "torch-npu", "agentx-harness", "transformers", "mooncake-transfer-engine"]
    result = {"python": sys.version, "python_executable": sys.executable}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    result["source_provenance"] = {}
    for name, path in (("vllm", Path("/vllm-workspace/vllm")), ("vllm-ascend", Path("/vllm-workspace/vllm-ascend"))):
        if path.is_dir():
            try:
                head = subprocess.check_output(
                    ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.PIPE, timeout=10
                ).strip()
                dirty = subprocess.check_output(
                    ["git", "-C", str(path), "status", "--short", "--untracked-files=no"],
                    text=True,
                    stderr=subprocess.PIPE,
                    timeout=10,
                ).strip()
                result["source_provenance"][name] = {"directory": str(path), "commit": head, "tracked_changes": dirty}
            except (OSError, subprocess.SubprocessError) as error:
                result["source_provenance"][name] = {"directory": str(path), "error": str(error)}
    from build_routers import sha256

    candidates = {Path("/vllm-workspace/vllm/vllm/vllm-rs")}
    override = os.environ.get("VLLM_RUST_FRONTEND_PATH")
    if override and override != "auto":
        candidates.add(Path(override))
    result["rust_frontend_candidates"] = [
        {"path": str(path), "sha256": sha256(path)} for path in sorted(candidates) if path.is_file()
    ]
    files = [
        *KIT.glob("*.py"),
        *list((KIT / "worker-audit").glob("*.py")),
        *list((KIT / "identity_adapter").glob("*.py")),
    ]
    result["kit_sha256"] = {str(path.relative_to(KIT)): sha256(path) for path in files}
    return result


def client_versions(config):
    binary = Path(config["agentx_bin"])
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"AgentX executable missing: {binary}")
    explicit = config.get("client_python")
    if explicit:
        python = explicit
    else:
        # pip console scripts use an absolute interpreter shebang. Prefer it
        # over worker Python so an isolated client venv is checked correctly.
        with binary.open("rb") as handle:
            first = handle.readline().decode().strip()
        interpreter = first.removeprefix("#!")
        if first.startswith("#!/") and Path(interpreter).is_file():
            python = interpreter
        elif (binary.parent / "python").is_file():
            python = str(binary.parent / "python")
        else:
            raise ValueError("Cannot locate AgentX's Python; set client_python in matrix.json")
    source = "import importlib.metadata as m,json,sys;print(json.dumps({'python':sys.executable,'agentx-harness':m.version('agentx-harness'),'transformers':m.version('transformers')}))"
    return json.loads(subprocess.check_output([python, "-c", source], text=True, timeout=30))


def check_ports(ports):
    failures = []
    for port in ports:
        try:
            with socket.socket() as handle:
                handle.bind(("0.0.0.0", int(port)))
        except OSError as error:
            failures.append(f"TCP {port}: {error}")
    if failures:
        raise RuntimeError("Ports already occupied; existing services were left running: " + "; ".join(failures))
    return {"available": ports}


def owned_listeners(directory, ports):
    state = read(directory / "state.json")
    if not same_process(state["supervisor"]):
        return {"owned": False, "ports": []}
    inodes = set()
    for process in descendants(state["supervisor"]["pid"]):
        with contextlib.suppress(OSError):
            for fd in Path(f"/proc/{process['pid']}/fd").iterdir():
                with contextlib.suppress(OSError):
                    link = os.readlink(fd)
                    if link.startswith("socket:["):
                        inodes.add(link[8:-1])
    found = set()
    for path in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        if not path.exists():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and fields[9] in inodes:
                found.add(int(fields[1].rsplit(":", 1)[1], 16))
    return {"owned": set(ports).issubset(found), "ports": sorted(found)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "start",
            "stop",
            "status",
            "supervise",
            "inspect",
            "versions",
            "plan-router",
            "snapshot",
            "check-ports",
            "owns-ports",
            "plan-worker",
            "check-runtime",
            "verify-router",
            "router-health",
            "observe",
        ),
    )
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    result = None
    if args.action in ("start", "stop", "status", "supervise") and args.job_dir is None:
        parser.error("--job-dir is required")
    if args.action == "start":
        result = start(args.job_dir.resolve(), json.load(sys.stdin))
    elif args.action == "supervise":
        supervise(args.job_dir.resolve())
        return
    elif args.action == "stop":
        result = stop(args.job_dir.resolve())
    elif args.action == "status":
        result = read(args.job_dir / "state.json")
        result["alive"] = same_process(result["supervisor"])
    elif args.action == "inspect":
        if args.root is None:
            parser.error("inspect requires --root")
        result = inspect_worker(args.root)
    elif args.action == "versions":
        result = package_versions()
        if not sys.stdin.isatty():
            payload = sys.stdin.read()
            if payload.strip():
                result["client"] = client_versions(json.loads(payload))
    elif args.action == "plan-router":
        from build_routers import verify
        from mixed_config import router_configuration

        data = json.load(sys.stdin)
        receipt = verify(data["binary"], data["arm"])
        result = router_configuration(
            data["arm"],
            data["binary"],
            data["config"],
            Path(data["run"]),
            data.get("snapshots"),
        )
        save(Path(data["run"]) / "router-build-receipt.json", receipt)
    elif args.action == "snapshot":
        result = worker_snapshot(args.root.resolve())
    elif args.action == "plan-worker":
        result = plan_worker(json.load(sys.stdin))
    elif args.action == "check-runtime":
        result = check_runtime(json.load(sys.stdin))
    elif args.action == "verify-router":
        from build_routers import verify

        data = json.load(sys.stdin)
        result = verify(data["binary"], data["arm"])
    elif args.action == "router-health":
        from checks import fetch

        try:
            fetch("http://127.0.0.1:18490/health", timeout=3)
            result = {"ready": True}
        except OSError as error:
            result = {"ready": False, "error": str(error)}
    elif args.action == "observe":
        from checks import both_features, fetch, registry_check, success_count
        from mixed_config import url

        data = json.load(sys.stdin)
        config, run = data["config"], Path(data["run"])
        output = run / "metrics"
        output.mkdir(parents=True, exist_ok=True)
        stamp = str(time.time_ns())
        counts, inventories = {}, {}
        for worker in config["workers"]:
            metrics = fetch(url(worker) + "/metrics")
            (output / f"{stamp}-{worker['name']}.prom").write_text(metrics)
            counts[worker["name"]] = success_count(metrics)
            inventory = json.loads(fetch(url(worker) + "/v1/models"))
            if "dsv41" not in [row.get("id") for row in inventory.get("data", [])]:
                raise ValueError(f"{worker['name']} does not serve dsv41")
            inventories[worker["name"]] = inventory
        registry = registry_check(config, data["arm"], json.loads(fetch("http://127.0.0.1:18490/workers")))
        save(output / f"{stamp}-registry.json", registry)
        save(output / f"{stamp}-inventories.json", inventories)
        router_metrics = fetch("http://127.0.0.1:28510/metrics")
        (output / f"{stamp}-router.prom").write_text(router_metrics)
        for name, route in (("loads", "/get_loads"), ("scheduling", "/scheduling/diagnostics")):
            try:
                (output / f"{stamp}-{name}.json").write_text(fetch("http://127.0.0.1:18490" + route))
            except OSError as error:
                (output / f"{stamp}-{name}.error.txt").write_text(str(error))
        result = {
            "worker_counts": counts,
            "registry_verified": registry["verified"],
            "features": both_features(router_metrics) if data["arm"] == "both" else None,
            "timestamp_ns": stamp,
        }
    elif args.action == "check-ports":
        result = check_ports(json.load(sys.stdin)["ports"])
    elif args.action == "owns-ports":
        if args.job_dir is None:
            parser.error("owns-ports requires --job-dir")
        result = owned_listeners(args.job_dir, json.load(sys.stdin)["ports"])
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
