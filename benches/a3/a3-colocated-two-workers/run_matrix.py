#!/usr/bin/env python3
"""112 host controller: two independent TP4/DP4 workers, regular Router pool."""

import argparse
import contextlib
import datetime as dt
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from mixed_config import (
    ARMS,
    KIT,
    ROUTER_PORTS,
    client_command,
    read,
    save,
    validate,
    worker_configuration,
    worker_ports,
)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def say(message):
    print(f"[{now()}] {message}", flush=True)


@contextlib.contextmanager
def cleanup_phase():
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class Node:
    def __init__(self, worker, config):
        self.worker, self.config = worker, config
        self.name = worker["name"]

    def command(self, argv, stdin=False):
        docker = ["docker", "exec", *(["-i"] if stdin else []), self.worker["container"], *map(str, argv)]
        if not self.worker.get("ssh"):
            return docker
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-p",
            str(self.worker.get("ssh_port", 22)),
            self.worker["ssh"],
            shlex.join(docker),
        ]

    def call(self, action, *args, data=None, timeout=75):
        command = [self.config.get("worker_python", "python3"), str(KIT / "node_control.py"), action, *map(str, args)]
        result = subprocess.run(
            self.command(command, data is not None),
            input=json.dumps(data) if data is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(f"{self.name}/{action}: {result.stderr[-4000:]}")
        try:
            return json.loads(result.stdout)
        except ValueError as error:
            raise RuntimeError(f"Non-JSON result from {self.name}/{action}: {result.stdout[-2000:]}") from error

    def archive(self, source, target):
        with Path(target).open("wb") as handle:
            result = subprocess.run(
                self.command(["tar", "-C", str(source), "-czf", "-", "."]),
                stdout=handle,
                stderr=subprocess.PIPE,
                timeout=300,
            )
        if result.returncode:
            raise RuntimeError(f"{self.name} archive failed: {result.stderr.decode(errors='replace')[-2000:]}")


def binary_path(config, arm):
    if config.get(f"{arm}_binary"):
        return str(Path(config[f"{arm}_binary"]).resolve())
    candidates = [KIT.parent / folder / f"{arm}-binary.txt" for folder in ("router-colocated-bins", "router-pd-bins")]
    for pointer in candidates:
        if pointer.is_file() and pointer.read_text().strip():
            return pointer.read_text().strip()
    raise ValueError(f"Set {arm}_binary in matrix.json or prepare a Router binary pointer: {candidates}")


def preflight(config, nodes, arms):
    from build_routers import sha256

    versions = {}
    for index, node in enumerate(nodes.values()):
        observed = node.call("versions", data=config if index == 0 else None)
        if not (observed.get("vllm") or "").startswith("0.32.0"):
            raise ValueError(f"{node.name} is not vLLM 0.32.0")
        files = [*KIT.glob("*.py"), *(KIT / "worker-audit").glob("*.py"), *(KIT / "identity_adapter").glob("*.py")]
        expected_kit = {path.relative_to(KIT).as_posix(): sha256(path) for path in files}
        if observed["kit_sha256"] != expected_kit:
            raise ValueError(
                f"{node.name} has a different/incomplete script package; copy this same package to both hosts"
            )
        runtime = node.call("check-runtime", data=dict(config, selected_worker=node.name), timeout=210)
        observed["runtime"] = runtime
        versions[node.name] = observed
    for name in ("model_config_sha256", "tokenizer_sha256"):
        if len({row["runtime"][name] for row in versions.values()}) != 1:
            raise ValueError(f"Workers differ in {name}")
    local = next(iter(nodes.values()))
    client = versions[local.name]["client"]
    for name, expected in (
        ("agentx-harness", config.get("expected_agentx", "1.0.14")),
        ("transformers", config.get("expected_transformers", "5.19.0")),
    ):
        if client.get(name) != expected:
            raise ValueError(f"Client {name}: expected {expected}, got {client.get(name)}")
    routers = {}
    for arm in arms:
        config[f"{arm}_binary"] = binary_path(config, arm)
        routers[arm] = local.call("verify-router", data={"binary": config[f"{arm}_binary"], "arm": arm})
        say(f"{arm}: {routers[arm]['version']}; SHA256={routers[arm]['sha256']}")
    return versions, routers


def require_running(node, job):
    state = node.call("status", "--job-dir", job)
    if not state.get("alive") or state.get("status") == "exited":
        raise RuntimeError(
            f"{node.name}: {job.name} exited {state.get('exitcode')}; "
            f"error={state.get('error')}; inspect {job}/stdout.log"
        )
    return state


def inspect_workers(nodes, roots, jobs):
    observations = {}
    for name, node in nodes.items():
        require_running(node, jobs[name])
        inspection = node.call("inspect", "--root", roots[name])
        if inspection.get("error_count"):
            raise RuntimeError(f"{name} worker error: {inspection['errors'][:3]}")
        observations[name] = inspection
    return observations


def wait_workers(nodes, roots, jobs, timeout, arm, layout_timeout):
    deadline, layout_deadline, next_log = time.monotonic() + timeout, None, 0
    while True:
        observations = inspect_workers(nodes, roots, jobs)
        ready = all(row["ready"] for row in observations.values())
        if ready and layout_deadline is None:
            layout_deadline = time.monotonic() + layout_timeout
            for name, node in nodes.items():
                result = node.call("owns-ports", "--job-dir", jobs[name], data={"ports": worker_ports(node.worker)})
                if not result["owned"]:
                    raise RuntimeError(f"{name}: this run does not own all API/KV-event listeners: {result}")
            say("Both TP4/DP4 workers own their HTTP/gRPC and KV-event listeners")
        if ready and (arm != "both" or all(row["layout_ready"] for row in observations.values())):
            return observations
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Worker readiness exceeded {timeout}s: {observations}")
        if ready and layout_deadline is not None and time.monotonic() >= layout_deadline:
            raise TimeoutError(f"Both requires all 4 local DP layouts on EACH host: {observations}")
        if time.monotonic() >= next_log:
            say(
                "Waiting for workers: "
                + "; ".join(
                    f"{name}: HTTP/gRPC={row['ready']}, layouts={row.get('layout_ready')}, "
                    f"waiting={row.get('waiting')}, layout={row.get('layout_error')}"
                    for name, row in observations.items()
                )
            )
            next_log = time.monotonic() + 60
        time.sleep(3)


def wait_router(local, job, nodes, roots, jobs, timeout):
    deadline, next_log = time.monotonic() + timeout, 0
    while True:
        require_running(local, job)
        inspect_workers(nodes, roots, jobs)
        response = local.call("router-health")
        if response["ready"]:
            owned = local.call("owns-ports", "--job-dir", job, data={"ports": ROUTER_PORTS})
            if not owned["owned"]:
                raise RuntimeError("This run does not own the Router listeners")
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Router readiness exceeded {timeout}s: {response}")
        if time.monotonic() >= next_log:
            say(f"Waiting for Router health: {response}")
            next_log = time.monotonic() + 60
        time.sleep(2)


def capture(local, run, arm):
    return local.call("observe", data={"config": local.config, "arm": arm, "run": str(run)})


def wait_job(local, job, timeout, nodes, roots, jobs, router_job, run, arm, interval):
    deadline, next_check, next_log = time.monotonic() + timeout, 0, 0
    while True:
        # Check worker failures first, so a native worker exception is not hidden
        # behind a later generic probe/client exit-code message.
        if time.monotonic() >= next_check:
            inspect_workers(nodes, roots, jobs)
            require_running(local, router_job)
            capture(local, run, arm)
            next_check = time.monotonic() + interval
        state = local.call("status", "--job-dir", job)
        if state["status"] == "exited":
            if state.get("exitcode") != 0 or state.get("cleanup_error"):
                raise RuntimeError(f"{job.name} exited {state.get('exitcode')}; inspect {job}/stdout.log")
            return
        if not state.get("alive"):
            raise RuntimeError(f"Supervisor died: {job}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{job.name} exceeded {timeout}s including preparation/warmup/drain")
        if time.monotonic() >= next_log:
            say(f"{run.name}: {job.name} running; remaining job budget {int(deadline - time.monotonic())}s")
            next_log = time.monotonic() + 60
        time.sleep(3)


def save_snapshot(run, name, snapshot):
    destination = run / "snapshots" / name
    for relative, content in snapshot.get("files", {}).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid snapshot path")
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    save(destination / "snapshot.json", {k: v for k, v in snapshot.items() if k != "files"})


def accept_observation(before, after, arm):
    from checks import coverage

    result = coverage(before["worker_counts"], after["worker_counts"])
    if not result["both_workers_used"]:
        raise RuntimeError(f"Requests were not observed on BOTH workers: {result}")
    if arm == "both" and not all(after["features"][key] for key in ("program_observed", "kv_hit_observed")):
        raise RuntimeError(f"Program+KV feature evidence is incomplete: {after['features']}")
    return result


def one(args, config, nodes, experiment):
    run, arm = Path(experiment["directory"]), experiment["arm"]
    run.mkdir(parents=True, exist_ok=False)
    status = dict(experiment, status="starting", started=now())
    save(run / "status.json", status)
    roots = {name: run / "workers" / name for name in nodes}
    jobs = {name: run / f"{name}-job" for name in nodes}
    local = next(iter(nodes.values()))
    launched, errors, archive_errors = [], [], []
    failure = None
    try:
        # Inspect every host before starting either model. Do not kill services
        # that were already running before this experiment.
        for node in nodes.values():
            ports = worker_ports(node.worker) + (ROUTER_PORTS if node is local else [])
            node.call("check-ports", data={"ports": ports})
        for name, node in nodes.items():
            cfg = node.call("plan-worker", data={"config": config, "worker": name, "run": str(roots[name])})
            save(run / f"{name}-launch.json", cfg)
            launched.append((node, jobs[name]))
            node.call(
                "start",
                "--job-dir",
                jobs[name],
                data={
                    "argv": cfg["argv"],
                    "environment": cfg["environment"],
                    "stdout_path": str(roots[name] / "worker.log"),
                    "resource_lock": "/tmp/a3-agentx-matrix.lock",
                },
            )
        wait_workers(nodes, roots, jobs, args.worker_ready_timeout, arm, args.layout_ready_timeout)
        snapshots = {}
        for name, node in nodes.items():
            snapshots[name] = node.call("snapshot", "--root", roots[name])
            save_snapshot(run, name, snapshots[name])
        router = local.call(
            "plan-router",
            data={
                "config": config,
                "arm": arm,
                "binary": config[f"{arm}_binary"],
                "run": str(run),
                "snapshots": snapshots,
            },
        )
        router_job = run / "router-job"
        launched.append((local, router_job))
        local.call(
            "start", "--job-dir", router_job, data={"argv": router["argv"], "environment": router["environment"]}
        )
        (run / "router.log").symlink_to(router_job / "stdout.log")
        wait_router(local, router_job, nodes, roots, jobs, args.router_ready_timeout)
        before = capture(local, run, arm)
        save(run / "observation-before.json", before)
        say(f"{run.name}: Router ready; exactly 8 healthy DP targets from 2 colocated workers")
        if args.startup_check_only:
            status["status"] = "startup_checked"
        else:
            name = "probe-job" if args.probe_only else "client-job"
            job = run / name
            if args.probe_only:
                command = [
                    config.get("worker_python", "python3"),
                    str(KIT / "probe_mixed.py"),
                    "--config",
                    str(run.parents[1] / "runtime-config.json"),
                    "--arm",
                    arm,
                    "--run-dir",
                    str(run),
                    "--timeout",
                    str(args.probe_timeout),
                ]
                budget = args.probe_timeout + 30
            else:
                command = [
                    config.get("worker_python", "python3"),
                    str(KIT / "run_client.py"),
                    "--config",
                    str(run.parents[1] / "runtime-config.json"),
                    "--run-dir",
                    str(run),
                    "--concurrency",
                    str(experiment["concurrency"]),
                    "--duration",
                    str(args.duration),
                ]
                save(run / "client-command.json", client_command(config, run, experiment["concurrency"], args.duration))
                budget = args.client_timeout
            save(run / f"{name}-command.json", command)
            launched.append((local, job))
            local.call("start", "--job-dir", job, data={"argv": command})
            if not args.probe_only:
                (run / "agentx.log").symlink_to(job / "stdout.log")
            status.update(status="running", profiling_duration=0 if args.probe_only else args.duration)
            save(run / "status.json", status)
            wait_job(local, job, budget, nodes, roots, jobs, router_job, run, arm, args.metrics_interval)
            after = capture(local, run, arm)
            save(run / "observation-after.json", after)
            accepted = accept_observation(before, after, arm)
            save(run / "worker-coverage.json", accepted)
            if not args.probe_only:
                report = read(run / "artifacts/profile_export_aiperf.json")
                if report.get("request_count", {}).get("avg", 0) <= 0:
                    raise RuntimeError("AgentX export is empty")
                if report.get("request_error_rate", {}).get("avg", 0) > 0:
                    raise RuntimeError("AgentX export reports failed requests; retain raw artifacts for review")
                if (
                    report.get("was_cancelled") is True
                    or (report.get("metadata") or {}).get("submission_valid") is False
                ):
                    raise RuntimeError("AgentX export reports cancellation or an invalid submission")
            status.update(
                status="probe_passed" if args.probe_only else "completed",
                both_workers_used=True,
                dp_targets_verified=8,
                cross_node_kv_transfer=False,
            )
    except BaseException as error:
        failure = error
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        with cleanup_phase():
            for node, job in reversed(launched):
                try:
                    node.call("stop", "--job-dir", job, timeout=150)
                except Exception as error:
                    errors.append(f"{node.name}/{job.name}: {error}")
            for name, node in nodes.items():
                if any(owner is node and job == jobs[name] for owner, job in launched):
                    try:
                        node.archive(roots[name], run / f"{name}-raw.tar.gz")
                    except Exception as error:
                        archive_errors.append(f"{name}: {error}")
            if errors or archive_errors:
                status.update(status="failed", cleanup_errors=errors, archive_errors=archive_errors)
            status["finished"] = now()
            save(run / "status.json", status)
            say(f"{run.name}: {status['status']}; " + ("CLEANUP FAILED" if errors else "owned jobs stopped"))
    if errors:
        raise RuntimeError("Cleanup failed; stopping matrix: " + "; ".join(errors))
    if failure:
        raise failure
    if archive_errors:
        raise RuntimeError("Worker raw archives missing: " + "; ".join(archive_errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[8, 32, 64, 128])
    parser.add_argument("--duration", type=int, default=3600)
    parser.add_argument("--worker-ready-timeout", type=int, default=36000)
    parser.add_argument("--layout-ready-timeout", type=int, default=180)
    parser.add_argument("--router-ready-timeout", type=int, default=600)
    parser.add_argument("--client-timeout", type=int, default=10800)
    parser.add_argument("--probe-timeout", type=int, default=600)
    parser.add_argument("--metrics-interval", type=int, default=30)
    parser.add_argument("--cooldown", type=int, default=30)
    parser.add_argument("--output-root", type=Path, default=KIT.parent / "agentx-a3/colocated-two-workers")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--startup-check-only", action="store_true")
    mode.add_argument("--probe-only", action="store_true")
    args = parser.parse_args(argv)
    if any(
        x <= 0
        for x in [
            *args.concurrencies,
            args.duration,
            args.worker_ready_timeout,
            args.layout_ready_timeout,
            args.router_ready_timeout,
            args.client_timeout,
            args.probe_timeout,
            args.metrics_interval,
            args.cooldown,
        ]
    ):
        parser.error("Concurrencies, durations and timeouts must be positive")
    if len(set(args.arms)) != len(args.arms) or len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error("Duplicate arms/concurrencies")
    if args.client_timeout <= args.duration:
        parser.error("client-timeout must exceed duration, allowing client preparation and draining")
    if (args.probe_only or args.startup_check_only) and len(args.concurrencies) != 1:
        parser.error("Check/probe mode requires one concurrency value")
    config = validate(read(args.config))
    root = args.output_root.resolve() / (
        "matrix-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    )
    root.mkdir(parents=True)
    experiments = [
        {
            "arm": arm,
            "concurrency": c,
            "directory": str(root / arm / f"{i + 1:02d}-{arm}-c{c}"),
            "relative_directory": f"{arm}/{i + 1:02d}-{arm}-c{c}",
        }
        for arm in args.arms
        for i, c in enumerate(args.concurrencies)
    ]
    save(
        root / "plan.json",
        {
            "experiments": experiments,
            "config": config,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
    )
    (args.output_root / "latest-matrix.txt").write_text(str(root) + "\n")
    say(f"Matrix directory: {root}; {len(experiments)} experiments")
    if args.dry_run:
        for experiment in experiments:
            run = Path(experiment["directory"])
            for worker in config["workers"]:
                cfg = worker_configuration(
                    config, worker, run / "workers" / worker["name"], f"dry-{run.name}-{worker['name']}"
                )
                save(run / f"{worker['name']}-launch.json", cfg)
            save(run / "client-command.json", client_command(config, run, experiment["concurrency"], args.duration))
            save(
                run / "router-plan.json",
                {
                    "arm": experiment["arm"],
                    "dp_per_worker": 4,
                    "total_dp_targets": 8,
                    "note": "Both Router argv requires live per-worker layout/capacity snapshots; no geometry is fabricated.",
                },
            )
        say("Dry run complete; no SSH, Docker, model, Router or AgentX was started")
        return 0
    if sys.platform != "linux" or Path("/.dockerenv").exists():
        raise RuntimeError("Run the matrix on the 112 HOST, outside the container")
    import fcntl

    with Path("/tmp/a3-colocated-two-workers.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args, config, root, experiments)


def run_locked(args, config, root, experiments):

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    (root / "controller.pid").write_text(str(os.getpid()) + "\n")
    nodes = {w["name"]: Node(w, config) for w in config["workers"]}
    failure, states = None, []
    try:
        worker_versions, routers = preflight(config, nodes, args.arms)
        save(root / "runtime-config.json", config)
        for arm in args.arms:
            receipt = routers[arm]
            save(
                root / arm / "versions.json",
                {
                    "router_version": receipt["version"],
                    "router_sha256": receipt["sha256"],
                    "binary_receipt": receipt,
                    "router_profile": arm,
                    "workers": worker_versions,
                    "topology": "two_colocated_workers",
                },
            )
        for i, experiment in enumerate(experiments):
            say(f"[{i + 1}/{len(experiments)}] Cold start: {Path(experiment['directory']).name}")
            try:
                one(args, config, nodes, experiment)
            except (KeyboardInterrupt, SystemExit):
                states.append(read(Path(experiment["directory"]) / "status.json"))
                raise
            except Exception as error:
                say(f"FAILED: {type(error).__name__}: {error}")
                state = read(Path(experiment["directory"]) / "status.json")
                states.append(state)
                if state.get("cleanup_errors") or not args.continue_on_error:
                    break
            else:
                states.append(read(Path(experiment["directory"]) / "status.json"))
            if i + 1 < len(experiments):
                time.sleep(args.cooldown)
    except BaseException as error:
        failure = error
        save(root / "controller-error.json", {"error": f"{type(error).__name__}: {error}"})
    summary = {
        "topology": "two_colocated_workers",
        "planned": len(experiments),
        "attempted": len(states),
        "completed": sum(s["status"] == "completed" for s in states),
        "startup_checked": sum(s["status"] == "startup_checked" for s in states),
        "probe_passed": sum(s["status"] == "probe_passed" for s in states),
        "failed": sum(s["status"] == "failed" for s in states),
        "states": states,
        "finished": now(),
    }
    code = 130 if isinstance(failure, KeyboardInterrupt) else int(failure is not None or summary["failed"] > 0)
    save(root / "matrix-summary.json", summary)
    (root / "matrix.exitcode").write_text(str(code) + "\n")
    say(
        f"Matrix finished: {summary['completed']} benchmarks, {summary['probe_passed']} probes, "
        f"{summary['failed']} failed; {root}"
    )
    if failure:
        raise failure
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
