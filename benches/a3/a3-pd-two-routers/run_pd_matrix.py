#!/usr/bin/env python3
"""112 HOST controller: serial cold P4/D16 runs, two Router profiles, one client."""

import argparse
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

from pd_config import KIT, client_command, read, save, worker_command


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def say(value):
    print(f"[{now()}] {value}", flush=True)


class Node:
    def __init__(self, role, config):
        self.role, self.config = role, config

    def command(self, argv, stdin=False):
        docker = (
            ["docker", "exec"] + (["-i"] if stdin else []) + [self.config[f"{self.role}_container"], *map(str, argv)]
        )
        if self.role == "prefill":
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
            str(self.config.get("decode_ssh_port", 22)),
            self.config["decode_ssh"],
            shlex.join(docker),
        ]

    def call(self, action, *argv, data=None, timeout=75):
        command = [self.config.get("worker_python", "python3"), str(KIT / "node_control.py"), action, *map(str, argv)]
        value = subprocess.run(
            self.command(command, data is not None),
            input=json.dumps(data) if data is not None else None,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if value.returncode:
            raise RuntimeError(f"{self.role} {action} failed: {value.stderr[-4000:]}")
        try:
            return json.loads(value.stdout)
        except ValueError as error:
            raise RuntimeError(f"Non-JSON node result for {self.role}/{action}: {value.stdout[-2000:]}") from error

    def archive(self, source, destination):
        # No extraction needed: keep the complete raw logs as a tar.gz artifact.
        with Path(destination).open("wb") as handle:
            result = subprocess.run(
                self.command(["tar", "-C", str(source), "-czf", "-", "."]),
                stdout=handle,
                stderr=subprocess.PIPE,
                timeout=300,
            )
        if result.returncode:
            raise RuntimeError(f"Archive failed: {result.stderr.decode(errors='replace')[-2000:]}")


def preflight(config, arms):
    p, d = Node("prefill", config), Node("decode", config)
    versions = {"prefill": p.call("versions", data=config), "decode": d.call("versions")}
    for role, observed in versions.items():
        if not (observed.get("vllm") or "").startswith("0.32.0"):
            raise ValueError(f"{role} is not vLLM 0.32.0: {observed}")
    for package, expected in (
        ("agentx-harness", config.get("expected_agentx", "1.0.14")),
        ("transformers", config.get("expected_transformers", "5.19.0")),
    ):
        observed = versions["prefill"].get("client", {})
        if observed.get(package) != expected:
            raise ValueError(f"Client {package}: expected {expected}, got {observed.get(package)}")
    for arm in arms:
        binary = config.get(f"{arm}_binary")
        if not binary:
            pointer = KIT.parent / "router-pd-bins" / f"{arm}-binary.txt"
            config[f"{arm}_binary"] = pointer.read_text().strip()
        # Verify using the container's Python; no host model imports needed.
        script = "import json,sys;sys.path.insert(0,sys.argv[1]);from build_routers import verify;print(json.dumps(verify(sys.argv[2],sys.argv[3])))"
        result = subprocess.run(
            p.command([config.get("worker_python", "python3"), "-c", script, str(KIT), config[f"{arm}_binary"], arm]),
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
        receipt = json.loads(result.stdout)
        versions[arm] = {
            "router_profile": arm,
            "router_version": receipt["version"],
            "router_sha256": receipt["sha256"],
            "binary_receipt": receipt,
            "prefill": versions["prefill"],
            "decode": versions["decode"],
        }
    return p, d, versions


def wait_workers(nodes, roots, jobs, timeout):
    deadline, next_log = time.monotonic() + timeout, 0
    inspections = {}
    while True:
        for role, node in nodes.items():
            state = node.call("status", "--job-dir", jobs[role])
            if state["status"] == "exited" or not state["alive"]:
                raise RuntimeError(f"{role} launcher exited; inspect {jobs[role]}/stdout.log")
            inspection = node.call("inspect", "--root", roots[role], "--role", role)
            inspections[role] = inspection
            if inspection.get("error_count"):
                raise RuntimeError(f"{role} worker error: {inspection['errors'][:2]}")
        if all(item["ready"] for item in inspections.values()):
            return inspections
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Worker readiness exceeded {timeout}s: {inspections}")
        if time.monotonic() >= next_log:
            say(
                "Waiting for workers: "
                + "; ".join(f"{role}: {row.get('waiting')}" for role, row in inspections.items())
            )
            next_log = time.monotonic() + 60
        time.sleep(3)


def health(node, url, job, timeout):
    # Router binds only inside the host-network container; probe through docker
    # so a proxy setting or host environment cannot change this readiness check.
    script = (
        "import urllib.request; o=urllib.request.build_opener(urllib.request.ProxyHandler({})); "
        "r=o.open('" + url + "',timeout=3); print(r.status)"
    )
    deadline, next_log = time.monotonic() + timeout, 0
    while True:
        state = node.call("status", "--job-dir", job)
        if state["status"] == "exited" or not state["alive"]:
            raise RuntimeError(f"Router exited; inspect {job}/stdout.log")
        result = subprocess.run(
            node.command([node.config.get("worker_python", "python3"), "-c", script]),
            capture_output=True,
            text=True,
            timeout=12,
        )
        if result.returncode == 0 and result.stdout.strip() == "200":
            owner = node.call("owns-ports", "--job-dir", job, data={"ports": [18490, 28510]})
            if owner["owned"]:
                return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Router readiness exceeded {timeout}s")
        if time.monotonic() >= next_log:
            say(f"Waiting for {url}")
            next_log = time.monotonic() + 60
        time.sleep(2)


def transfer_inspection(nodes, roots):
    results = {role: node.call("inspect", "--root", roots[role], "--role", role) for role, node in nodes.items()}
    if any(item.get("error_count") for item in results.values()):
        raise RuntimeError("Worker errors during P/D transfer: " + json.dumps(results, ensure_ascii=False)[-6000:])
    return results


def save_snapshot(node, remote, local):
    snapshot = node.call("snapshot", "--root", remote)
    for name, content in snapshot["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid worker snapshot path")
        target = Path(local) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    save(Path(local) / "remote-capacities.json", snapshot["capacities"])


def verified_prefill_work(metrics):
    for line in metrics.splitlines():
        if (
            line.startswith("vllm_router_prefix_routing_decisions_total{")
            and 'policy="program"' in line
            and 'stage="prefill_locality"' in line
            and 'outcome="verified_work"' in line
        ):
            try:
                if float(line.rsplit(" ", 1)[1]) > 0:
                    return True
            except ValueError:
                pass
    return False


def require_both_observation(node, run):
    capture_metrics(node, run)
    candidates = sorted((run / "metrics").glob("*-router.prom"))
    if not candidates or not verified_prefill_work(candidates[-1].read_text()):
        raise RuntimeError(
            "both has no observed Program prefill verified_work decision. "
            "Inspect Router KV source/discovery/replay diagnostics; HTTP and transfer success alone do not verify KV-aware routing."
        )


def one(args, config, nodes, versions, experiment):
    run, arm, concurrency = Path(experiment["directory"]), experiment["arm"], experiment["concurrency"]
    run.mkdir(parents=True, exist_ok=False)
    status = dict(experiment, status="starting", started=now())
    save(run / "status.json", status)
    jobs, roots, launched = {}, {}, []
    inspections = {}
    failure = None
    cleanup_failures = []
    try:
        nodes["prefill"].call("check-ports", data={"ports": [18490, 28510]})
        for role, node in nodes.items():
            jobs[role], roots[role] = run / f"{role}-job", run / f"{role}-workers"
            spec = {
                "argv": worker_command(role, config, roots[role]),
                "environment": config.get("worker_environment", {}),
            }
            save(run / f"{role}-launch.json", spec)
            launched.append((node, jobs[role]))
            node.call("start", "--job-dir", jobs[role], data=spec)
        inspections = wait_workers(nodes, roots, jobs, args.worker_ready_timeout)
        say(f"{run.name}: all 4 P and 16 D HTTP/gRPC endpoints ready")
        save(run / "worker-startup.json", inspections)
        save_snapshot(nodes["decode"], inspections["decode"]["run"], run / "decode-snapshot")
        # Preserve the actual worker argv for the existing CSV/XLSX exporter.
        p_command = read(Path(inspections["prefill"]["run"]) / "rank-00-command.json")
        save(run / "worker-command.json", p_command)
        configuration = nodes["prefill"].call(
            "plan-router",
            data={
                "arm": arm,
                "binary": config[f"{arm}_binary"],
                "config": config,
                "run": str(run),
                "prefill_run": inspections["prefill"]["run"],
                "decode_run": str(run / "decode-snapshot"),
            },
        )
        router_job = run / "router-job"
        launched.append((nodes["prefill"], router_job))
        nodes["prefill"].call(
            "start",
            "--job-dir",
            router_job,
            data={"argv": configuration["argv"], "environment": configuration["environment"]},
        )
        (run / "router.log").symlink_to(router_job / "stdout.log")
        health(nodes["prefill"], "http://127.0.0.1:18490/health", router_job, args.router_ready_timeout)
        say(f"{run.name}: Router ready ({versions[arm]['router_version']})")
        if args.startup_check_only:
            status["status"] = "startup_checked"
        elif args.probe_only:
            # Dedicated smoke run only. Formal runs restart P, D and Router
            # afterwards, so the probe never preloads a measured run's cache.
            probe_job = run / "probe-job"
            if arm == "both":
                # Read-only discovery/replay settling; no benchmark is running.
                time.sleep(10)
            launched.append((nodes["prefill"], probe_job))
            nodes["prefill"].call(
                "start",
                "--job-dir",
                probe_job,
                data={
                    "argv": [
                        config.get("worker_python", "python3"),
                        str(KIT / "probe_pd.py"),
                        "--output",
                        str(run / "probe.json"),
                        "--timeout",
                        str(args.probe_timeout),
                    ]
                },
            )
            wait_job(nodes["prefill"], probe_job, args.probe_timeout + 30, nodes, roots, args.metrics_interval, run)
            checks = transfer_inspection(nodes, roots)
            save(run / "transfer-check.json", checks)
            probe = read(run / "probe.json")
            matching = [rid for rid in checks["decode"]["transfer_request_ids"] if probe["request_id"] in rid]
            if not matching:
                raise RuntimeError("SSE completed but no matching successful Decode KV transfer log was found")
            if arm == "both":
                require_both_observation(nodes["prefill"], run)
            status.update(status="probe_passed", kv_transfer_verified=True, matching_transfer_ids=matching)
        else:
            client = client_command(config, run, concurrency, args.duration)
            save(run / "client-command.json", client)
            client_job = run / "client-job"
            launched.append((nodes["prefill"], client_job))
            nodes["prefill"].call(
                "start",
                "--job-dir",
                client_job,
                data={
                    "argv": [
                        config.get("worker_python", "python3"),
                        str(KIT / "run_client.py"),
                        "--config",
                        str(run.parents[1] / "runtime-config.json"),
                        "--run-dir",
                        str(run),
                        "--concurrency",
                        str(concurrency),
                        "--duration",
                        str(args.duration),
                    ]
                },
            )
            (run / "agentx.log").symlink_to(client_job / "stdout.log")
            status.update(status="running", profiling_duration=args.duration, client_timeout=args.client_timeout)
            save(run / "status.json", status)
            wait_job(nodes["prefill"], client_job, args.client_timeout, nodes, roots, args.metrics_interval, run)
            save(run / "agentx.exitcode.json", 0)
            report = run / "artifacts/profile_export_aiperf.json"
            data = read(report)
            if not isinstance(data, dict) or not data.get("request_count", {}).get("avg", 0):
                raise RuntimeError("AgentX exited without a nonempty profiling export")
            checks = transfer_inspection(nodes, roots)
            save(run / "transfer-check.json", checks)
            if checks["decode"]["transfer_success_count"] == 0:
                raise RuntimeError("No successful Decode KV transfer was logged in this benchmark")
            if arm == "both":
                require_both_observation(nodes["prefill"], run)
            status.update(status="completed", kv_transfer_verified=True)
    except BaseException as error:
        failure = error
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        for node, job in reversed(launched):
            try:
                node.call("stop", "--job-dir", job, timeout=150)
            except Exception as error:
                cleanup_failures.append(f"{node.role}/{job.name}: {error}")
        # Preserve final inspection before archiving; no new inference requests.
        for role, node in nodes.items():
            try:
                pointer = inspections.get(role, {}).get("run")
                source = Path(pointer) if pointer else roots.get(role)
                if source is not None:
                    node.archive(source, run / f"{role}-raw.tar.gz")
            except Exception as error:
                status.setdefault("archive_errors", []).append(f"{role}: {error}")
        if cleanup_failures:
            status.update(status="failed", cleanup_errors=cleanup_failures)
        if status.get("archive_errors") and failure is None:
            failure = RuntimeError("Raw worker archive could not be saved: " + "; ".join(status["archive_errors"]))
            status.update(status="failed", error=str(failure))
        status["finished"] = now()
        save(run / "status.json", status)
        say(
            f"{run.name}: {status['status']}; owned jobs stopped"
            if not cleanup_failures
            else f"{run.name}: CLEANUP FAILED; matrix must stop"
        )
    if cleanup_failures:
        raise RuntimeError("Cleanup failed: " + "; ".join(cleanup_failures))
    if failure:
        raise failure


def capture_metrics(node, run):
    result = subprocess.run(
        node.command(
            [
                node.config.get("worker_python", "python3"),
                str(KIT / "capture_metrics.py"),
                "--run-dir",
                str(run),
                "--config",
                str(run.parents[1] / "runtime-config.json"),
            ]
        ),
        text=True,
        capture_output=True,
        timeout=25,
    )
    if result.returncode:
        with (run / "metrics-errors.log").open("a") as handle:
            handle.write(now() + " " + result.stderr[-1000:] + "\n")


def wait_job(node, job, timeout, nodes, roots, interval, run):
    deadline = time.monotonic() + timeout
    last_check, last_log = 0, 0
    while True:
        state = node.call("status", "--job-dir", job)
        if state["status"] == "exited":
            if state.get("exitcode") != 0 or state.get("cleanup_error"):
                raise RuntimeError(f"{job.name} exited {state.get('exitcode')}: inspect {job}/stdout.log")
            return
        if not state["alive"]:
            raise RuntimeError(f"Job supervisor died: {job}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{job.name} exceeded {timeout}s including preparation/warmup/drain")
        if time.monotonic() - last_check >= interval:
            for role, owner in nodes.items():
                worker_state = owner.call("status", "--job-dir", run / f"{role}-job")
                if worker_state["status"] == "exited" or not worker_state["alive"]:
                    raise RuntimeError(f"{role} worker launcher exited during the benchmark")
            router_state = node.call("status", "--job-dir", run / "router-job")
            if router_state["status"] == "exited" or not router_state["alive"]:
                raise RuntimeError("Router exited during the benchmark")
            transfer_inspection(nodes, roots)
            capture_metrics(node, run)
            last_check = time.monotonic()
        if time.monotonic() - last_log >= 60:
            say(f"{run.name}: {job.name} running; remaining total job budget {int(deadline - time.monotonic())}s")
            last_log = time.monotonic()
        time.sleep(3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--arms", nargs="+", choices=("both", "consistent_hash"), default=["both", "consistent_hash"])
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[8, 32, 64, 128])
    parser.add_argument("--duration", type=int, default=3600)
    parser.add_argument("--worker-ready-timeout", type=int, default=36000)
    parser.add_argument("--router-ready-timeout", type=int, default=600)
    parser.add_argument("--client-timeout", type=int, default=10800)
    parser.add_argument("--probe-timeout", type=int, default=600)
    parser.add_argument("--metrics-interval", type=int, default=30)
    parser.add_argument("--cooldown", type=int, default=30)
    parser.add_argument("--output-root", type=Path, default=KIT.parent / "agentx-a3/pd-two-routers")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--startup-check-only", action="store_true")
    mode.add_argument("--probe-only", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)
    if any(
        value <= 0
        for value in [
            *args.concurrencies,
            args.duration,
            args.worker_ready_timeout,
            args.router_ready_timeout,
            args.client_timeout,
            args.probe_timeout,
            args.metrics_interval,
            args.cooldown,
        ]
    ):
        parser.error("durations, timeouts and concurrencies must be positive")
    if len(set(args.arms)) != len(args.arms) or len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error("duplicate arms/concurrencies are not allowed")
    if args.client_timeout <= args.duration:
        parser.error("client-timeout must exceed benchmark duration to allow preparation and draining")
    if (args.probe_only or args.startup_check_only) and len(args.concurrencies) != 1:
        parser.error("check/probe mode requires exactly one --concurrencies value")
    config = read(args.config)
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
        for row in experiments:
            target = Path(row["directory"])
            target.mkdir(parents=True)
            save(target / "client-command.json", client_command(config, target, row["concurrency"], args.duration))
            for role in ("prefill", "decode"):
                save(target / f"{role}-launch.json", {"argv": worker_command(role, config, target / f"{role}-workers")})
        say("Dry run complete: no SSH, docker, worker, Router or AgentX was started")
        return 0
    if sys.platform != "linux" or Path("/.dockerenv").exists():
        raise RuntimeError("Run the controller on the 112 HOST, not inside a container")
    import fcntl

    lock = Path("/tmp/a3-pd-two-routers.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    (root / "controller.pid").write_text(str(os.getpid()) + "\n")
    p, d, versions = preflight(config, args.arms)
    save(root / "runtime-config.json", config)
    for arm in args.arms:
        save(root / arm / "versions.json", versions[arm])
    failures = 0
    for i, experiment in enumerate(experiments):
        say(f"[{i + 1}/{len(experiments)}] Cold start: {Path(experiment['directory']).name}")
        try:
            one(args, config, {"prefill": p, "decode": d}, versions, experiment)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            failures += 1
            say(f"FAILED: {type(error).__name__}: {error}")
            state = read(Path(experiment["directory"]) / "status.json")
            # Cleanup failure always halts. Opt-in continuation never bypasses
            # inability to prove owned jobs have stopped.
            if state.get("cleanup_errors") or not args.continue_on_error:
                break
        if i + 1 < len(experiments):
            time.sleep(args.cooldown)
    say(f"Matrix finished: {failures} failed; raw artifacts: {root}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
