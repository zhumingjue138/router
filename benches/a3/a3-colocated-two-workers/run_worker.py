#!/usr/bin/env python3
"""Manual container entry: launch one owned TP4/DP4 worker or print its CLI."""

import argparse
import json
import shlex
from pathlib import Path

import node_control as node
from mixed_config import KIT, read, save, validate, worker_configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--worker", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = validate(read(args.config))
    worker = next((w for w in config["workers"] if w["name"] == args.worker), None)
    if worker is None:
        parser.error("worker must match a configured worker name")
    run = args.run_dir.resolve()
    if args.dry_run:
        cfg = worker_configuration(config, worker, run, "dry-run-" + worker["name"])
        save(run / "worker-command.json", cfg)
        print(shlex.join(cfg["argv"]))
        return
    node.check_runtime(dict(config, selected_worker=worker["name"]))
    node.check_ports(worker_configuration(config, worker, run, "check")["plan"]["ports"])
    cfg = node.plan_worker({"config": config, "worker": worker["name"], "run": str(run)})
    job = run / "manual-job"
    state = node.start(
        job,
        {
            "argv": cfg["argv"],
            "environment": cfg["environment"],
            "stdout_path": str(run / "worker.log"),
            "resource_lock": "/tmp/a3-agentx-matrix.lock",
        },
    )
    print(json.dumps({"run": str(run), "job": str(job), "state": state}, indent=2))
    print("CLI: " + shlex.join(cfg["argv"]))
    print("Stop: python3 " + shlex.quote(str(KIT / "node_control.py")) + " stop --job-dir " + shlex.quote(str(job)))


if __name__ == "__main__":
    main()
