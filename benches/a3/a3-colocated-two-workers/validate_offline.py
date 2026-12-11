#!/usr/bin/env python3
"""Offline package checks. Does not connect to A3, SSH, Docker, or model APIs."""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parent
    checks = []
    for path in root.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    checks.append({"check": "all Python files parse", "passed": True})
    for name in (
        "run_matrix.py",
        "run_worker.py",
        "start_router.py",
        "run_client.py",
        "build_routers.py",
        "probe_mixed.py",
        "capture_metrics.py",
        "show_commands.py",
        "export_agentx_matrix.py",
        "node_control.py",
    ):
        result = subprocess.run(
            [sys.executable, str(root / name), "--help"], capture_output=True, text=True, timeout=30
        )
        if result.returncode:
            raise RuntimeError(f"{name} --help: {result.stderr}")
        checks.append({"check": name + " --help", "passed": True})
    if sys.platform == "linux":
        for path in root.glob("*.sh"):
            subprocess.run(["bash", "-n", str(path)], check=True)
            if b"\r" in path.read_bytes():
                raise RuntimeError(f"CRLF shell script: {path.name}")
            checks.append({"check": path.name + " bash -n / LF", "passed": True})
    (root / f"validation-cli-{sys.platform}.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-W", "error::ResourceWarning", "-m", "unittest", "-v", "test_mixed"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (root / f"validation-tests-{sys.platform}.log").write_text(result.stdout, encoding="utf-8")
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)
    print(f"CLI / syntax checks passed: {len(checks)}; no A3 execution")


if __name__ == "__main__":
    main()
