#!/usr/bin/env python3
"""Validate the two standalone kits offline; never connects to benchmark hosts."""

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error(
            "Run combined kit validation on Linux / WSL; P/D worker tests require POSIX socket and shell behavior"
        )
    root = Path(__file__).resolve().parent
    output = args.output_dir or root / ".validation"
    output.mkdir(parents=True, exist_ok=True)
    kits = [root / "a3-colocated-two-workers", root / "a3-pd-two-routers"]
    checks, logs, test_runs = [], [], []
    for kit in kits:
        for path in kit.rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for path in kit.rglob("*.json"):
            json.loads(path.read_text(encoding="utf-8-sig"))
        for sums in kit.rglob("SHA256SUMS"):
            for line in sums.read_text(encoding="utf-8").splitlines():
                expected, name = line.split(None, 1)
                path = (sums.parent / name.lstrip("* ")).resolve()
                if not path.is_relative_to(kit.resolve()):
                    raise ValueError(f"Checksum path escapes its kit: {name}")
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"Checksum mismatch: {path}")
        checks.append({"kit": kit.name, "check": "Python / JSON syntax and packaged checksums", "passed": True})
        if sys.platform == "linux":
            for script in kit.rglob("*.sh"):
                subprocess.run(["bash", "-n", str(script)], check=True)
                if b"\r" in script.read_bytes():
                    raise ValueError(f"Shell script has CRLF endings: {script}")
            checks.append({"kit": kit.name, "check": "bash -n and LF endings", "passed": True})
    commands = [
        (kits[0], ["-m", "unittest", "-v", "test_mixed"]),
        (kits[1], ["-m", "unittest", "-v", "test_pd_matrix"]),
        (kits[1] / "workers", ["-m", "unittest", "-v", "test_pd_workers", "test_start_pd_baseline_router"]),
    ]
    for cwd, arguments in commands:
        display = f"$ (cd {cwd.relative_to(root).as_posix()} && python3 {' '.join(arguments)})"
        print(display, flush=True)
        result = subprocess.run(
            [sys.executable, *arguments],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(result.stdout, end="", flush=True)
        logs.append(display + "\n" + result.stdout)
        count = re.search(r"Ran (\d+) tests?", result.stdout)
        skipped = re.search(r"OK \(skipped=(\d+)\)", result.stdout)
        test_runs.append(
            {
                "directory": cwd.relative_to(root).as_posix(),
                "command": "python3 " + " ".join(arguments),
                "tests": int(count[1]) if count else None,
                "skipped": int(skipped[1]) if skipped else 0,
                "exitcode": result.returncode,
            }
        )
    summary = {
        "platform": sys.platform,
        "scope": "Offline only; no A3, SSH, Docker, NPU, Router binary or AgentX service execution",
        "checks": checks,
        "test_runs": test_runs,
        "passed": all(item["exitcode"] == 0 for item in test_runs),
    }
    (output / f"tests-{sys.platform}.log").write_text("\n".join(logs), encoding="utf-8")
    (output / f"summary-{sys.platform}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
