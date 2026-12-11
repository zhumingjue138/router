#!/usr/bin/env python3
"""Read-only manual snapshot of both workers and the regular Router pool."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mixed_config import KIT, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("both", "consistent_hash"), required=True)
    args = parser.parse_args()
    payload = {"config": read(args.config), "run": str(args.run_dir.resolve()), "arm": args.arm}
    subprocess.run(
        [sys.executable, str(KIT / "node_control.py"), "observe"], input=json.dumps(payload), text=True, check=True
    )


if __name__ == "__main__":
    main()
