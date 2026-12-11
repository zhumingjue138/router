#!/usr/bin/env python3
"""Print actual worker, Router and AgentX CLI from a saved experiment."""

import argparse
import json
import shlex
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    for title, name in (
        ("worker112", "worker112-launch.json"),
        ("worker113", "worker113-launch.json"),
        ("Router", "configuration.json"),
        ("AgentX", "client-command.json"),
    ):
        path = args.run_dir / name
        print(f"\n{title} ({path}):")
        if not path.is_file():
            print("Not generated for this run/mode yet")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key, value in sorted(data.get("environment", {}).items()):
                print(f"export {key}={shlex.quote(value)}")
            data = data["argv"]
        print(shlex.join(data))
    environment = args.run_dir / "client-environment.json"
    if environment.is_file():
        print(f"\nAgentX environment ({environment}):")
        for key, value in sorted(json.loads(environment.read_text(encoding="utf-8")).items()):
            print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
