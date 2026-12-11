#!/usr/bin/env python3
"""112 HOST helper for the optional manual both Router entry point."""

import argparse
from pathlib import Path

from pd_config import KIT, read
from run_pd_matrix import Node, save_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--decode-output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    node = Node("decode", read(args.config))
    state = node.call("inspect", "--root", args.decode_output_root, "--role", "decode")
    if not state["ready"]:
        raise RuntimeError(f"Decode not ready: {state}")
    save_snapshot(node, state["run"], args.output.resolve())
    print(f"Copied current Decode plans and capacities to {args.output.resolve()}")


if __name__ == "__main__":
    main()
