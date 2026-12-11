#!/usr/bin/env python3
"""Manual regular-pool Router entry; both requires two live worker snapshots."""

import argparse
import os
import shlex
from pathlib import Path

from build_routers import verify
from mixed_config import KIT, clean_environment, read, router_configuration, save, validate
from run_matrix import binary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("both", "consistent_hash"))
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--router-bin", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--snapshot", action="append", default=[], metavar="WORKER=SNAPSHOT_JSON")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = validate(read(args.config))
    binary = str(args.router_bin.resolve()) if args.router_bin else binary_path(config, args.arm)
    receipt = verify(binary, args.arm)
    snapshots = {}
    for item in args.snapshot:
        name, path = item.split("=", 1)
        if name in snapshots:
            parser.error("Duplicate snapshot worker")
        snapshots[name] = read(path)
    run = args.run_dir.resolve()
    cfg = router_configuration(args.arm, binary, config, run, snapshots)
    save(run / "router-build-receipt.json", receipt)
    print(shlex.join(cfg["argv"]), flush=True)
    if not args.dry_run:
        os.execvpe(binary, cfg["argv"], clean_environment(cfg["environment"]))


if __name__ == "__main__":
    main()
