#!/usr/bin/env python3
"""Manual Router entry point inside the 112 container; supports nohup."""

import argparse
import os
from pathlib import Path

from build_routers import verify
from pd_config import KIT, clean_environment, read, router_configuration, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("both", "consistent_hash"))
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--router-bin", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prefill-run", type=Path)
    parser.add_argument("--decode-snapshot", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    binary = args.router_bin or Path(
        config.get(f"{args.arm}_binary")
        or (KIT.parent / "router-pd-bins" / f"{args.arm}-binary.txt").read_text().strip()
    )
    receipt = verify(binary, args.arm)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg = router_configuration(args.arm, binary.resolve(), config, run, args.prefill_run, args.decode_snapshot)
    save(run / "router-build-receipt.json", receipt)
    print(" ".join(__import__("shlex").quote(arg) for arg in cfg["argv"]), flush=True)
    if not args.dry_run:
        os.execvpe(str(binary.resolve()), cfg["argv"], clean_environment(cfg["environment"]))


if __name__ == "__main__":
    main()
