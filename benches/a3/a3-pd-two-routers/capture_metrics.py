#!/usr/bin/env python3
"""Bounded, read-only Router and all-rank metrics snapshots inside 112."""

import argparse
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pd_config import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = read(args.config)
    output = args.run_dir / "metrics"
    output.mkdir(exist_ok=True)
    stamp = str(time.time_ns())
    endpoints = [
        ("router.prom", "http://127.0.0.1:28510/metrics"),
        ("router-loads.json", "http://127.0.0.1:18490/get_loads"),
    ]
    endpoints += [
        (f"{role}-{rank:02d}.prom", f"http://{config[role + '_ip']}:{7100 + rank}/metrics")
        for role, size in (("prefill", 4), ("decode", 16))
        for rank in range(size)
    ]

    def fetch(item):
        name, url = item
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        path = output / f"{stamp}-{name}"
        try:
            with opener.open(url, timeout=5) as response:
                path.write_bytes(response.read())
        except Exception as error:
            path.with_suffix(path.suffix + ".error.txt").write_text(f"{url}: {type(error).__name__}: {error}\n")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, endpoints))


if __name__ == "__main__":
    main()
