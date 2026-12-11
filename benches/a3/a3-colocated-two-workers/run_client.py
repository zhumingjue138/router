#!/usr/bin/env python3
"""Keep AgentX IPC in a short /tmp directory; preserve the command and exit code."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from mixed_config import KIT, clean_environment, client_command, read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--duration", type=int, required=True)
    args = parser.parse_args()
    config, run = read(args.config), args.run_dir.resolve()
    command = client_command(config, run, args.concurrency, args.duration)
    save(run / "client-command.json", command)
    cache = config.get("mmap_cache", str(KIT.parent / "agentx-a3/dataset-mmap"))
    Path(cache).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pdx-", dir="/tmp") as temporary:
        extra = {
            "PYTHONPATH": os.pathsep.join(filter(None, (str(KIT / "identity_adapter"), os.environ.get("PYTHONPATH")))),
            "AGENTX_RUN_DIR": str(run),
            "AIPERF_DATASET_MMAP_CACHE_DIR": cache,
            "AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID": "true",
            "TOKENIZERS_PARALLELISM": "false",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
            "TMPDIR": temporary,
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }
        save(run / "client-environment.json", extra)
        # Child remains below the node supervisor; its full descendant tree is
        # recorded, so timeout/TERM cleans AgentX worker processes as well.
        code = subprocess.call(command, cwd=run, env=clean_environment(extra))
    (run / "agentx.exitcode").write_text(str(code) + "\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
