#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python3}" -u "$SCRIPT_DIR/pd_workers.py" prefill \
  --ip 10.145.22.112 --interface enp196s0f0 "$@"
