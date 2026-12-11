#!/usr/bin/env bash
# Official v0.1.15 consistent_hash Router for the DeepSeek A3 P4/D16 worker kit.
set -euo pipefail

BLOG_ROOT="${BLOG_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
NEW_ROUTER="${NEW_ROUTER:-$BLOG_ROOT/router-0-1-15/router}"
RUN_DIR="${BASELINE_RUN_DIR:-$BLOG_ROOT/agentx-a3/pd-baseline/router-ch-$(date +%Y%m%d-%H%M%S)}"

if (( $# > 1 )) || { (( $# == 1 )) && [[ "$1" != --dry-run ]]; }; then
  echo 'Usage: bash start_pd_baseline_router.sh [--dry-run]' >&2
  exit 2
fi

ROUTER_BIN="${CH_ROUTER_BIN:-${ROUTER_BIN:-}}"
if [[ -z "$ROUTER_BIN" ]]; then
  if [[ ! -f "$NEW_ROUTER/router-binary.txt" ]]; then
    echo "No binary path receipt: $NEW_ROUTER/router-binary.txt" >&2
    echo 'Set CH_ROUTER_BIN to the actual compiled v0.1.15 executable path.' >&2
    exit 1
  fi
  ROUTER_BIN="$(cat "$NEW_ROUTER/router-binary.txt")"
fi

if [[ ! -x "$ROUTER_BIN" ]]; then
  echo "Router executable missing or not executable: $ROUTER_BIN" >&2
  exit 1
fi
ROUTER_BIN="$(realpath -- "$ROUTER_BIN")"

if ! VERSION_OUTPUT="$("$ROUTER_BIN" --version 2>&1)"; then
  printf 'Router --version failed:\n%s\n' "$VERSION_OUTPUT" >&2
  exit 1
fi
VERSION_OUTPUT="${VERSION_OUTPUT//$'\r'/}"
# v0.1.15 emits DEBUG lines before clap handles --version. Match an exact
# version line, not the entire output or a substring of a path/debug message.
if ! grep -qxE 'vllm-router[[:space:]]+0\.1\.15[[:space:]]*' <<< "$VERSION_OUTPUT"; then
  printf 'Expected official baseline version vllm-router 0.1.15; got:\n%s\n' "$VERSION_OUTPUT" >&2
  exit 1
fi

PD_ARGS=()
for port in $(seq 7100 7103); do
  PD_ARGS+=(--prefill "http://10.145.22.112:$port")
done
for port in $(seq 7100 7115); do
  PD_ARGS+=(--decode "http://10.145.22.113:$port")
done

CMD=("$ROUTER_BIN"
  --host 127.0.0.1 --port 18490
  --prometheus-host 127.0.0.1 --prometheus-port 28510
  --vllm-pd-disaggregation --kv-connector nixl
  --policy consistent_hash
  --prefill-policy consistent_hash --decode-policy consistent_hash
  --intra-node-data-parallel-size 1
  --max-payload-size 33554432 --request-timeout-secs 3300
  "${PD_ARGS[@]}")

printf 'Router binary: %s\nVersion: vllm-router 0.1.15\nRun directory: %s\n' "$ROUTER_BIN" "$RUN_DIR"
if [[ "${1:-}" == --dry-run ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$RUN_DIR"
printf '%s\n' "$ROUTER_BIN" > "$RUN_DIR/router-binary.txt"
printf 'vllm-router 0.1.15\n' > "$RUN_DIR/router-version.txt"
printf '%s\n' "$VERSION_OUTPUT" > "$RUN_DIR/router-version-raw.txt"
sha256sum "$ROUTER_BIN" > "$RUN_DIR/router.sha256"

# Workers are reached directly over the service network, without HTTP proxies.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
unset VLLM_ROUTER_TOKENIZER VLLM_ROUTER_L0_CACHE VLLM_ROUTER_L1_CACHE
export RUST_LOG="${RUST_LOG:-info}"

# The caller's nohup PID remains the Router PID after exec.
exec "${CMD[@]}"
