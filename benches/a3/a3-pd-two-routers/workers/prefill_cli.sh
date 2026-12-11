#!/usr/bin/env bash
# Standalone worker CLI for parameter review/manual launch, not the cross-node benchmark controller.
# Requires the patched vLLM 0.32.0 and rebuilt Rust frontend in the Ascend container.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy HCCL_OP_EXPANSION_MODE
export MODEL_PATH="/home/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_RUST_FRONTEND=1
export VLLM_RUST_FRONTEND_PATH="${VLLM_RUST_FRONTEND_PATH:-auto}"
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pinned_reserve_segment_size_mb:256
export PYTHONHASHSEED=42
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
export GLOO_SOCKET_IFNAME=enp196s0f0
export TP_SOCKET_IFNAME=enp196s0f0
export HCCL_SOCKET_IFNAME=enp196s0f0
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib"
export VLLM_HOST_IP=10.145.22.112
export HCCL_IF_IP="$VLLM_HOST_IP"
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
KV_EVENTS_CONFIG="$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://10.145.22.112:23500","replay_endpoint":"tcp://10.145.22.112:23600","topic":"pd-prefill-%s"}' "$(date +%s)-$$")"
mkdir -p logs/prefill

for rank in 0 1 2 3; do
  start=$((rank * 4))
  ASCEND_RT_VISIBLE_DEVICES="$start,$((start + 1)),$((start + 2)),$((start + 3))" \
  vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port "$((7100 + rank))" \
    --grpc-port "$((17100 + rank))" \
    --data-parallel-size 4 \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$VLLM_HOST_IP" \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 1 \
    --prefill-context-parallel-size 4 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name dsv41 \
    --max-model-len 1048576 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 16 \
    --speculative-config '{
  "method": "dspark",
  "num_speculative_tokens": 5
}' \
    --trust-remote-code \
    --block-size 128 \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization 0.9 \
    --quantization ascend \
    --engram-config '{
  "cpu_offload": true,
  "dp_shared_memory": true
}' \
    --additional-config '{
  "enable_cpu_binding": true,
  "enable_fused_mc2": 2,
  "enable_flashcomm1": false,
  "multistream_overlap_shared_expert": false
}' \
    --kv-transfer-config '{
  "kv_connector": "MooncakeHybridConnector",
  "kv_role": "kv_producer",
  "kv_port": 30000,
  "kv_connector_extra_config": {
    "prefill": {
      "dp_size": 4,
      "tp_size": 1
    },
    "decode": {
      "dp_size": 16,
      "tp_size": 1
    }
  }
}' \
    --language-model-only \
    --enable-prefill-progress \
    --prefix-caching-hash-algo sha256_cbor \
    --kv-events-config "$KV_EVENTS_CONFIG" \
    --enforce-eager \
    --swa-bounded-replay \
    --enable-prefix-caching \
    > "logs/prefill/rank-$rank.log" 2>&1 &
done

wait
