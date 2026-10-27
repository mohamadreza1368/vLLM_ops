#!/usr/bin/env bash
set -e

# ==============================================================================
# Convertor vLLM Gateway - Run Qwen 27B with 1M Context (YaRN + LMCache)
# ==============================================================================

export VLLM_USE_V1=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export TRITON_CACHE_DIR=/tmp/.triton_cache

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.8-27B-FP8}"
VLLM_PORT="${VLLM_PORT:-8005}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
LMCACHE_PORT="${LMCACHE_PORT:-5555}"
LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8085}"
LMCACHE_CHUNK_SIZE="${LMCACHE_CHUNK_SIZE:-784}"
LMCACHE_L1_SIZE_GB="${LMCACHE_L1_SIZE_GB:-60}"
LMCACHE_HOST="${LMCACHE_HOST:-tcp://127.0.0.1}"

# Check if LMCache server is already running, if not start it in background
if ! python3 -c "import socket; s = socket.socket(); s.connect(('127.0.0.1', int('${LMCACHE_PORT}'))); s.close()" 2>/dev/null; then
    echo "LMCache server is not running on port ${LMCACHE_PORT}. Starting LMCache server in background..."
    lmcache server --port "${LMCACHE_PORT}" --http-port "${LMCACHE_HTTP_PORT}" --chunk-size "${LMCACHE_CHUNK_SIZE}" --l1-size-gb "${LMCACHE_L1_SIZE_GB}" --eviction-policy LRU --max-workers 4 &
    sleep 3
fi

echo "Starting vLLM with 1,000,000 Context Length for ${MODEL_NAME} on port ${VLLM_PORT}..."

exec vllm serve "${MODEL_NAME}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enforce-eager \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --mm-encoder-tp-mode data \
  --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}' \
  --max-model-len 1000000 \
  --kv-transfer-config "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"${LMCACHE_HOST}\",\"lmcache.mp.port\":${LMCACHE_PORT},\"lmcache.mp.mq_timeout\":300}}"
