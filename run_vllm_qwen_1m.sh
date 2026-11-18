#!/usr/bin/env bash
set -e

# ==============================================================================
# Convertor vLLM Gateway - Run Qwen 27B with 1M Context (YaRN + SimpleCPUOffload)
# Hardened for 24/7 long-running stability: Anti-OOM, jemalloc, expandable segments
# ==============================================================================

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
# PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" is omitted because it breaks SimpleCPUOffloadConnector pinned memory
# export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Check and activate jemalloc if present on host / container to eliminate memory fragmentation
if [ -f /usr/lib/x86_64-linux-gnu/libjemalloc.so.2 ]; then
    export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
elif [ -f /usr/lib/x86_64-linux-gnu/libjemalloc.so ]; then
    export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so
fi

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.8-27B-FP8}"
VLLM_PORT="${VLLM_PORT:-8005}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
CPU_OFFLOAD_BYTES="${CPU_OFFLOAD_BYTES:-128849018880}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1000000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"

echo "Starting vLLM with Context Length ${MAX_MODEL_LEN} for ${MODEL_NAME} on port ${VLLM_PORT} (CPU Offload: ${CPU_OFFLOAD_BYTES} bytes, Max Seqs: ${MAX_NUM_SEQS})..."

exec vllm serve "${MODEL_NAME}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --enable-prefix-caching \
  --disable-log-stats \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}' \
  --max-model-len "${MAX_MODEL_LEN}" \
  --kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use_per_rank\":${CPU_OFFLOAD_BYTES},\"lazy_offload\":false}}"
