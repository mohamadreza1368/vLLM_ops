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
MAX_LORA_RANK="${MAX_LORA_RANK:-32}"
LORA_MODULES="${LORA_MODULES:-qwen3.8-opencode=harness-hub/Qwen3.8-27B-opencode-adapted}"
MAMBA_CACHE_MODE="${MAMBA_CACHE_MODE:-align}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_xml}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
DEFAULT_CHAT_TEMPLATE_KWARGS="${DEFAULT_CHAT_TEMPLATE_KWARGS:-{\"enable_thinking\": ${ENABLE_THINKING}}}"

echo "Starting vLLM with Context Length ${MAX_MODEL_LEN} for ${MODEL_NAME} on port ${VLLM_PORT} (CPU Offload: ${CPU_OFFLOAD_BYTES} bytes, LoRA: ${LORA_MODULES})..."

exec vllm serve "${MODEL_NAME}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-lora \
  --max-lora-rank "${MAX_LORA_RANK}" \
  --lora-modules "${LORA_MODULES}" \
  --language-model-only \
  --enable-prefix-caching \
  --mamba-cache-mode "${MAMBA_CACHE_MODE}" \
  --enable-auto-tool-choice \
  --tool-call-parser "${TOOL_CALL_PARSER}" \
  --reasoning-parser "${REASONING_PARSER}" \
  --default-chat-template-kwargs "${DEFAULT_CHAT_TEMPLATE_KWARGS}" \
  --disable-log-stats \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}' \
  --max-model-len "${MAX_MODEL_LEN}" \
  --kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use_per_rank\":${CPU_OFFLOAD_BYTES},\"lazy_offload\":false}}"
