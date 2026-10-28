#!/usr/bin/env bash
set -e

# ==============================================================================
# Convertor vLLM Gateway - Run Qwen 27B with 1M Context (YaRN + SimpleCPUOffload)
# ==============================================================================

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.8-27B-FP8}"
VLLM_PORT="${VLLM_PORT:-8005}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
CPU_OFFLOAD_BYTES="${CPU_OFFLOAD_BYTES:-128849018880}"

echo "Starting vLLM with 1,000,000 Context Length for ${MODEL_NAME} on port ${VLLM_PORT} (CPU Offload: 120GB)..."

exec vllm serve "${MODEL_NAME}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --mm-encoder-tp-mode data \
  --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}' \
  --max-model-len 1000000 \
  --kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use_per_rank\":${CPU_OFFLOAD_BYTES},\"lazy_offload\":false}}"
