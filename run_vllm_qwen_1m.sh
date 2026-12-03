#!/usr/bin/env bash
set -e

# ==============================================================================
# Convertor vLLM Gateway - Run Qwen/Qwen3.5-2B with Rust Frontend
# ==============================================================================

export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-2B}"
VLLM_PORT="${VLLM_PORT:-8005}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"

echo "Starting vLLM for ${MODEL_NAME} on port ${VLLM_PORT} (VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND})..."

exec vllm serve "${MODEL_NAME}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${VLLM_PORT}" \
  --trust-remote-code \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --enable-auto-tool-choice \
  --tool-call-parser "${TOOL_CALL_PARSER}" \
  --reasoning-parser "${REASONING_PARSER}"
