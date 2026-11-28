import os

# Disable waiting for live vLLM server during test execution
os.environ["WAIT_FOR_VLLM_READY"] = "false"
