import tempfile
import pytest
from unittest.mock import patch, MagicMock
from app.services.vllm_client import VLLMClient
from app.services import gpu_service
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.db.repositories.logs import LogRepository
from app.services.background_logger import log_api_request
from app.db.session import get_db_connection


def test_vllm_metrics_prefix_cache_parsing():
    client = VLLMClient(base_url="http://127.0.0.1:8005")
    sample_metrics = """
# HELP vllm:gpu_cache_usage_factor GPU KV-cache usage.
# TYPE vllm:gpu_cache_usage_factor gauge
vllm:gpu_cache_usage_factor{model_name="test-model"} 0.452
# HELP vllm:gpu_prefix_cache_hit_rate GPU prefix cache hit rate.
# TYPE vllm:gpu_prefix_cache_hit_rate gauge
vllm:gpu_prefix_cache_hit_rate{model_name="test-model"} 0.785
# HELP vllm:num_requests_running Number of requests currently running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="test-model"} 3
    """
    parsed = client._parse_prometheus_metrics(sample_metrics)
    assert parsed["gpu_cache_usage_percent"] == 45.2
    assert parsed["prefix_cache_hit_rate"] == 78.5
    assert parsed["num_requests_running"] == 3


def test_vllm_metrics_prefix_cache_ratio_parsing():
    client = VLLMClient(base_url="http://127.0.0.1:8005")
    sample_metrics = """
vllm:gpu_cache_usage_percent 35.0
vllm:prefix_cache_hits_total 80
vllm:prefix_cache_queries_total 100
    """
    parsed = client._parse_prometheus_metrics(sample_metrics)
    assert parsed["gpu_cache_usage_percent"] == 35.0
    assert parsed["prefix_cache_hit_rate"] == 80.0


def test_gpu_nvml_error_resets_initialization():
    # Verify that an exception during pynvml query resets _pynvml_initialized
    gpu_service._pynvml_initialized = True
    gpu_service._pynvml_lib = MagicMock()
    gpu_service._pynvml_lib.nvmlDeviceGetCount.side_effect = RuntimeError("NVML driver lost")

    res = gpu_service._query_pynvml()
    assert res is None
    assert gpu_service._pynvml_initialized is False

    # Verify that an exception during ctypes nvml query resets _nvml_initialized
    mock_lib = MagicMock()
    gpu_service._cached_nvml_lib = mock_lib
    gpu_service._cached_nvml_fns = {
        "init_fn": MagicMock(return_value=0),
        "count_fn": MagicMock(side_effect=RuntimeError("TLS allocation failed")),
    }
    gpu_service._nvml_initialized = True

    res = gpu_service._query_nvml()
    assert res is None
    assert gpu_service._nvml_initialized is False


def test_log_repository_cached_tokens():
    temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    db_path = temp_file.name
    init_db(db_path)

    _, key_rec = ApiKeyRepository.create("UserTestCache", db_path=db_path)
    key_id = key_rec["id"]

    # Log request directly via LogRepository.create
    LogRepository.create(
        api_key_id=key_id,
        endpoint="/v1/chat/completions",
        model="Qwen/Qwen2.5-Coder-7B-Instruct",
        prompt="Sample prompt with long shared prefix",
        completion="Sample response",
        total_tokens=150,
        prompt_tokens=120,
        completion_tokens=30,
        cached=0,  # KV cache hit will set cached=1 automatically if cached_tokens > 0
        cached_tokens=96,
        db_path=db_path,
    )

    latest = LogRepository.get_latest_for_key(key_id, db_path=db_path)
    assert latest is not None
    assert latest["cached"] == 1
    assert latest["cached_tokens"] == 96

    stats = LogRepository.get_key_token_stats(key_id, db_path=db_path)
    assert stats["cached_tokens"] == 96
    assert stats["total_tokens"] == 150
