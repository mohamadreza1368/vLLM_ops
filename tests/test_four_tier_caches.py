import tempfile
import time
import pytest
from unittest.mock import AsyncMock, patch

from app.core.metadata_cache import MetadataCache
from app.core.semantic_cache import SemanticCache
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.db.repositories.models import ModelAliasRepository, ModelRepository
from app.services.model_service import ModelService
from app.schemas.openai import ChatCompletionRequest, ChatMessage
from app.services.chat_service import ChatService


def test_metadata_cache_api_key_and_expiry():
    cache = MetadataCache(default_ttl=1, max_entries=10)
    fake_key = {"id": 101, "user_name": "TestUser", "is_active": 1, "rpm_limit": 60}
    cache.set_api_key("hash_abc", fake_key)

    fetched = cache.get_api_key("hash_abc")
    assert fetched is not None
    assert fetched["id"] == 101
    assert fetched["user_name"] == "TestUser"

    # Wait for TTL expiry
    time.sleep(1.1)
    assert cache.get_api_key("hash_abc") is None


def test_metadata_cache_allowed_models_and_invalidation():
    cache = MetadataCache(default_ttl=60, max_entries=10)
    cache.set_allowed_models(101, {"Qwen/Qwen2.5-Coder-7B-Instruct", "meta-llama/Llama-3"})

    models = cache.get_allowed_models(101)
    assert models is not None
    assert "Qwen/Qwen2.5-Coder-7B-Instruct" in models

    # Invalidate key
    cache.invalidate_key(101)
    assert cache.get_allowed_models(101) is None


def test_metadata_cache_model_aliases():
    cache = MetadataCache(default_ttl=60, max_entries=10)
    cache.set_single_alias(101, "fast-coder", "Qwen/Qwen2.5-Coder-7B-Instruct")

    target = cache.get_model_alias(101, "fast-coder")
    assert target == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert cache.get_model_alias(101, "non-existent") is None

    cache.invalidate_key(101)
    assert cache.get_model_alias(101, "fast-coder") is None


def test_semantic_cache_rephrased_query_hit():
    cache = SemanticCache(default_ttl=60, threshold=0.70, max_entries=100)
    model = "Qwen/Qwen2.5-Coder-7B-Instruct"

    q1_messages = [{"role": "user", "content": "What is the capital of France?"}]
    fake_response = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "The capital of France is Paris."}, "finish_reason": "stop"}],
    }

    cache.set(model, q1_messages, fake_response)

    # Rephrased prompt
    q2_messages = [{"role": "user", "content": "What is the capital city of France?"}]
    hit_data, similarity, matched_prompt = cache.get(model, q2_messages)

    assert hit_data is not None
    assert similarity >= 0.70
    assert "Paris" in hit_data["choices"][0]["message"]["content"]
    assert matched_prompt == "What is the capital of France?"

    # Unrelated prompt must miss
    q3_messages = [{"role": "user", "content": "How is the weather in Tokyo?"}]
    miss_data, miss_sim, _ = cache.get(model, q3_messages)
    assert miss_data is None
    assert miss_sim < 0.70


def test_semantic_cache_model_isolation():
    cache = SemanticCache(default_ttl=60, threshold=0.70, max_entries=100)
    messages = [{"role": "user", "content": "How do I reverse a string in Python?"}]
    resp = {
        "id": "test",
        "choices": [{"message": {"content": "Use s[::-1]"}}],
    }

    cache.set("model-A", messages, resp)

    # Query same prompt for model-B must NOT hit
    hit_b, _, _ = cache.get("model-B", messages)
    assert hit_b is None

    # Query for model-A must hit
    hit_a, sim, _ = cache.get("model-A", messages)
    assert hit_a is not None
    assert sim >= 0.99


@pytest.mark.anyio
async def test_chat_service_exact_and_semantic_cache():
    from app.core.cache import prompt_cache
    from app.core.semantic_cache import semantic_cache

    prompt_cache.clear()
    semantic_cache.clear()

    model = "Qwen/Qwen2.5-Coder-7B-Instruct"
    req1 = ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="How to install the requests library in Python?")],
    )

    mock_vllm_resp = {
        "id": "cmpl-orig",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Run pip install requests"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }

    mock_client = AsyncMock()
    mock_client.chat_completion.return_value = mock_vllm_resp

    with patch("app.services.chat_service.get_client_for_model", return_value=mock_client):
        # 1. First execution: Miss from both caches -> queries vLLM
        resp1, cached1 = await ChatService.generate_completion(req1)
        assert cached1 is False
        assert getattr(resp1, "_cache_type", None) == "NONE"

        # 2. Exact same prompt: Hits Tier 2 Exact Prompt Cache
        resp2, cached2 = await ChatService.generate_completion(req1)
        assert cached2 is True
        assert getattr(resp2, "_cache_type", None) == "EXACT"

        # 3. Clear exact cache to simulate testing Tier 3 Semantic Cache
        prompt_cache.clear()

        # Rephrased prompt
        req_rephrased = ChatCompletionRequest(
            model=model,
            messages=[ChatMessage(role="user", content="How do I install requests in Python?")],
        )
        resp3, cached3 = await ChatService.generate_completion(req_rephrased)
        assert cached3 is True
        assert getattr(resp3, "_cache_type", None) == "SEMANTIC"
        assert getattr(resp3, "_similarity", 0.0) >= 0.70


def test_semantic_cache_agent_static_system_prompt_isolation():
    """Verify that a massive static agent system prompt does not cause unrelated queries to hit."""
    cache = SemanticCache(default_ttl=60, threshold=0.70, max_entries=100)
    model = "Qwen/Qwen3.8-27B"

    # Huge agent system prompt (simulating Cline / Roo Code / Cursor agent instructions)
    agent_system_prompt = (
        "You are Cline, an autonomous AI coding agent designed to run bash commands, edit files, "
        "and inspect project architectures. Follow all user requirements carefully. "
    ) * 100

    q1_messages = [
        {"role": "system", "content": agent_system_prompt},
        {"role": "user", "content": "Write a python function to add two numbers"},
    ]
    resp1 = {
        "id": "cmpl-math",
        "choices": [{"message": {"content": "def add(a, b): return a + b"}}],
    }
    cache.set(model, q1_messages, resp1)

    # 1. Unrelated query with the EXACT SAME huge system prompt must MISS!
    q2_messages = [
        {"role": "system", "content": agent_system_prompt},
        {"role": "user", "content": "How do I configure a Postgres connection pool in docker?"},
    ]
    hit2, sim2, _ = cache.get(model, q2_messages)
    assert hit2 is None, "Unrelated user query must NOT hit semantic cache despite identical agent system prompt"
    assert sim2 < 0.70

    # 2. Semantically equivalent query with the same system prompt must HIT!
    q3_messages = [
        {"role": "system", "content": agent_system_prompt},
        {"role": "user", "content": "Please write a python function to add two numbers"},
    ]
    hit3, sim3, _ = cache.get(model, q3_messages)
    assert hit3 is not None
    assert sim3 >= 0.70
    assert "def add(a, b)" in hit3["choices"][0]["message"]["content"]


def test_semantic_cache_bypasses_tool_calling_agents():
    """Verify that semantic caching is completely bypassed when tools are present."""
    cache = SemanticCache(default_ttl=60, threshold=0.70, max_entries=100)
    model = "Qwen/Qwen3.8-27B"
    tools = [{"type": "function", "function": {"name": "execute_command"}}]

    messages = [{"role": "user", "content": "list directory contents"}]
    resp = {"id": "cmpl-tool", "choices": [{"message": {"content": "ls -la"}}]}

    # set() must ignore tool-calling requests
    cache.set(model, messages, resp, tools=tools)

    # get() must always return None when tools are present
    hit, sim, _ = cache.get(model, messages, tools=tools)
    assert hit is None
    assert sim == 0.0


def test_vllm_prefix_cache_hit_rate_clamped_and_scientific():
    """Verify prefix cache hit rate is strictly clamped and parses scientific notation correctly."""
    from app.services.vllm_client import VLLMClient

    client = VLLMClient(base_url="http://127.0.0.1:8005")

    # 1. Prometheus scientific notation (0.6986 -> 69.9%)
    metrics_sci = """
vllm:gpu_prefix_cache_hit_rate{model_name="test"} 6.98615299e-01
    """
    parsed_sci = client._parse_prometheus_metrics(metrics_sci)
    assert parsed_sci["prefix_cache_hit_rate"] == 69.9

    # 2. Crazy unnormalized numbers (e.g. 69861529.9) are strictly clamped to 100.0% max
    metrics_crazy = """
vllm:prefix_cache_hits_total 698615299
vllm:prefix_cache_queries_total 10
    """
    parsed_crazy = client._parse_prometheus_metrics(metrics_crazy)
    assert parsed_crazy["prefix_cache_hit_rate"] <= 100.0

