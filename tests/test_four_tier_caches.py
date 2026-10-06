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

    q1_messages = [{"role": "user", "content": "پایتخت ایران کجاست؟"}]
    fake_response = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "پایتخت ایران تهران است."}, "finish_reason": "stop"}],
    }

    cache.set(model, q1_messages, fake_response)

    # Rephrased prompt
    q2_messages = [{"role": "user", "content": "پایتخت کشور ایران چیست؟"}]
    hit_data, similarity, matched_prompt = cache.get(model, q2_messages)

    assert hit_data is not None
    assert similarity >= 0.70
    assert "تهران" in hit_data["choices"][0]["message"]["content"]
    assert matched_prompt == "پایتخت ایران کجاست؟"

    # Unrelated prompt must miss
    q3_messages = [{"role": "user", "content": "آب و هوای شهر تبریز چطور است؟"}]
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
        messages=[ChatMessage(role="user", content="روش نصب کتابخانه requests در پایتون چیست؟")],
    )

    mock_vllm_resp = {
        "id": "cmpl-orig",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "با دستور pip install requests"}, "finish_reason": "stop"}],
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
            messages=[ChatMessage(role="user", content="نحوه نصب requests در پایتون چگونه است؟")],
        )
        resp3, cached3 = await ChatService.generate_completion(req_rephrased)
        assert cached3 is True
        assert getattr(resp3, "_cache_type", None) == "SEMANTIC"
        assert getattr(resp3, "_similarity", 0.0) >= 0.70
