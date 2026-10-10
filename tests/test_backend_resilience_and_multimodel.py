import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from starlette.testclient import TestClient

from app.config import settings
from app.db.migrations import init_db
from app.main import app
from app.services.vllm_client import (
    VLLMClient,
    get_all_backends_status,
    get_client_for_model,
    get_gemma_client,
    get_vllm_client,
    reset_backends_status_cache,
)


class TestBackendResilienceAndMultiModel(unittest.TestCase):
    def setUp(self):
        reset_backends_status_cache()
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        self.env_patcher = patch.dict(os.environ, {"DATABASE_PATH": self.db_path, "ENABLE_GEMMA": "true"})
        self.env_patcher.start()
        init_db(self.db_path)
        self.client = TestClient(app)

    def tearDown(self):
        reset_backends_status_cache()
        self.env_patcher.stop()
        try:
            os.remove(self.db_path)
        except OSError:
            pass

    def test_vllm_client_reset_client(self):
        """Verify reset_client resets client instance and closes connections without crashing."""
        client = VLLMClient(base_url="http://127.0.0.1:8005")
        http_client = client._get_client()
        self.assertIsNotNone(http_client)
        self.assertFalse(http_client.is_closed)

        # Call reset_client
        client.reset_client()
        self.assertIsNone(client._client)

        # Re-fetching creates a fresh client
        new_http_client = client._get_client()
        self.assertIsNotNone(new_http_client)
        self.assertNotEqual(http_client, new_http_client)

    def test_get_all_backends_status_healthy_and_loading(self):
        """Verify get_all_backends_status queries both Qwen and Gemma and correctly labels status."""
        qwen = get_vllm_client()
        gemma = get_gemma_client()

        with patch.object(qwen, "get_health_status", AsyncMock(return_value="healthy")), \
             patch.object(qwen, "get_metrics", AsyncMock(return_value={"gpu_cache_usage_percent": 35.5, "avg_generation_throughput_tok_s": 42.0, "num_requests_running": 1})), \
             patch.object(gemma, "get_health_status", AsyncMock(return_value="loading")), \
             patch.object(gemma, "get_metrics", AsyncMock(return_value={"gpu_cache_usage_percent": 10.0, "avg_generation_throughput_tok_s": 0.0, "num_requests_running": 0})):

            backends = asyncio.run(get_all_backends_status())

            self.assertEqual(len(backends), 2)

            # Qwen backend checks
            b_qwen = backends[0]
            self.assertEqual(b_qwen["short_name"], "Qwen 3.8-27B")
            self.assertEqual(b_qwen["status"], "healthy")
            self.assertEqual(b_qwen["status_fa"], "آنلاین و آماده")
            self.assertTrue(b_qwen["is_online"])
            self.assertEqual(b_qwen["metrics"]["gpu_cache_usage_percent"], 35.5)

            # Gemma backend checks
            b_gemma = backends[1]
            self.assertEqual(b_gemma["short_name"], "Gemma 4-12B")
            self.assertEqual(b_gemma["status"], "loading")
            self.assertEqual(b_gemma["status_fa"], "در حال بارگذاری")
            self.assertFalse(b_gemma["is_online"])

    def test_backends_status_when_gemma_disabled(self):
        """Verify that when ENABLE_GEMMA is false, only Qwen is probed and returned in backends."""
        with patch.dict(os.environ, {"ENABLE_GEMMA": "false"}):
            qwen = get_vllm_client()
            with patch.object(qwen, "get_health_status", AsyncMock(return_value="healthy")), \
                 patch.object(qwen, "get_metrics", AsyncMock(return_value={})):
                backends = asyncio.run(get_all_backends_status(force=True))
                self.assertEqual(len(backends), 1)
                self.assertEqual(backends[0]["short_name"], "Qwen 3.8-27B")

    def test_public_models_status_endpoint(self):
        """Verify public API endpoint /api/public/models-status returns list of backends."""
        response = self.client.get("/api/public/models-status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("backends", data)
        self.assertIsInstance(data["backends"], list)
        self.assertEqual(len(data["backends"]), 2)
        names = [b["short_name"] for b in data["backends"]]
        self.assertIn("Qwen 3.8-27B", names)
        self.assertIn("Gemma 4-12B", names)

    def test_user_dashboard_page_renders_with_backends(self):
        """Verify /dashboard HTML contains model selector, dropdown, and token notification popup elements."""
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("userModelSelector", html)
        self.assertIn("userModelShortTitle", html)
        self.assertIn("مدل‌های فعال سرور", html)
        self.assertIn("notificationSection", html)
        self.assertIn("tokenNotificationModal", html)
        self.assertIn("شما تا الان 85 درصد توکن های روزانه را مصرف کردید", html)
        self.assertIn("تمام توکن ها رو مصرف کردید", html)

    def test_admin_live_stats_includes_backends(self):
        """Verify admin /admin/api/live-stats endpoint provides backends telemetry."""
        from app.api.deps import admin_required
        app.dependency_overrides[admin_required] = lambda: None
        try:
            response = self.client.get("/admin/api/live-stats")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("backends", data)
            self.assertEqual(len(data["backends"]), 2)
            self.assertIn("vllm_healthy", data)
        finally:
            app.dependency_overrides.pop(admin_required, None)

    def test_try_adjust_max_tokens_for_context_overflow(self):
        """Verify _try_adjust_max_tokens_for_context_overflow accurately extracts and calculates available tokens."""
        err_msg = (
            '{"error":{"message":"This model\'s maximum context length is 65536 tokens. '
            'However, you requested 16384 output tokens and your prompt contains at least 49153 input tokens, '
            'for a total of at least 65537 tokens. Please reduce the length of the input prompt or the number '
            'of requested output tokens. (parameter=input_tokens, value=49153)","type":"BadRequestError"}}'
        )
        payload = {"max_tokens": 16384}
        adjusted = VLLMClient._try_adjust_max_tokens_for_context_overflow(err_msg, payload)
        self.assertIsNotNone(adjusted)
        # 65536 - 49153 - 4 = 16379
        self.assertEqual(adjusted, 16379)

        # Test prompt larger than model context window
        overflow_err = (
            '{"error":{"message":"This model\'s maximum context length is 65536 tokens. '
            'However, you requested 1000 output tokens and your prompt contains at least 65540 input tokens, '
            'for a total of at least 66540 tokens."}}'
        )
        self.assertIsNone(VLLMClient._try_adjust_max_tokens_for_context_overflow(overflow_err, payload))

    def test_chat_completion_auto_clamps_and_retries(self):
        """Verify chat_completion intercepts vLLM 400 context overflow, clamps max_tokens and succeeds."""
        client = VLLMClient(base_url="http://127.0.0.1:8005")
        
        err_msg = (
            '{"error":{"message":"This model\'s maximum context length is 65536 tokens. '
            'However, you requested 16384 output tokens and your prompt contains at least 49153 input tokens, '
            'for a total of at least 65537 tokens."}}'
        )

        mock_http = AsyncMock()
        # First call returns 400 error response, second call returns 200 success
        mock_resp_400 = httpx.Response(
            status_code=400,
            text=err_msg,
            request=httpx.Request("POST", "http://127.0.0.1:8005/v1/chat/completions"),
        )
        mock_resp_200 = httpx.Response(
            status_code=200,
            json={"id": "chat-123", "choices": [{"message": {"content": "Hello!"}}]},
            request=httpx.Request("POST", "http://127.0.0.1:8005/v1/chat/completions"),
        )
        mock_http.post = AsyncMock(side_effect=[mock_resp_400, mock_resp_200])

        with patch.object(client, "_get_client", return_value=mock_http):
            payload = {"model": "Qwen", "max_tokens": 16384, "messages": [{"role": "user", "content": "hi"}]}
            result = asyncio.run(client.chat_completion(payload))
            self.assertEqual(result["id"], "chat-123")
            self.assertEqual(payload["max_tokens"], 16379)
            self.assertEqual(mock_http.post.call_count, 2)

