import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from starlette.testclient import TestClient

from app.config import settings
from app.db.migrations import init_db
from app.main import app
from app.services.vllm_client import (
    VLLMClient,
    get_all_backends_status,
    get_client_for_model,
    get_vllm_client,
    reset_backends_status_cache,
    wait_for_vllm_ready,
)


class TestBackendResilienceAndMultiModel(unittest.TestCase):
    def setUp(self):
        reset_backends_status_cache()
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        self.env_patcher = patch.dict(os.environ, {"DATABASE_PATH": self.db_path})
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

    def test_get_all_backends_status(self):
        """Verify get_all_backends_status queries Qwen and correctly labels status."""
        qwen = get_vllm_client()

        with patch.object(qwen, "get_health_status", AsyncMock(return_value="healthy")), \
             patch.object(qwen, "get_metrics", AsyncMock(return_value={"gpu_cache_usage_percent": 35.5, "avg_generation_throughput_tok_s": 42.0, "num_requests_running": 1})):

            backends = asyncio.run(get_all_backends_status(force=True))

            self.assertEqual(len(backends), 1)

            # Qwen backend checks
            b_qwen = backends[0]
            self.assertEqual(b_qwen["short_name"], "Qwen3.5-2B")
            self.assertEqual(b_qwen["status"], "healthy")
            self.assertEqual(b_qwen["status_fa"], "Online & Ready")
            self.assertTrue(b_qwen["is_online"])
            self.assertEqual(b_qwen["metrics"]["gpu_cache_usage_percent"], 35.5)

    def test_public_models_status_endpoint(self):
        """Verify public API endpoint /api/public/models-status returns list of backends."""
        response = self.client.get("/api/public/models-status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("backends", data)
        self.assertIsInstance(data["backends"], list)
        self.assertEqual(len(data["backends"]), 1)
        names = [b["short_name"] for b in data["backends"]]
        self.assertIn("Qwen3.5-2B", names)

    def test_user_dashboard_page_renders_with_backends(self):
        """Verify /dashboard HTML contains model selector, dropdown, and token notification popup elements."""
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("userModelSelector", html)
        self.assertIn("userModelShortTitle", html)
        self.assertIn("Active Server Models", html)
        self.assertIn("notificationSection", html)
        self.assertIn("tokenNotificationModal", html)
        self.assertIn("You have used 85% of your daily token quota", html)
        self.assertIn("You have exhausted all your daily tokens", html)

    def test_admin_live_stats_includes_backends(self):
        """Verify admin /admin/api/live-stats endpoint provides backends telemetry."""
        from app.api.deps import admin_required
        app.dependency_overrides[admin_required] = lambda: None
        try:
            response = self.client.get("/admin/api/live-stats")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("backends", data)
            self.assertEqual(len(data["backends"]), 1)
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

    def test_chat_completion_recovers_from_socket_disconnect(self):
        """Verify chat_completion resets client pool on RemoteProtocolError / socket disconnect and succeeds on retry."""
        client = VLLMClient(base_url="http://127.0.0.1:8005")

        mock_resp_200 = httpx.Response(
            status_code=200,
            json={"id": "chat-recovery-1", "choices": [{"message": {"content": "Recovered!"}}]},
            request=httpx.Request("POST", "http://127.0.0.1:8005/v1/chat/completions"),
        )

        mock_http = AsyncMock()
        mock_http.post = AsyncMock(side_effect=[
            httpx.RemoteProtocolError("Server disconnected without sending a response"),
            mock_resp_200,
        ])

        with patch.object(client, "_get_client", return_value=mock_http), \
             patch.object(client, "reset_client", wraps=client.reset_client) as spy_reset:
            payload = {"model": "Qwen", "messages": [{"role": "user", "content": "hi"}]}
            result = asyncio.run(client.chat_completion(payload))
            self.assertEqual(result["id"], "chat-recovery-1")
            self.assertEqual(mock_http.post.call_count, 2)
            spy_reset.assert_called()

    def test_chat_completion_stream_recovers_from_disconnect(self):
        """Verify chat_completion_stream resets client pool if socket drops before token yield and retries."""
        client = VLLMClient(base_url="http://127.0.0.1:8005")

        mock_stream_200 = AsyncMock()
        mock_stream_200.is_error = False
        mock_stream_200.status_code = 200
        mock_stream_200.raise_for_status = MagicMock()
        async def mock_lines():
            yield "data: {\"choices\": [{\"delta\": {\"content\": \"Hi\"}}]}"
        mock_stream_200.aiter_lines = mock_lines

        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_stream_200)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        # Call 1 raises RemoteProtocolError on client.stream, Call 2 returns context manager
        mock_client = AsyncMock()
        mock_client.stream = MagicMock(side_effect=[
            httpx.RemoteProtocolError("Connection reset"),
            mock_cm,
        ])

        with patch.object(client, "_get_client", return_value=mock_client), \
             patch.object(client, "reset_client", wraps=client.reset_client) as spy_reset:
            payload = {"model": "Qwen", "messages": [{"role": "user", "content": "hi"}]}
            async def collect_stream():
                collected = []
                async for line in client.chat_completion_stream(payload):
                    collected.append(line)
                return collected

            lines = asyncio.run(collect_stream())
            self.assertEqual(len(lines), 1)
            self.assertIn("Hi", lines[0])
            self.assertEqual(mock_client.stream.call_count, 2)
            spy_reset.assert_called()

    def test_wait_for_vllm_ready_success(self):
        """Verify wait_for_vllm_ready polls until backend returns healthy and returns True."""
        qwen = get_vllm_client()
        with patch.object(qwen, "get_health_status", AsyncMock(side_effect=["loading", "healthy"])) as mock_health:
            res = asyncio.run(wait_for_vllm_ready(timeout=2.0, check_interval=0.01))
            self.assertTrue(res)
            self.assertGreaterEqual(mock_health.call_count, 2)

    def test_wait_for_vllm_ready_timeout(self):
        """Verify wait_for_vllm_ready returns False when timeout expires before backend becomes healthy."""
        qwen = get_vllm_client()
        with patch.object(qwen, "get_health_status", AsyncMock(return_value="loading")):
            res = asyncio.run(wait_for_vllm_ready(timeout=0.05, check_interval=0.01))
            self.assertFalse(res)

    def test_settings_wait_for_vllm_flags(self):
        """Verify settings properties for wait_for_vllm_ready and wait_for_vllm_timeout."""
        with patch.dict(os.environ, {"WAIT_FOR_VLLM_READY": "true", "WAIT_FOR_VLLM_TIMEOUT": "450"}):
            self.assertTrue(settings.wait_for_vllm_ready)
            self.assertEqual(settings.wait_for_vllm_timeout, 450.0)

        with patch.dict(os.environ, {"WAIT_FOR_VLLM_READY": "false"}):
            self.assertFalse(settings.wait_for_vllm_ready)


