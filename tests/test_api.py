import os
os.environ["WAIT_FOR_VLLM_READY"] = "false"
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.main import create_app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)

        self.sync_patcher = patch("app.services.model_service.ModelService.sync_from_vllm", AsyncMock(return_value=[]))
        self.sync_patcher.start()

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path, "WAIT_FOR_VLLM_READY": "false"}):
            self.app = create_app()
            self.client = TestClient(self.app)

    def tearDown(self):
        self.sync_patcher.stop()
        try:
            os.remove(self.db_path)
        except Exception:
            pass

    def test_health_endpoint(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.services.vllm_client.VLLMClient.check_health", AsyncMock(return_value=True)):
            response = self.client.get("/health")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["status"], "healthy")
            self.assertEqual(data["gateway"], "online")

    def test_liveness_endpoint(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            response = self.client.get("/health/live")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["status"], "alive")
            self.assertEqual(data["gateway"], "online")

    def test_degraded_health_when_vllm_offline(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.services.vllm_client.VLLMClient.check_health", AsyncMock(return_value=False)):
            response = self.client.get("/health")
            self.assertEqual(response.status_code, 503)
            data = response.json()
            self.assertEqual(data["status"], "degraded")
            self.assertEqual(data["vllm_backend"], "unreachable")


    def test_unauthorized_chat(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            response = self.client.post("/v1/chat/completions", json={"model": "Qwen", "messages": []})
            self.assertEqual(response.status_code, 401)
            data = response.json()
            self.assertIn("error", data)

    def test_truncated_key_prefix_rejection(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            headers = {"Authorization": "Bearer sk-vllm-a1b2c3..."}
            response = self.client.post("/v1/chat/completions", headers=headers, json={"model": "Qwen", "messages": []})
            self.assertEqual(response.status_code, 401)
            err = response.json()["error"]["message"]
            self.assertIn("truncated key prefix", err)

    def test_inactive_key_rejection(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            raw_key, rec = ApiKeyRepository.create("InactiveUser", db_path=self.db_path)
            ApiKeyRepository.update_status(rec["id"], False, db_path=self.db_path)
            headers = {"Authorization": f"Bearer {raw_key}"}
            response = self.client.post("/v1/chat/completions", headers=headers, json={"model": "Qwen", "messages": []})
            self.assertEqual(response.status_code, 401)
            err = response.json()["error"]["message"]
            self.assertIn("disabled/inactive", err)

    def test_authorized_chat_completion(self):
        raw_key, rec = ApiKeyRepository.create("TestUser", db_path=self.db_path)

        mock_vllm_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Test OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.services.vllm_client.VLLMClient.chat_completion", AsyncMock(return_value=mock_vllm_response)):

            headers = {"Authorization": f"Bearer {raw_key}"}
            payload = {
                "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "messages": [{"role": "user", "content": "Hello"}],
            }
            response = self.client.post("/v1/chat/completions", headers=headers, json=payload)
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["choices"][0]["message"]["content"], "Test OK")
            self.assertEqual(response.headers.get("x-cache"), "MISS")

    def test_zcoder_multipart_content_and_null_fields(self):
        raw_key, rec = ApiKeyRepository.create("ZCoderUser", db_path=self.db_path)

        mock_vllm_response = {
            "id": "chatcmpl-zcoder",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen3.8-27B",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ZCoder Response OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 10, "total_tokens": 160},
        }

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.services.vllm_client.VLLMClient.chat_completion", AsyncMock(return_value=mock_vllm_response)) as mock_chat:

            headers = {"Authorization": f"Bearer {raw_key}"}
            payload = {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [
                    {
                        "role": "system",
                        "content": "System instructions",
                        "name": None,
                        "tool_calls": None,
                        "tool_call_id": None,
                        "reasoning_content": None,
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hi"},
                            {"type": "text", "text": "<system-reminder>...</system-reminder>"},
                        ],
                        "name": None,
                        "tool_calls": None,
                        "tool_call_id": None,
                        "reasoning_content": None,
                    },
                    {
                        "role": "assistant",
                        "content": "Hello!",
                        "name": None,
                        "tool_calls": None,
                        "tool_call_id": None,
                        "reasoning_content": None,
                    },
                ],
            }
            response = self.client.post("/v1/chat/completions", headers=headers, json=payload)
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["choices"][0]["message"]["content"], "ZCoder Response OK")

            # Verify that messages were normalized into clean strings without null fields before hitting vLLM
            forwarded_payload = mock_chat.call_args[0][0]
            forwarded_messages = forwarded_payload["messages"]
            self.assertIsInstance(forwarded_messages[1]["content"], str)
            self.assertIn("hi\n<system-reminder>", forwarded_messages[1]["content"])
            self.assertNotIn("tool_calls", forwarded_messages[1])
            self.assertNotIn("name", forwarded_messages[1])

    def test_max_tokens_clamping(self):
        raw_key, rec = ApiKeyRepository.create("ClampUser", db_path=self.db_path)

        mock_vllm_response = {
            "id": "chatcmpl-clamp",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen3.8-27B",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Clamped OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path, "MAX_OUTPUT_TOKENS": "16384"}), \
             patch("app.services.vllm_client.VLLMClient.chat_completion", AsyncMock(return_value=mock_vllm_response)) as mock_chat:

            headers = {"Authorization": f"Bearer {raw_key}"}
            payload = {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 249775,  # Exaggerated output tokens requested by agent
            }
            response = self.client.post("/v1/chat/completions", headers=headers, json=payload)
            self.assertEqual(response.status_code, 200)

            # Check that max_tokens was clamped to 16384 before forwarding to vLLM
            forwarded_payload = mock_chat.call_args[0][0]
            self.assertEqual(forwarded_payload["max_tokens"], 16384)

    def test_admin_reset_and_toggle_endpoints(self):
        from app.api.deps import admin_required
        raw_key, rec = ApiKeyRepository.create("ResetUser", db_path=self.db_path)
        key_id = rec["id"]
        ApiKeyRepository.record_usage(key_id, tokens_spent=500, db_path=self.db_path)

        self.app.dependency_overrides[admin_required] = lambda: None
        try:
            with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
                 patch("app.api.admin.keys.verify_csrf_token_form", AsyncMock(return_value=None)):

                # 1. Reset daily
                res_daily = self.client.post(f"/admin/keys/{key_id}/reset-daily", follow_redirects=False)
                self.assertEqual(res_daily.status_code, 303)

                # 2. Reset total
                res_total = self.client.post(f"/admin/keys/{key_id}/reset-total", follow_redirects=False)
                self.assertEqual(res_total.status_code, 303)

                # 3. Toggle logging
                res_toggle = self.client.post(f"/admin/keys/{key_id}/toggle-logging", follow_redirects=False)
                self.assertEqual(res_toggle.status_code, 303)
        finally:
            self.app.dependency_overrides.pop(admin_required, None)

    def test_reasoning_effort_normalization_for_qwen(self):
        """Verify OpenAI reasoning_effort 'high' is mapped to 'xhigh' to satisfy Qwen Jinja chat template."""
        from app.services.message_normalizer import normalize_reasoning_effort, prepare_payload
        from app.schemas.openai import ChatCompletionRequest

        # Direct function test
        self.assertEqual(normalize_reasoning_effort("high"), "xhigh")
        self.assertEqual(normalize_reasoning_effort("x-high"), "xhigh")
        self.assertEqual(normalize_reasoning_effort("MAX"), "xhigh")
        self.assertEqual(normalize_reasoning_effort("medium"), "medium")
        self.assertEqual(normalize_reasoning_effort("low"), "low")
        self.assertIsNone(normalize_reasoning_effort("none"))
        self.assertIsNone(normalize_reasoning_effort(None))

        # Payload preparation test
        req = ChatCompletionRequest(
            model="Qwen/Qwen3.8-27B",
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort="high",
            chat_template_kwargs={"reasoning_effort": "high"},
        )
        p = prepare_payload(req)
        self.assertEqual(p["reasoning_effort"], "xhigh")
        self.assertEqual(p["chat_template_kwargs"]["reasoning_effort"], "xhigh")

        # Live endpoint test through client
        raw_key, rec = ApiKeyRepository.create("ReasoningTester", db_path=self.db_path)
        mock_vllm_response = {
            "id": "chatcmpl-reasoning",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen3.8-27B",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Reasoning OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.services.vllm_client.VLLMClient.chat_completion", AsyncMock(return_value=mock_vllm_response)) as mock_chat:

            headers = {"Authorization": f"Bearer {raw_key}"}
            payload = {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": "solve this math problem"}],
                "reasoning_effort": "high",
            }
            response = self.client.post("/v1/chat/completions", headers=headers, json=payload)
            self.assertEqual(response.status_code, 200)

            # Ensure 'high' was normalized to 'xhigh' before calling vLLM
            forwarded_payload = mock_chat.call_args[0][0]
            self.assertEqual(forwarded_payload.get("reasoning_effort"), "xhigh")


if __name__ == "__main__":
    unittest.main()

