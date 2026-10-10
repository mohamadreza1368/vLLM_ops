import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from app.config import settings
from app.db.migrations import init_db
from app.db.repositories.models import ModelRepository
from app.schemas.openai import ChatCompletionRequest
from app.services.chat_service import ChatService
from app.services.model_service import ModelService
from app.services.vllm_client import (
    get_client_for_model,
    get_vllm_client,
)


class TestMultiModelRouting(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)

    def tearDown(self):
        try:
            os.remove(self.db_path)
        except OSError:
            pass

    def test_routing_by_model_name(self):
        """Verify get_client_for_model directs requests to the primary vLLM backend."""
        # 1. Primary Qwen model targets primary Qwen URL
        qwen_model = "Qwen/Qwen3.8-27B-FP8"
        client_q = get_client_for_model(qwen_model)
        self.assertEqual(client_q.base_url, settings.vllm_base_url)

        # 2. Any alias or specific model targets primary Qwen URL
        client_custom = get_client_for_model("custom-model")
        self.assertEqual(client_custom.base_url, settings.vllm_base_url)

        # 3. None / default targets primary Qwen URL
        client_default = get_client_for_model(None)
        self.assertEqual(client_default.base_url, settings.vllm_base_url)

    @patch.object(ModelService, "_last_sync_time", 0.0)
    def test_sync_models_registers_backend(self):
        """Verify ModelService.sync_from_vllm queries backend and saves models."""
        mock_qwen_models = [{"id": "Qwen/Qwen3.8-27B-FP8"}]

        qwen_client = get_vllm_client()

        with patch.object(qwen_client, "list_models", AsyncMock(return_value=mock_qwen_models)):
            import asyncio
            model_names = asyncio.run(ModelService.sync_from_vllm(force=True, db_path=self.db_path))

            self.assertIn("Qwen/Qwen3.8-27B-FP8", model_names)

    def test_chat_service_dispatches_to_appropriate_model_backend(self):
        """Verify ChatService dispatches to vLLM client."""
        qwen_client = get_vllm_client()

        mock_resp = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen3.8-27B-FP8",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Qwen response OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

        with patch.object(qwen_client, "chat_completion", AsyncMock(return_value=mock_resp)) as mock_q_chat:
            import asyncio
            req = ChatCompletionRequest(
                model="Qwen/Qwen3.8-27B-FP8",
                messages=[{"role": "user", "content": "Hello"}],
            )
            resp, cached = asyncio.run(ChatService.generate_completion(req))

            self.assertEqual(resp.choices[0].message.content, "Qwen response OK")
            mock_q_chat.assert_called_once()


if __name__ == "__main__":
    unittest.main()
