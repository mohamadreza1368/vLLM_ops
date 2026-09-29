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
    get_gemma_client,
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
        """Verify get_client_for_model directs requests to the correct backend port."""
        # 1. Gemma model targets Gemma URL
        gemma_model = "RedHatAI/gemma-4-12B-it-NVFP4"
        client_g = get_client_for_model(gemma_model)
        self.assertEqual(client_g.base_url, settings.vllm_gemma_url)

        # 2. Gemma alias targets Gemma URL
        client_g_alias = get_client_for_model("gemma4")
        self.assertEqual(client_g_alias.base_url, settings.vllm_gemma_url)

        # 3. Qwen model targets primary Qwen URL
        qwen_model = "Qwen/Qwen3.8-27B-FP8"
        client_q = get_client_for_model(qwen_model)
        self.assertEqual(client_q.base_url, settings.vllm_base_url)

        # 4. None / default targets primary Qwen URL
        client_default = get_client_for_model(None)
        self.assertEqual(client_default.base_url, settings.vllm_base_url)

    @patch.object(ModelService, "_last_sync_time", 0.0)
    def test_sync_models_registers_both_backends(self):
        """Verify ModelService.sync_from_vllm queries both backends and saves both models."""
        mock_qwen_models = [{"id": "Qwen/Qwen3.8-27B-FP8"}]
        mock_gemma_models = [{"id": "RedHatAI/gemma-4-12B-it-NVFP4"}]

        qwen_client = get_vllm_client()
        gemma_client = get_gemma_client()

        with patch.object(qwen_client, "list_models", AsyncMock(return_value=mock_qwen_models)), \
             patch.object(gemma_client, "list_models", AsyncMock(return_value=mock_gemma_models)):

            import asyncio
            model_names = asyncio.run(ModelService.sync_from_vllm(force=True, db_path=self.db_path))

            self.assertIn("Qwen/Qwen3.8-27B-FP8", model_names)
            self.assertIn("RedHatAI/gemma-4-12B-it-NVFP4", model_names)

    def test_chat_service_dispatches_to_appropriate_model_backend(self):
        """Verify ChatService dispatches to Gemma client when model is gemma."""
        gemma_client = get_gemma_client()
        qwen_client = get_vllm_client()

        mock_resp = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "RedHatAI/gemma-4-12B-it-NVFP4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Gemma tool call OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

        with patch.object(gemma_client, "chat_completion", AsyncMock(return_value=mock_resp)) as mock_g_chat, \
             patch.object(qwen_client, "chat_completion", AsyncMock()) as mock_q_chat:

            import asyncio
            req = ChatCompletionRequest(
                model="RedHatAI/gemma-4-12B-it-NVFP4",
                messages=[{"role": "user", "content": "Call tool"}],
            )
            resp, cached = asyncio.run(ChatService.generate_completion(req))

            self.assertEqual(resp.choices[0].message.content, "Gemma tool call OK")
            mock_g_chat.assert_called_once()
            mock_q_chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
