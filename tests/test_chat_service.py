import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.schemas.openai import ChatCompletionRequest
from app.services.chat_service import ChatService


class TestChatService(unittest.TestCase):
    def test_non_streaming_completion(self):
        mock_vllm_result = {
            "id": "chatcmpl-12345",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello from vLLM!",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

        async def run_test():
            with patch("app.services.chat_service.get_vllm_client") as mock_get_client:
                mock_client = MagicMock()
                mock_client.chat_completion = AsyncMock(return_value=mock_vllm_result)
                mock_get_client.return_value = mock_client

                req = ChatCompletionRequest(
                    model="Qwen/Qwen2.5-Coder-7B-Instruct",
                    messages=[{"role": "user", "content": "Hi"}],
                )

                resp, is_cached = await ChatService.generate_completion(req)
                self.assertFalse(is_cached)
                self.assertEqual(resp.id, "chatcmpl-12345")
                self.assertEqual(resp.choices[0].message.content, "Hello from vLLM!")
                self.assertEqual(resp.usage.total_tokens, 15)

        asyncio.run(run_test())

    def test_streaming_completion(self):
        async def fake_stream_generator():
            yield "data: " + json.dumps({
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
            })
            yield "data: " + json.dumps({
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "choices": [{"index": 0, "delta": {"content": "World!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            })
            yield "data: [DONE]"

        callback_data = {}

        def mock_callback(total: int, prompt: int, completion: int):
            callback_data["total"] = total
            callback_data["prompt"] = prompt
            callback_data["completion"] = completion

        async def run_test():
            with patch("app.services.chat_service.get_vllm_client") as mock_get_client:
                mock_client = MagicMock()
                mock_client.chat_completion_stream = MagicMock(side_effect=lambda payload: fake_stream_generator())
                mock_get_client.return_value = mock_client

                req = ChatCompletionRequest(
                    model="Qwen/Qwen2.5-Coder-7B-Instruct",
                    messages=[{"role": "user", "content": "Hi"}],
                    stream=True,
                )

                chunks = []
                async for chunk in ChatService.generate_stream(req, on_complete=mock_callback):
                    chunks.append(chunk)

                self.assertGreaterEqual(len(chunks), 2)
                self.assertEqual(callback_data.get("total"), 7)
                self.assertEqual(callback_data.get("prompt"), 5)
                self.assertEqual(callback_data.get("completion"), 2)

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
