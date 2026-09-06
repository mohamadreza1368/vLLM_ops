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

    def test_reasoning_formatting_non_streaming(self):
        raw_vllm_text = 'Need produce python code for image reading.\n</think>\n\nHere is the code:\n```python\nimport PIL\n```'
        mock_vllm_result = {
            "id": "chatcmpl-think-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen3.8-27B",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": raw_vllm_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        async def run_test():
            with patch("app.services.chat_service.get_vllm_client") as mock_get_client:
                mock_client = MagicMock()
                mock_client.chat_completion = AsyncMock(return_value=mock_vllm_result)
                mock_get_client.return_value = mock_client

                req = ChatCompletionRequest(
                    model="Qwen/Qwen3.8-27B",
                    messages=[{"role": "user", "content": "write code"}],
                )

                resp, _ = await ChatService.generate_completion(req)
                self.assertEqual(resp.choices[0].message.reasoning_content, "Need produce python code for image reading.")
                # Verify both <think> and </think> are present in content
                self.assertIn("<think>", resp.choices[0].message.content)
                self.assertIn("</think>", resp.choices[0].message.content)
                self.assertEqual(
                    resp.choices[0].message.content,
                    "<think>\nNeed produce python code for image reading.\n</think>\n\nHere is the code:\n```python\nimport PIL\n```",
                )

        asyncio.run(run_test())

    def test_qwen_streaming_without_initial_think_tag(self):
        # Qwen models typically stream without <think> at the start and only emit </think> at the end
        async def fake_qwen_stream():
            yield "data: " + json.dumps({
                "id": "chatcmpl-qwen-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen3.8-27B",
                "choices": [{"index": 0, "delta": {"content": "the user wants to read an image file."}, "finish_reason": None}],
            })
            yield "data: " + json.dumps({
                "id": "chatcmpl-qwen-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen3.8-27B",
                "choices": [{"index": 0, "delta": {"content": "\n</think>\n\nHere is the python code:"}, "finish_reason": "stop"}],
            })
            yield "data: [DONE]"

        async def run_test():
            with patch("app.services.chat_service.get_vllm_client") as mock_get_client:
                mock_client = MagicMock()
                mock_client.chat_completion_stream = MagicMock(side_effect=lambda payload: fake_qwen_stream())
                mock_get_client.return_value = mock_client

                req = ChatCompletionRequest(
                    model="Qwen/Qwen3.8-27B",
                    messages=[{"role": "user", "content": "write code"}],
                    stream=True,
                )

                chunks = []
                async for chunk in ChatService.generate_stream(req):
                    chunks.append(chunk)

                parsed_chunks = [json.loads(c[6:].strip()) for c in chunks if c.startswith("data: ") and c.strip() != "data: [DONE]"]
                # Chunk 1 must be prepended with <think>\n and have reasoning_content populated
                self.assertEqual(parsed_chunks[0]["choices"][0]["delta"]["content"], "<think>\nthe user wants to read an image file.")
                self.assertEqual(parsed_chunks[0]["choices"][0]["delta"]["reasoning_content"], "the user wants to read an image file.")
                # Chunk 2 contains </think>
                self.assertIn("</think>", parsed_chunks[1]["choices"][0]["delta"]["content"])

        asyncio.run(run_test())

    def test_qwen_native_reasoning_stream(self):
        """Test vLLM native reasoning parser where chunks have delta.reasoning."""
        async def fake_native_stream():
            yield "data: " + json.dumps({
                "id": "chatcmpl-native-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen3.8-27B",
                "choices": [{"index": 0, "delta": {"reasoning": "Thinking about primes..."}, "finish_reason": None}],
            })
            yield "data: " + json.dumps({
                "id": "chatcmpl-native-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen3.8-27B",
                "choices": [{"index": 0, "delta": {"reasoning": " Found 101, 103."}, "finish_reason": None}],
            })
            yield "data: " + json.dumps({
                "id": "chatcmpl-native-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "Qwen/Qwen3.8-27B",
                "choices": [{"index": 0, "delta": {"content": "The primes are 101 and 103."}, "finish_reason": "stop"}],
            })
            yield "data: [DONE]"

        async def run_test():
            with patch("app.services.chat_service.get_vllm_client") as mock_get_client:
                mock_client = MagicMock()
                mock_client.chat_completion_stream = MagicMock(side_effect=lambda payload: fake_native_stream())
                mock_get_client.return_value = mock_client

                req = ChatCompletionRequest(
                    model="Qwen/Qwen3.8-27B",
                    messages=[{"role": "user", "content": "primes"}],
                    stream=True,
                )

                chunks = []
                async for chunk in ChatService.generate_stream(req):
                    chunks.append(chunk)

                parsed = [json.loads(c[6:].strip()) for c in chunks if c.startswith("data: ") and c.strip() != "data: [DONE]"]
                # Chunk 0 has delta.reasoning_content populated and content wrapped with <think>
                self.assertEqual(parsed[0]["choices"][0]["delta"]["reasoning_content"], "Thinking about primes...")
                self.assertEqual(parsed[0]["choices"][0]["delta"]["content"], "<think>\nThinking about primes...")
                # Chunk 1 has delta.reasoning_content populated and content streamed
                self.assertEqual(parsed[1]["choices"][0]["delta"]["reasoning_content"], " Found 101, 103.")
                self.assertEqual(parsed[1]["choices"][0]["delta"]["content"], " Found 101, 103.")
                # Chunk 2 transitions to content and closes </think>
                self.assertIn("</think>", parsed[2]["choices"][0]["delta"]["content"])
                self.assertIn("The primes are 101 and 103.", parsed[2]["choices"][0]["delta"]["content"])

        asyncio.run(run_test())

    def test_qwen_native_reasoning_completion(self):
        """Test vLLM native reasoning non-stream completion where message has reasoning."""
        mock_result = {
            "id": "chatcmpl-native-comp",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "Qwen/Qwen3.8-27B",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning": "I need to calculate 2+2.",
                        "content": "4",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        async def run_test():
            with patch("app.services.chat_service.get_vllm_client") as mock_get_client:
                mock_client = MagicMock()
                mock_client.chat_completion = AsyncMock(return_value=mock_result)
                mock_get_client.return_value = mock_client

                req = ChatCompletionRequest(
                    model="Qwen/Qwen3.8-27B",
                    messages=[{"role": "user", "content": "2+2"}],
                )

                resp, _ = await ChatService.generate_completion(req)
                choice = resp.choices[0]
                self.assertEqual(choice.message.reasoning_content, "I need to calculate 2+2.")
                self.assertEqual(choice.message.content, "<think>\nI need to calculate 2+2.\n</think>\n\n4")

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()

