import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional

from ..config import settings
from ..core.cache import prompt_cache
from ..core.request_queue import request_queue
from ..schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from .vllm_client import get_vllm_client


class ChatService:
    """
    Coordinates chat completion requests, prompt caching, priority request queues,
    and streaming SSE communication with the vLLM backend.
    """

    @staticmethod
    def _prepare_payload(req: ChatCompletionRequest, stream: bool = False) -> Dict[str, Any]:
        """Convert ChatCompletionRequest Pydantic model into OpenAI-standard request dictionary."""
        payload = req.model_dump(exclude_none=True)
        payload["stream"] = stream
        if stream:
            # Instruct vLLM to output exact prompt and completion token counts computed by model tokenizer
            payload["stream_options"] = {"include_usage": True}
        if not payload.get("model"):
            payload["model"] = settings.default_model
        return payload

    @staticmethod
    def _extract_messages_dict(messages: List[Any]) -> List[Dict[str, Any]]:
        converted = []
        for msg in messages:
            if hasattr(msg, "model_dump"):
                converted.append(msg.model_dump(exclude_none=True))
            elif isinstance(msg, dict):
                converted.append(msg.copy())
        return converted

    @classmethod
    async def generate_completion(
        cls,
        req: ChatCompletionRequest,
        priority: int = 0,
    ) -> tuple[ChatCompletionResponse, bool]:
        """
        Execute non-streaming completion with prompt caching and priority queue.
        Returns: (ChatCompletionResponse, is_cached: bool)
        """
        model_name = req.model or settings.default_model
        messages_dict = cls._extract_messages_dict(req.messages)
        max_tokens = req.max_tokens or req.max_completion_tokens

        # 1. Check in-memory prompt cache
        if settings.enable_prompt_cache:
            cached_data = prompt_cache.get(
                model=model_name,
                messages=messages_dict,
                temperature=req.temperature,
                max_tokens=max_tokens,
                top_p=req.top_p,
                tools=req.tools,
            )
            if cached_data is not None:
                cached_data["id"] = f"chatcmpl-{uuid.uuid4().hex}"
                cached_data["created"] = int(time.time())
                return ChatCompletionResponse.model_validate(cached_data), True

        # 2. Query vLLM backend via Request Queue
        async with request_queue.acquire(priority=priority):
            client = get_vllm_client()
            payload = cls._prepare_payload(req, stream=False)
            result = await client.chat_completion(payload)

            response = ChatCompletionResponse.model_validate(result)

            # 3. Store in prompt cache
            if settings.enable_prompt_cache:
                prompt_cache.set(
                    model=model_name,
                    messages=messages_dict,
                    response_data=response.model_dump(),
                    ttl_seconds=settings.prompt_cache_ttl,
                    temperature=req.temperature,
                    max_tokens=max_tokens,
                    top_p=req.top_p,
                    tools=req.tools,
                )

            return response, False

    @classmethod
    async def generate_stream(
        cls,
        req: ChatCompletionRequest,
        priority: int = 2,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
        on_complete: Optional[Callable[[int, int, int], None]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Execute streaming completion with Priority Queue and active SSE keep-alive heartbeats.
        Captures exact model-computed prompt and completion tokens from vLLM stream_options.
        """
        interval = settings.sse_keep_alive_interval
        waiter = await request_queue._enter_queue(priority=priority)
        prompt_tokens_logged = 0
        completion_tokens_logged = 0
        total_tokens_logged = 0
        total_chars_generated = 0
        on_complete_called = False

        try:
            # 1. Wait for queue slot while emitting periodic SSE keep-alive comments
            if waiter is not None:
                while not waiter.event.is_set():
                    if is_disconnected and await is_disconnected():
                        await request_queue._cancel_wait(waiter)
                        return
                    try:
                        await asyncio.wait_for(waiter.event.wait(), timeout=interval)
                        break
                    except asyncio.TimeoutError:
                        if is_disconnected and await is_disconnected():
                            await request_queue._cancel_wait(waiter)
                            return
                        yield ": keep-alive\n\n"

            # 2. Stream chunks from vLLM backend
            try:
                client = get_vllm_client()
                payload = cls._prepare_payload(req, stream=True)
                source = client.chat_completion_stream(payload)

                aiter = source.__aiter__()
                while True:
                    if is_disconnected and await is_disconnected():
                        break

                    next_chunk_task = asyncio.create_task(aiter.__anext__())
                    try:
                        while not next_chunk_task.done():
                            done_set, _ = await asyncio.wait({next_chunk_task}, timeout=interval)
                            if done_set:
                                break
                            if is_disconnected and await is_disconnected():
                                next_chunk_task.cancel()
                                return
                            yield ": keep-alive\n\n"

                        try:
                            raw_line = next_chunk_task.result()
                        except StopAsyncIteration:
                            break

                    except asyncio.CancelledError:
                        next_chunk_task.cancel()
                        raise

                    if not raw_line:
                        continue

                    # Parse exact token usage from vLLM stream chunk
                    if raw_line.startswith("data: ") and raw_line.strip() != "data: [DONE]":
                        try:
                            json_str = raw_line[6:].strip()
                            chunk_dict = json.loads(json_str)

                            # Exact token counts provided by vLLM model tokenizer
                            usage = chunk_dict.get("usage")
                            if usage:
                                if usage.get("prompt_tokens") is not None:
                                    prompt_tokens_logged = int(usage["prompt_tokens"])
                                if usage.get("completion_tokens") is not None:
                                    completion_tokens_logged = int(usage["completion_tokens"])
                                if usage.get("total_tokens") is not None:
                                    total_tokens_logged = int(usage["total_tokens"])

                            choices = chunk_dict.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content")
                                if content:
                                    total_chars_generated += len(content)
                                reasoning = delta.get("reasoning_content")
                                if reasoning:
                                    total_chars_generated += len(reasoning)
                                tool_calls = delta.get("tool_calls")
                                if tool_calls:
                                    total_chars_generated += len(str(tool_calls))
                        except Exception:
                            pass

                    # Forward chunk with standard SSE format
                    if raw_line.startswith("data:") or raw_line.startswith(":"):
                        yield f"{raw_line}\n\n"
                    else:
                        yield f"data: {raw_line}\n\n"

                # Trigger accounting callback on stream complete using exact tokenizer numbers
                if on_complete and not on_complete_called:
                    p_tokens = prompt_tokens_logged
                    c_tokens = completion_tokens_logged
                    # Fallback only if model didn't return usage
                    if c_tokens == 0 and total_chars_generated > 0:
                        c_tokens = max(1, total_chars_generated // 3)
                    t_tokens = total_tokens_logged or (p_tokens + c_tokens)
                    on_complete(t_tokens, p_tokens, c_tokens)
                    on_complete_called = True

            finally:
                if on_complete and not on_complete_called and (prompt_tokens_logged > 0 or total_chars_generated > 0):
                    p_tokens = prompt_tokens_logged
                    c_tokens = completion_tokens_logged or max(1, total_chars_generated // 3)
                    t_tokens = total_tokens_logged or (p_tokens + c_tokens)
                    on_complete(t_tokens, p_tokens, c_tokens)
                    on_complete_called = True

                await request_queue._release_slot()

        except asyncio.CancelledError:
            if waiter is not None and not waiter.acquired:
                await request_queue._cancel_wait(waiter)
            raise
        except Exception:
            if waiter is not None and not waiter.acquired:
                await request_queue._cancel_wait(waiter)
            raise
