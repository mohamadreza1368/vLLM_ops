import asyncio
import json
import re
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
    def _normalize_message(msg: Any) -> Dict[str, Any]:
        """
        Normalize message format for maximum vLLM / HuggingFace chat template compatibility.
        - Flattens multi-part text content (e.g. [{"type": "text", "text": "..."}]) into clean string.
        - Strips null / empty tool_calls, tool_call_id, name, reasoning_content.
        """
        if hasattr(msg, "model_dump"):
            d = msg.model_dump(exclude_none=True)
        elif isinstance(msg, dict):
            d = {k: v for k, v in msg.items() if v is not None}
        else:
            d = dict(msg)

        # 1. Normalize content
        content = d.get("content")
        if isinstance(content, list):
            # Check if it's a list of text parts (common in Anthropic / ZCoder / MiMoCode)
            has_multimodal = any(
                isinstance(part, dict) and part.get("type") in ("image_url", "input_audio")
                for part in content
            )
            if not has_multimodal:
                text_parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text" and "text" in part:
                            text_parts.append(str(part["text"]))
                        elif "content" in part:
                            text_parts.append(str(part["content"]))
                        elif "text" in part:
                            text_parts.append(str(part["text"]))
                    elif isinstance(part, str):
                        text_parts.append(part)
                d["content"] = "\n".join(text_parts) if text_parts else ""

        # 2. Clean tool_calls if empty or None
        if "tool_calls" in d and (not d["tool_calls"] or d["tool_calls"] is None):
            d.pop("tool_calls", None)

        # 3. Clean tool_call_id if empty or None
        if "tool_call_id" in d and (not d["tool_call_id"] or d["tool_call_id"] is None):
            d.pop("tool_call_id", None)

        # 4. Clean name if empty or None
        if "name" in d and (not d["name"] or d["name"] is None):
            d.pop("name", None)

        # 5. Clean reasoning_content if empty or None
        if "reasoning_content" in d and (not d["reasoning_content"] or d["reasoning_content"] is None):
            d.pop("reasoning_content", None)

        return d

    @classmethod
    def _prepare_payload(cls, req: ChatCompletionRequest, stream: bool = False) -> Dict[str, Any]:
        """Convert ChatCompletionRequest Pydantic model into OpenAI-standard request dictionary."""
        payload = req.model_dump(exclude_none=True)
        payload["stream"] = stream
        if stream:
            # Instruct vLLM to output exact prompt and completion token counts computed by model tokenizer
            payload["stream_options"] = {"include_usage": True}
        if not payload.get("model"):
            payload["model"] = settings.default_model

        # Map max_completion_tokens to max_tokens for compatibility with vLLM
        if "max_completion_tokens" in payload and "max_tokens" not in payload:
            payload["max_tokens"] = payload.pop("max_completion_tokens")
        elif "max_completion_tokens" in payload:
            payload.pop("max_completion_tokens")

        # Automatically clamp requested max_tokens to prevent context window overflow (e.g. agent asking for 249775 tokens)
        if "max_tokens" in payload and payload["max_tokens"] is not None:
            try:
                requested_max = int(payload["max_tokens"])
                if requested_max > settings.max_output_tokens:
                    payload["max_tokens"] = settings.max_output_tokens
                elif requested_max <= 0:
                    payload.pop("max_tokens", None)
            except (ValueError, TypeError):
                payload.pop("max_tokens", None)

        # Normalize messages list for clean vLLM template processing
        if "messages" in payload and isinstance(payload["messages"], list):
            payload["messages"] = [cls._normalize_message(m) for m in payload["messages"]]

        # Clean empty tools / tool_choice
        if "tools" in payload and (not payload["tools"] or payload["tools"] is None):
            payload.pop("tools", None)
        if "tool_choice" in payload and (not payload["tool_choice"] or payload["tool_choice"] is None):
            payload.pop("tool_choice", None)

        return payload

    @classmethod
    def _extract_messages_dict(cls, messages: List[Any]) -> List[Dict[str, Any]]:
        return [cls._normalize_message(msg) for msg in messages]

    @classmethod
    def is_reasoning_model(cls, model_name: Optional[str]) -> bool:
        if not settings.enable_auto_thinking_tags:
            return False
        if not model_name:
            model_name = settings.default_model or ""
        m = model_name.lower().replace("_", "-").replace(" ", "")
        keywords = [
            "qwen",
            "deepseek",
            "qwq",
            "r1",
            "reasoning",
            "thinking",
            "thought",
            "cot",
        ]
        all_keywords = set(keywords + [k.lower() for k in settings.reasoning_models])
        return any(k in m for k in all_keywords)

    @classmethod
    def _format_reasoning_content(
        cls,
        content: Optional[str],
        model_name: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Ensures thinking tokens are properly enclosed with <think> and </think> tags on both sides
        in message.content, while also extracting reasoning_content for clients that support it.
        Handles models like Qwen 3 / DeepSeek R1 that only emit </think> at the end of the thought.
        Returns: (formatted_content, reasoning_content)
        """
        if not content or not isinstance(content, str):
            return content, None

        # 1. Match closing think/thought tag (case-insensitive with flexible whitespace)
        match_close = re.search(r"<\s*/\s*(?:think|thought|reasoning)\s*>", content, re.IGNORECASE)
        if match_close:
            idx_start = match_close.start()
            idx_end = match_close.end()
            before = content[:idx_start]
            after = content[idx_end:].lstrip("\r\n ")

            # Strip opening tags from before if already present to avoid duplication
            reasoning = re.sub(r"<\s*(?:think|thought|reasoning)\s*>", "", before, flags=re.IGNORECASE).strip()

            if reasoning:
                formatted_content = f"<think>\n{reasoning}\n</think>\n\n{after}" if after else f"<think>\n{reasoning}\n</think>"
            else:
                formatted_content = after

            return formatted_content, (reasoning if reasoning else None)

        # 2. Match opening think tag without closing tag
        match_open = re.search(r"^\s*<\s*(?:think|thought|reasoning)\s*>", content, re.IGNORECASE)
        if match_open:
            reasoning = content[match_open.end():].strip()
            formatted_content = f"<think>\n{reasoning}\n</think>" if reasoning else ""
            return formatted_content, (reasoning if reasoning else None)

        return content, None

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
                if "choices" in cached_data:
                    for choice in cached_data["choices"]:
                        msg = choice.get("message", {})
                        raw_content = msg.get("content")
                        raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                        if raw_reasoning:
                            msg["reasoning_content"] = raw_reasoning
                            if not re.search(r"<\s*think\s*>", raw_content or "", re.IGNORECASE):
                                msg["content"] = f"<think>\n{raw_reasoning}\n</think>\n\n{raw_content or ''}".strip()
                        elif raw_content and isinstance(raw_content, str):
                            formatted_content, reasoning = cls._format_reasoning_content(raw_content, model_name=model_name)
                            msg["content"] = formatted_content
                            if reasoning and not msg.get("reasoning_content"):
                                msg["reasoning_content"] = reasoning
                return ChatCompletionResponse.model_validate(cached_data), True

        # 2. Query vLLM backend via Request Queue
        async with request_queue.acquire(priority=priority):
            client = get_vllm_client()
            payload = cls._prepare_payload(req, stream=False)
            result = await client.chat_completion(payload)

            # Format thinking tags (<think>...</think>) in content and extract reasoning_content
            if "choices" in result:
                for choice in result["choices"]:
                    msg = choice.get("message", {})
                    raw_content = msg.get("content")
                    raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                    if raw_reasoning:
                        msg["reasoning_content"] = raw_reasoning
                        if not re.search(r"<\s*think\s*>", raw_content or "", re.IGNORECASE):
                            msg["content"] = f"<think>\n{raw_reasoning}\n</think>\n\n{raw_content or ''}".strip()
                    elif raw_content and isinstance(raw_content, str):
                        formatted_content, reasoning = cls._format_reasoning_content(raw_content, model_name=model_name)
                        msg["content"] = formatted_content
                        if reasoning and not msg.get("reasoning_content"):
                            msg["reasoning_content"] = reasoning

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
        Streams chunks seamlessly with standard SSE format and handles reasoning <think> tags.
        """
        model_name = req.model or settings.default_model
        is_reasoning = cls.is_reasoning_model(model_name)
        emitted_open_think = False
        closed_think = False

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

                async for raw_line in source:
                    if is_disconnected and await is_disconnected():
                        break

                    if not raw_line:
                        continue

                    raw_line_stripped = raw_line.strip()

                    # Parse exact token usage and handle reasoning tags in stream chunks
                    if raw_line_stripped.startswith("data:"):
                        payload_str = raw_line_stripped[5:].strip()
                        if payload_str and payload_str != "[DONE]":
                            try:
                                chunk_dict = json.loads(payload_str)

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
                                    raw_c = delta.get("content")
                                    raw_r = delta.get("reasoning_content") or delta.get("reasoning")

                                    if raw_r:
                                        # vLLM is streaming reasoning tokens with native reasoning parser
                                        delta["reasoning_content"] = raw_r
                                        if not emitted_open_think:
                                            delta["content"] = f"<think>\n{raw_r}"
                                            emitted_open_think = True
                                            closed_think = False
                                        else:
                                            delta["content"] = raw_r
                                    elif raw_c and isinstance(raw_c, str):
                                        if emitted_open_think and not closed_think:
                                            # Transition from reasoning phase to final answer
                                            delta["content"] = f"\n</think>\n\n{raw_c}"
                                            closed_think = True
                                        elif not emitted_open_think:
                                            if raw_c.lstrip().startswith("<think>"):
                                                emitted_open_think = True
                                            elif is_reasoning or "</think>" in raw_c.lower() or "</thought>" in raw_c.lower():
                                                raw_c = f"<think>\n{raw_c}"
                                                delta["content"] = raw_c
                                                emitted_open_think = True

                                        # Fallback: populate delta.reasoning_content if vLLM emitted think inside content
                                        if not closed_think:
                                            if "</think>" in raw_c.lower() or "</thought>" in raw_c.lower() or "</reasoning>" in raw_c.lower():
                                                parts = re.split(r"<\s*/\s*(?:think|thought|reasoning)\s*>", raw_c, maxsplit=1, flags=re.IGNORECASE)
                                                think_part = re.sub(r"<\s*(?:think|thought|reasoning)\s*>", "", parts[0], flags=re.IGNORECASE).strip()
                                                if think_part:
                                                    delta["reasoning_content"] = think_part
                                                closed_think = True
                                            else:
                                                clean_think = re.sub(r"<\s*(?:think|thought|reasoning)\s*>", "", raw_c, flags=re.IGNORECASE).lstrip("\r\n")
                                                if clean_think:
                                                    delta["reasoning_content"] = clean_think

                                    content = delta.get("content")
                                    if content:
                                        total_chars_generated += len(content)
                                    reasoning = delta.get("reasoning_content")
                                    if reasoning:
                                        total_chars_generated += len(reasoning)
                                    tool_calls = delta.get("tool_calls")
                                    if tool_calls:
                                        total_chars_generated += len(str(tool_calls))

                                # Re-serialize chunk
                                raw_line = f"data: {json.dumps(chunk_dict, ensure_ascii=False)}"
                            except Exception:
                                pass

                    # Forward chunk with standard SSE format
                    if raw_line.startswith("data:"):
                        yield f"{raw_line}\n\n"
                    elif raw_line.startswith(":"):
                        yield f"{raw_line}\n\n"
                    else:
                        yield f"data: {raw_line}\n\n"

                # If think tag was opened but not closed (e.g. truncated), close it cleanly
                if emitted_open_think and not closed_think:
                    closing_chunk = {
                        "id": f"chatcmpl-{uuid.uuid4().hex}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": "\n</think>\n\n"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(closing_chunk, ensure_ascii=False)}\n\n"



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

            except OpenAIException as exc:
                err_dict = exc.to_dict()
                yield f"data: {json.dumps(err_dict, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return
            except Exception as exc:
                err_dict = {"error": {"message": f"vLLM streaming error: {exc}", "type": "server_error", "code": "stream_error"}}
                yield f"data: {json.dumps(err_dict, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return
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
