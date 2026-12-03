import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

from ..config import settings
from ..core.cache import prompt_cache
from ..core.semantic_cache import semantic_cache
from ..core.request_queue import request_queue
from ..core.exceptions import OpenAIException
from ..schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from .vllm_client import get_client_for_model, get_vllm_client
from .tag_filter import StreamTagFilter
from .message_normalizer import (
    clean_system_reminders,
    extract_messages_dict,
    is_reasoning_model,
    normalize_message,
    prepare_payload,
)

StreamTagFilter = StreamTagFilter


class ChatService:
    """
    Coordinates chat completion requests, prompt caching, priority request queues,
    and streaming SSE communication with the vLLM backend.
    """

    @staticmethod
    def _invoke_on_complete(
        callback: Optional[Callable[..., Any]],
        total_tokens: int,
        prompt_tokens: int,
        completion_tokens: int,
        completion_text: str,
        cached_tokens: int = 0,
    ) -> None:
        if not callback:
            return
        try:
            sig = inspect.signature(callback)
            if len(sig.parameters) >= 5:
                callback(total_tokens, prompt_tokens, completion_tokens, completion_text, cached_tokens)
            else:
                callback(total_tokens, prompt_tokens, completion_tokens, completion_text)
        except Exception as exc:
            logger.error(f"Error in on_complete callback: {exc}", exc_info=True)

    @staticmethod
    def _clean_system_reminders(text: str) -> str:
        return clean_system_reminders(text)

    @staticmethod
    def _normalize_message(msg: Any) -> Dict[str, Any]:
        return normalize_message(msg)

    @classmethod
    def _prepare_payload(cls, req: ChatCompletionRequest, stream: bool = False) -> Dict[str, Any]:
        return prepare_payload(req, stream=stream)

    @classmethod
    def _extract_messages_dict(cls, messages: List[Any]) -> List[Dict[str, Any]]:
        return extract_messages_dict(messages)

    @classmethod
    def is_reasoning_model(cls, model_name: Optional[str]) -> bool:
        return is_reasoning_model(model_name)

    @classmethod
    async def generate_completion(
        cls,
        req: ChatCompletionRequest,
        priority: int = 0,
        requested_model: Optional[str] = None,
        enable_prompt_cache: bool = True,
        enable_semantic_cache: bool = True,
        tenant_id: Optional[Any] = None,
    ) -> tuple[ChatCompletionResponse, bool]:
        """
        Execute non-streaming completion with prompt caching and priority queue.
        Supports per-API-key cache controls (enable_prompt_cache, enable_semantic_cache).
        Returns: (ChatCompletionResponse, is_cached: bool)
        """
        model_name = req.model or settings.default_model
        if str(model_name).strip().lower() in ("default", "none", "auto", ""):
            model_name = settings.default_model
        req.model = model_name
        messages_dict = cls._extract_messages_dict(req.messages)
        max_tokens = req.max_tokens or req.max_completion_tokens

        # 1. Tier 2: Check in-memory exact prompt cache (L1)
        if settings.enable_prompt_cache and enable_prompt_cache:
            cached_data = prompt_cache.get(
                model=model_name,
                messages=messages_dict,
                temperature=req.temperature,
                max_tokens=max_tokens,
                top_p=req.top_p,
                tools=req.tools,
                tenant_id=tenant_id,
            )
            if cached_data is not None:
                cached_data["id"] = f"chatcmpl-{uuid.uuid4().hex}"
                cached_data["created"] = int(time.time())
                if requested_model:
                    cached_data["model"] = requested_model
                if "choices" in cached_data:
                    for choice in cached_data["choices"]:
                        msg = choice.get("message", {})
                        reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                        if reasoning:
                            msg["reasoning"] = reasoning
                            msg["reasoning_content"] = reasoning
                resp = ChatCompletionResponse.model_validate(cached_data)
                object.__setattr__(resp, "_cache_type", "EXACT")
                object.__setattr__(resp, "_similarity", 1.0)
                return resp, True

        # 2. Tier 3: Check semantic similarity cache (L2)
        if settings.enable_semantic_cache and enable_semantic_cache and not req.tools:
            semantic_data, sim_score, _ = semantic_cache.get(
                model=model_name,
                messages=messages_dict,
                temperature=req.temperature,
                tools=req.tools,
                tenant_id=tenant_id,
            )
            if semantic_data is not None:
                semantic_data["id"] = f"chatcmpl-{uuid.uuid4().hex}"
                semantic_data["created"] = int(time.time())
                if requested_model:
                    semantic_data["model"] = requested_model
                if "choices" in semantic_data:
                    for choice in semantic_data["choices"]:
                        msg = choice.get("message", {})
                        reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                        if reasoning:
                            msg["reasoning"] = reasoning
                            msg["reasoning_content"] = reasoning
                resp = ChatCompletionResponse.model_validate(semantic_data)
                object.__setattr__(resp, "_cache_type", "SEMANTIC")
                object.__setattr__(resp, "_similarity", sim_score)
                return resp, True

        # 3. Query vLLM backend via Request Queue (Tier 4 GPU Prefix KV Cache active inside vLLM)
        async with request_queue.acquire(priority=priority):
            client = get_client_for_model(model_name)
            payload = cls._prepare_payload(req, stream=False)
            result = await client.chat_completion(payload)

            # Preserve native vLLM reasoning and content cleanly, stripping hallucinated agent system-reminders
            if "choices" in result:
                for choice in result["choices"]:
                    msg = choice.get("message", {})
                    if "content" in msg and msg["content"]:
                        msg["content"] = cls._clean_system_reminders(msg["content"])
                    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                    if reasoning:
                        clean_r = cls._clean_system_reminders(reasoning)
                        msg["reasoning"] = clean_r
                        msg["reasoning_content"] = clean_r

            response = ChatCompletionResponse.model_validate(result)
            if requested_model:
                response.model = requested_model

            # 4. Store in Tier 2 (Exact Prompt Cache)
            if settings.enable_prompt_cache and enable_prompt_cache:
                prompt_cache.set(
                    model=model_name,
                    messages=messages_dict,
                    response_data=response.model_dump(),
                    ttl_seconds=settings.prompt_cache_ttl,
                    temperature=req.temperature,
                    max_tokens=max_tokens,
                    top_p=req.top_p,
                    tools=req.tools,
                    tenant_id=tenant_id,
                )

            # 5. Store in Tier 3 (Semantic Cache)
            if settings.enable_semantic_cache and enable_semantic_cache and not req.tools:
                semantic_cache.set(
                    model=model_name,
                    messages=messages_dict,
                    response_data=response.model_dump(),
                    ttl_seconds=settings.semantic_cache_ttl,
                    temperature=req.temperature,
                    tools=req.tools,
                    tenant_id=tenant_id,
                )

            object.__setattr__(response, "_cache_type", "NONE")
            object.__setattr__(response, "_similarity", 0.0)
            return response, False

    @classmethod
    async def generate_stream(
        cls,
        req: ChatCompletionRequest,
        priority: int = 2,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
        on_complete: Optional[Callable[[int, int, int], None]] = None,
        requested_model: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Execute streaming completion with Priority Queue and active SSE keep-alive heartbeats.
        Captures exact model-computed prompt and completion tokens from vLLM stream_options.
        Streams chunks seamlessly with standard SSE format and handles reasoning <think> tags.
        """
        interval = settings.sse_keep_alive_interval
        prompt_tokens_logged = 0
        completion_tokens_logged = 0
        total_tokens_logged = 0
        cached_tokens_logged = 0
        total_chars_generated = 0
        on_complete_called = False
        completion_text_list: List[str] = []
        slot_acquired = False

        try:
            # 1. Wait for queue slot while emitting periodic SSE keep-alive comments
            async for keep_alive in request_queue.wait_in_queue(
                priority=priority,
                interval=interval,
                is_disconnected=is_disconnected,
            ):
                yield keep_alive
            slot_acquired = True

            # 2. Stream chunks from vLLM backend
            try:
                stream_model = req.model or settings.default_model
                if str(stream_model).strip().lower() in ("default", "none", "auto", ""):
                    stream_model = settings.default_model
                req.model = stream_model

                client = get_client_for_model(req.model)
                payload = cls._prepare_payload(req, stream=True)
                source = client.chat_completion_stream(payload)
                content_filter = StreamTagFilter()
                reasoning_filter = StreamTagFilter()

                try:
                    async for raw_line in source:
                        if is_disconnected and await is_disconnected():
                            logger.info("[Stream] Client disconnected during generation; closing upstream vLLM connection.")
                            break

                        if not raw_line:
                            continue

                        raw_line_stripped = raw_line.strip()
    
                        # Parse exact token usage and handle reasoning tags in stream chunks
                        if raw_line_stripped.startswith("data:"):
                            payload_str = raw_line_stripped[5:].strip()
                            if payload_str == "[DONE]":
                                # Flush any buffered text before emitting [DONE]
                                flushed_c = content_filter.flush()
                                flushed_r = reasoning_filter.flush()
                                if flushed_c or flushed_r:
                                    flush_delta: Dict[str, Any] = {}
                                    if flushed_c:
                                        flush_delta["content"] = flushed_c
                                        completion_text_list.append(flushed_c)
                                        total_chars_generated += len(flushed_c)
                                    if flushed_r:
                                        flush_delta["reasoning"] = flushed_r
                                        flush_delta["reasoning_content"] = flushed_r
                                        completion_text_list.append(flushed_r)
                                        total_chars_generated += len(flushed_r)
                                    flush_chunk = {
                                        "id": f"chatcmpl-flush-{int(time.time())}",
                                        "object": "chat.completion.chunk",
                                        "created": int(time.time()),
                                        "model": requested_model or settings.default_model,
                                        "choices": [{"index": 0, "delta": flush_delta, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(flush_chunk, ensure_ascii=False)}\n\n"
                            elif payload_str:
                                try:
                                    chunk_dict = json.loads(payload_str)
                                    if requested_model and "model" in chunk_dict:
                                        chunk_dict["model"] = requested_model
    
                                    # Exact token counts provided by vLLM model tokenizer
                                    usage = chunk_dict.get("usage")
                                    if usage:
                                        if usage.get("prompt_tokens") is not None:
                                            prompt_tokens_logged = int(usage["prompt_tokens"])
                                        if usage.get("completion_tokens") is not None:
                                            completion_tokens_logged = int(usage["completion_tokens"])
                                        if usage.get("total_tokens") is not None:
                                            total_tokens_logged = int(usage["total_tokens"])
                                        prompt_details = usage.get("prompt_tokens_details") or {}
                                        if prompt_details.get("cached_tokens") is not None:
                                            cached_tokens_logged = int(prompt_details["cached_tokens"])
    
                                    choices = chunk_dict.get("choices", [])
                                    if choices:
                                        delta = choices[0].get("delta", {})
    
                                        # Filter system-reminder and total_tokens from streaming content
                                        if "content" in delta and delta["content"]:
                                            filtered_content = content_filter.process(delta["content"])
                                            delta["content"] = filtered_content
                                            if filtered_content:
                                                completion_text_list.append(filtered_content)
                                                total_chars_generated += len(filtered_content)
    
                                        raw_r = delta.get("reasoning") or delta.get("reasoning_content")
                                        if raw_r:
                                            filtered_r = reasoning_filter.process(raw_r)
                                            delta["reasoning"] = filtered_r
                                            delta["reasoning_content"] = filtered_r
                                            if filtered_r:
                                                completion_text_list.append(filtered_r)
                                                total_chars_generated += len(filtered_r)
    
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
    
                    # Flush any remaining text held in stream tag filters if stream ended without [DONE]
                    flushed_c = content_filter.flush()
                    flushed_r = reasoning_filter.flush()
                    if flushed_c or flushed_r:
                        flush_delta = {}
                        if flushed_c:
                            flush_delta["content"] = flushed_c
                            completion_text_list.append(flushed_c)
                            total_chars_generated += len(flushed_c)
                        if flushed_r:
                            flush_delta["reasoning"] = flushed_r
                            flush_delta["reasoning_content"] = flushed_r
                            completion_text_list.append(flushed_r)
                            total_chars_generated += len(flushed_r)
                        flush_chunk = {
                            "id": f"chatcmpl-flush-{int(time.time())}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": requested_model or settings.default_model,
                            "choices": [{"index": 0, "delta": flush_delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(flush_chunk, ensure_ascii=False)}\n\n"
                finally:
                    if hasattr(source, "aclose"):
                        try:
                            await source.aclose()
                        except Exception:
                            pass



                # Trigger accounting callback on stream complete using exact tokenizer numbers
                if on_complete and not on_complete_called:
                    p_tokens = prompt_tokens_logged
                    c_tokens = completion_tokens_logged
                    if total_tokens_logged > 0:
                        t_tokens = total_tokens_logged
                    else:
                        if c_tokens == 0 and total_chars_generated > 0:
                            logger.warning("No usage data received from vLLM for streaming request")
                        t_tokens = p_tokens + c_tokens
                    
                    ChatService._invoke_on_complete(
                        on_complete,
                        t_tokens,
                        p_tokens,
                        c_tokens,
                        "".join(completion_text_list),
                        cached_tokens_logged,
                    )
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
                    c_tokens = completion_tokens_logged
                    t_tokens = total_tokens_logged if total_tokens_logged > 0 else (p_tokens + c_tokens)
                    
                    ChatService._invoke_on_complete(
                        on_complete,
                        t_tokens,
                        p_tokens,
                        c_tokens,
                        "".join(completion_text_list),
                        cached_tokens_logged,
                    )
                    on_complete_called = True

                if slot_acquired:
                    await request_queue._release_slot()
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception:
            raise
