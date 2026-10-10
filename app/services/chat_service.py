import asyncio
import json
import re
import time
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional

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


class StreamTagFilter:
    """
    Suppresses unwanted agent tags (like <system-reminder> and <total_tokens>)
    from the streaming output chunks so that coding agents (Cline, Cursor, etc.)
    do not receive hallucinated harness reminders that break their tool parsers.
    """

    def __init__(self, suppressed_tags: Optional[List[str]] = None):
        self.suppressed_tags = [t.lower() for t in (suppressed_tags or ["system-reminder", "total_tokens"])]
        self.buffer = ""
        self.current_tag: Optional[str] = None

    def process(self, chunk_text: str) -> str:
        if not chunk_text:
            return ""
        self.buffer += chunk_text
        output = ""
        while self.buffer:
            if not self.current_tag:
                tag_start_idx = self.buffer.find("<")
                if tag_start_idx == -1:
                    output += self.buffer
                    self.buffer = ""
                    break
                
                output += self.buffer[:tag_start_idx]
                self.buffer = self.buffer[tag_start_idx:]
                buf_lower = self.buffer.lower()

                matched_tag = None
                is_prefix = False

                for tag in self.suppressed_tags:
                    open_tag = f"<{tag}"
                    close_tag = f"</{tag}"
                    if buf_lower.startswith(open_tag):
                        matched_tag = tag
                        break
                    elif buf_lower.startswith(close_tag):
                        matched_tag = f"/{tag}"
                        break
                    elif open_tag.startswith(buf_lower) or close_tag.startswith(buf_lower):
                        is_prefix = True

                if matched_tag:
                    closing_bracket = self.buffer.find(">")
                    if closing_bracket != -1:
                        if matched_tag.startswith("/"):
                            # Stray closing tag, discard it
                            self.buffer = self.buffer[closing_bracket + 1:]
                        else:
                            self.current_tag = matched_tag
                            self.buffer = self.buffer[closing_bracket + 1:]
                    else:
                        # Wait for complete opening tag
                        break
                elif is_prefix:
                    # Buffer is a partial prefix of a suppressed tag (e.g. '<sys')
                    break
                else:
                    # Normal bracket not matching suppressed tag (e.g. '<div>' or '<=')
                    output += self.buffer[0]
                    self.buffer = self.buffer[1:]
            else:
                close_tag = f"</{self.current_tag}>"
                buf_lower = self.buffer.lower()
                close_idx = buf_lower.find(close_tag)
                if close_idx != -1:
                    self.buffer = self.buffer[close_idx + len(close_tag):]
                    self.current_tag = None
                else:
                    if len(self.buffer) > 2000:
                        self.current_tag = None
                        output += self.buffer
                        self.buffer = ""
                    break
        return output

    def flush(self) -> str:
        if not self.current_tag:
            rem = self.buffer
            self.buffer = ""
            return rem
        self.buffer = ""
        self.current_tag = None
        return ""


class ChatService:
    """
    Coordinates chat completion requests, prompt caching, priority request queues,
    and streaming SSE communication with the vLLM backend.
    """

    @staticmethod
    def _clean_system_reminders(text: str) -> str:
        """
        Strip hallucinated system reminder tags from assistant completions:
        <system-reminder>
        <total_tokens>15000000 tokens left</total_tokens>
        </system-reminder>
        """
        if not text or not isinstance(text, str):
            return text
        lower = text.lower()
        if "<system-reminder" not in lower and "<total_tokens" not in lower and "</system-reminder" not in lower and "</total_tokens" not in lower:
            return text
        cleaned = re.sub(r"<system-reminder>[\s\S]*?</system-reminder>\s*", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"<total_tokens>[\s\S]*?</total_tokens>\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"</?system-reminder>\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"</?total_tokens>\s*", "", cleaned, flags=re.IGNORECASE)
        return cleaned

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

        # Clean any total_tokens reminder from incoming content that triggers model hallucination
        if isinstance(d.get("content"), str) and d["content"]:
            d["content"] = re.sub(
                r"<system-reminder>\s*<total_tokens>[\s\S]*?</total_tokens>\s*</system-reminder>",
                "",
                d["content"],
                flags=re.IGNORECASE,
            )
            d["content"] = re.sub(
                r"<total_tokens>[\s\S]*?</total_tokens>",
                "",
                d["content"],
                flags=re.IGNORECASE,
            )

        # Ensure content is never None to avoid Jinja template 'NoneType has no attribute strip' crashes
        if d.get("content") is None:
            d["content"] = ""

        # 2. Clean tool_calls if empty or None, ensure valid structure
        if "tool_calls" in d and (not d["tool_calls"] or d["tool_calls"] is None):
            d.pop("tool_calls", None)
        elif "tool_calls" in d and isinstance(d["tool_calls"], list):
            for i, tc in enumerate(d["tool_calls"]):
                if isinstance(tc, dict):
                    if not tc.get("id"):
                        tc["id"] = f"call_{i}"
                    if not tc.get("type"):
                        tc["type"] = "function"

        # 3. Clean tool_call_id if empty, or ensure placeholder if role is 'tool'
        if "tool_call_id" in d and (not d["tool_call_id"] or d["tool_call_id"] is None):
            d.pop("tool_call_id", None)
        if d.get("role") == "tool" and not d.get("tool_call_id"):
            d["tool_call_id"] = "call_default"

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
    async def generate_completion(
        cls,
        req: ChatCompletionRequest,
        priority: int = 0,
        requested_model: Optional[str] = None,
    ) -> tuple[ChatCompletionResponse, bool]:
        """
        Execute non-streaming completion with prompt caching and priority queue.
        Returns: (ChatCompletionResponse, is_cached: bool)
        """
        model_name = req.model or settings.default_model
        messages_dict = cls._extract_messages_dict(req.messages)
        max_tokens = req.max_tokens or req.max_completion_tokens

        # 1. Tier 2: Check in-memory exact prompt cache (L1)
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
        if settings.enable_semantic_cache and not req.tools:
            semantic_data, sim_score, _ = semantic_cache.get(
                model=model_name,
                messages=messages_dict,
                temperature=req.temperature,
                tools=req.tools,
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

            # 5. Store in Tier 3 (Semantic Cache)
            if settings.enable_semantic_cache and not req.tools:
                semantic_cache.set(
                    model=model_name,
                    messages=messages_dict,
                    response_data=response.model_dump(),
                    ttl_seconds=settings.semantic_cache_ttl,
                    temperature=req.temperature,
                    tools=req.tools,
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
        waiter = await request_queue._enter_queue(priority=priority)
        prompt_tokens_logged = 0
        completion_tokens_logged = 0
        total_tokens_logged = 0
        cached_tokens_logged = 0
        total_chars_generated = 0
        on_complete_called = False
        completion_text_list: List[str] = []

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
                client = get_client_for_model(req.model)
                payload = cls._prepare_payload(req, stream=True)
                source = client.chat_completion_stream(payload)
                content_filter = StreamTagFilter()
                reasoning_filter = StreamTagFilter()

                async for raw_line in source:
                    if is_disconnected and await is_disconnected():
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



                # Trigger accounting callback on stream complete using exact tokenizer numbers
                if on_complete and not on_complete_called:
                    p_tokens = prompt_tokens_logged
                    c_tokens = completion_tokens_logged
                    if total_tokens_logged > 0:
                        t_tokens = total_tokens_logged
                    else:
                        if c_tokens == 0 and total_chars_generated > 0:
                            import logging
                            logging.warning("No usage data received from vLLM for streaming request")
                        t_tokens = p_tokens + c_tokens
                    
                    try:
                        import inspect
                        full_completion = "".join(completion_text_list)
                        sig = inspect.signature(on_complete)
                        if len(sig.parameters) >= 5:
                            on_complete(t_tokens, p_tokens, c_tokens, full_completion, cached_tokens_logged)
                        else:
                            on_complete(t_tokens, p_tokens, c_tokens, full_completion)
                    except Exception as e:
                        import logging
                        logging.error(f"Error in on_complete: {e}")
                    finally:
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
                    
                    try:
                        import inspect
                        full_completion = "".join(completion_text_list)
                        sig = inspect.signature(on_complete)
                        if len(sig.parameters) >= 5:
                            on_complete(t_tokens, p_tokens, c_tokens, full_completion, cached_tokens_logged)
                        else:
                            on_complete(t_tokens, p_tokens, c_tokens, full_completion)
                    except Exception as e:
                        import logging
                        logging.error(f"Error in on_complete finally: {e}")
                    finally:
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
