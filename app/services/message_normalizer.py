import re
from typing import Any, Dict, List, Optional

from ..config import settings
from ..schemas.openai import ChatCompletionRequest


def clean_system_reminders(text: str) -> str:
    """
    Strip hallucinated system reminder tags from assistant completions:
    <system-reminder>
    <total_tokens>15000000 tokens left</total_tokens>
    </system-reminder>
    """
    if not text or not isinstance(text, str):
        return text
    lower = text.lower()
    if (
        "<system-reminder" not in lower
        and "<total_tokens" not in lower
        and "</system-reminder" not in lower
        and "</total_tokens" not in lower
    ):
        return text
    cleaned = re.sub(r"<system-reminder>[\s\S]*?</system-reminder>\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<total_tokens>[\s\S]*?</total_tokens>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?system-reminder>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?total_tokens>\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def normalize_message(msg: Any) -> Dict[str, Any]:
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

    # Ensure content is never None to avoid Jinja template crashes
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


def extract_messages_dict(messages: List[Any]) -> List[Dict[str, Any]]:
    return [normalize_message(msg) for msg in messages]


def normalize_reasoning_effort(val: Any) -> Optional[str]:
    """
    Map OpenAI reasoning_effort ('low', 'medium', 'high') to Qwen/vLLM template values.
    Qwen Jinja chat template strictly supports: 'xhigh', 'medium', 'low'.
    Passing standard OpenAI 'high' causes jinja2.exceptions.TemplateError: Unexpected reasoning effort high.
    """
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("high", "x-high", "x_high", "very_high", "very-high", "max"):
        return "xhigh"
    if s in ("low", "medium", "xhigh"):
        return s
    # If invalid or disabled, return None so it is stripped to prevent Jinja crashes
    return None


def prepare_payload(req: ChatCompletionRequest, stream: bool = False) -> Dict[str, Any]:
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

    # Automatically clamp requested max_tokens to prevent context window overflow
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
        payload["messages"] = [normalize_message(m) for m in payload["messages"]]

    # Clean empty tools / tool_choice
    if "tools" in payload and (not payload["tools"] or payload["tools"] is None):
        payload.pop("tools", None)
    if "tool_choice" in payload and (not payload["tool_choice"] or payload["tool_choice"] is None):
        payload.pop("tool_choice", None)

    # 1. Normalize reasoning_effort (OpenAI 'high' -> Qwen 'xhigh' to prevent Jinja TemplateError)
    if "reasoning_effort" in payload:
        norm_effort = normalize_reasoning_effort(payload["reasoning_effort"])
        if norm_effort is not None:
            payload["reasoning_effort"] = norm_effort
        else:
            payload.pop("reasoning_effort", None)

    # 2. Normalize chat_template_kwargs if passed by client or gateway
    if "chat_template_kwargs" in payload:
        if isinstance(payload["chat_template_kwargs"], dict):
            ctk = payload["chat_template_kwargs"]
            if "reasoning_effort" in ctk:
                norm_effort = normalize_reasoning_effort(ctk["reasoning_effort"])
                if norm_effort is not None:
                    ctk["reasoning_effort"] = norm_effort
                else:
                    ctk.pop("reasoning_effort", None)
        elif isinstance(payload["chat_template_kwargs"], str):
            try:
                import json
                parsed_ctk = json.loads(payload["chat_template_kwargs"])
                if isinstance(parsed_ctk, dict):
                    if "reasoning_effort" in parsed_ctk:
                        norm_effort = normalize_reasoning_effort(parsed_ctk["reasoning_effort"])
                        if norm_effort is not None:
                            parsed_ctk["reasoning_effort"] = norm_effort
                        else:
                            parsed_ctk.pop("reasoning_effort", None)
                    payload["chat_template_kwargs"] = parsed_ctk
            except Exception:
                pass

    # 3. Handle Anthropic-style or boolean thinking parameter
    if "thinking" in payload:
        thinking_val = payload.pop("thinking", None)
        if isinstance(thinking_val, bool):
            payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = thinking_val
        elif isinstance(thinking_val, dict):
            t_type = str(thinking_val.get("type", "")).lower()
            if t_type == "disabled":
                payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
            elif t_type == "enabled":
                payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = True

    return payload


def is_reasoning_model(model_name: Optional[str]) -> bool:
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
