import json
from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response
from fastapi.responses import StreamingResponse

from ...config import settings
from ...core.exceptions import ModelNotAllowedException
from ...schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from ...services.background_logger import log_api_request
from ...services.chat_service import ChatService
from ...services.model_service import ModelService
from ..deps import require_api_key

router = APIRouter()


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
    summary="Create Chat Completion",
    description="OpenAI-compatible chat completion endpoint supporting streaming SSE and non-streaming responses.",
)
async def create_chat_completion(
    body: ChatCompletionRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    response: Response,
    key_id: int = Depends(require_api_key),
):
    # 1. Resolve and Enforce Model Access Permissions
    requested_model = body.model or settings.default_model
    resolved_model = ModelService.resolve_model_name(key_id, requested_model)
    body.model = resolved_model

    if not ModelService.is_model_allowed(key_id, resolved_model):
        raise ModelNotAllowedException(requested_model)

    # 2. Extract prompt representation for audit logging
    prompt_str = json.dumps(
        [m.model_dump() if hasattr(m, "model_dump") else m for m in body.messages],
        ensure_ascii=False,
    )

    # 3. Handle Non-Streaming Request
    priority = getattr(key_id, "priority", 2)
    key_prompt_cache = getattr(key_id, "enable_prompt_cache", True)
    key_semantic_cache = getattr(key_id, "enable_semantic_cache", True)

    if not body.stream:
        comp_response, is_cached = await ChatService.generate_completion(
            body,
            priority=priority,
            requested_model=requested_model,
            enable_prompt_cache=key_prompt_cache,
            enable_semantic_cache=key_semantic_cache,
            tenant_id=int(key_id),
        )
        comp_response.model = requested_model

        cache_type = getattr(comp_response, "_cache_type", "EXACT" if is_cached else "NONE")
        similarity = getattr(comp_response, "_similarity", 0.0)

        # Extract cached tokens from prompt cache or vLLM prompt_tokens_details
        cached_tokens = 0
        if is_cached:
            total_tokens = 0
            prompt_tokens = 0
            completion_tokens = 0
            cached_tokens = comp_response.usage.prompt_tokens if comp_response.usage else 0
        else:
            total_tokens = comp_response.usage.total_tokens if comp_response.usage else 0
            prompt_tokens = comp_response.usage.prompt_tokens if comp_response.usage else 0
            completion_tokens = comp_response.usage.completion_tokens if comp_response.usage else 0
            if comp_response.usage and hasattr(comp_response.usage, "prompt_tokens_details") and comp_response.usage.prompt_tokens_details:
                details = comp_response.usage.prompt_tokens_details
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens", 0) or 0)
                elif hasattr(details, "cached_tokens"):
                    cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)

        is_hit = is_cached or (cached_tokens > 0)

        # Set cache status header and token usage headers
        if cache_type == "EXACT":
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Cache-Type"] = "EXACT"
        elif cache_type == "SEMANTIC":
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Cache-Type"] = "SEMANTIC"
            response.headers["X-Semantic-Similarity"] = f"{similarity:.3f}"
        elif cached_tokens > 0:
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Cache-Type"] = "KV_PREFIX"
            response.headers["X-Cached-Tokens"] = str(cached_tokens)
        else:
            if not (key_prompt_cache or key_semantic_cache):
                response.headers["X-Cache"] = "BYPASS"
                response.headers["X-Cache-Type"] = "DISABLED_BY_KEY"
            else:
                response.headers["X-Cache"] = "MISS"
                response.headers["X-Cache-Type"] = "NONE"

        if cached_tokens > 0 and "X-Cached-Tokens" not in response.headers:
            response.headers["X-Cached-Tokens"] = str(cached_tokens)

        response.headers["X-Convertor-Total-Tokens-Used"] = str(getattr(key_id, "tokens_used", 0))
        response.headers["X-Convertor-Daily-Tokens-Used"] = str(getattr(key_id, "daily_tokens_used", 0))

        completion_text = comp_response.choices[0].message.content if comp_response.choices and comp_response.choices[0].message else None
        
        # Enqueue non-blocking logging and quota tracking in background
        background_tasks.add_task(
            log_api_request,
            api_key_id=int(key_id),
            endpoint="/v1/chat/completions",
            model=requested_model,
            prompt=prompt_str,
            completion=completion_text,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached=1 if is_hit else 0,
            cached_tokens=cached_tokens,
        )

        return comp_response

    # 4. Handle Streaming Request (Server-Sent Events)
    from fastapi.concurrency import run_in_threadpool
    
    def handle_stream_complete(total_tokens: int, prompt_tokens: int, completion_tokens: int, completion: str = None, cached_tokens: int = 0):
        # Run log_api_request in threadpool to prevent blocking the async event loop
        background_tasks.add_task(
            log_api_request,
            api_key_id=int(key_id),
            endpoint="/v1/chat/completions",
            model=requested_model,
            prompt=prompt_str,
            completion=completion,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached=1 if cached_tokens > 0 else 0,
            cached_tokens=cached_tokens,
        )

    async def stream_generator():
        async for chunk in ChatService.generate_stream(
            body,
            priority=priority,
            is_disconnected=request.is_disconnected,
            on_complete=handle_stream_complete,
            requested_model=requested_model,
        ):
            if await request.is_disconnected():
                break
            yield chunk

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        background=background_tasks,
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Convertor-Total-Tokens-Used": str(getattr(key_id, "tokens_used", 0)),
            "X-Convertor-Daily-Tokens-Used": str(getattr(key_id, "daily_tokens_used", 0)),
        },
    )
