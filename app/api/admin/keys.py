import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...config import settings
from ...core.cache import prompt_cache
from ...core.metadata_cache import metadata_cache
from ...core.semantic_cache import semantic_cache
from ...core.rate_limiter import rate_limiter
from ...core.request_queue import request_queue
from ...db.repositories.api_keys import ApiKeyRepository
from ...db.repositories.logs import LogRepository
from ...db.repositories.models import ModelRepository
from ...services.gpu_service import get_gpu_temperature
from ...services.model_service import ModelService
from ...services.vllm_client import get_gemma_client, get_vllm_client
from ..deps import (
    admin_required,
    get_or_create_csrf_token,
    verify_csrf_token_form,
)

router = APIRouter(dependencies=[Depends(admin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


def format_compact(val: Any) -> str:
    """Format large numbers into compact human-readable strings like 1K, 1.5M, 2.1B."""
    if val is None or val == "":
        return "0"
    try:
        n = float(val)
    except (ValueError, TypeError):
        return str(val)

    abs_n = abs(n)
    if abs_n < 1000:
        return str(int(n)) if n.is_integer() else f"{n:.1f}"
    if abs_n < 1_000_000:
        v = n / 1000.0
        formatted = f"{v:.1f}".rstrip("0").rstrip(".") if v < 100 else f"{int(round(v))}"
        return formatted + "K"
    if abs_n < 1_000_000_000:
        v = n / 1_000_000.0
        formatted = f"{v:.1f}".rstrip("0").rstrip(".") if v < 100 else f"{int(round(v))}"
        return formatted + "M"
    v = n / 1_000_000_000.0
    formatted = f"{v:.2f}".rstrip("0").rstrip(".") if v < 100 else f"{v:.1f}".rstrip("0").rstrip(".")
    return formatted + "B"


templates.env.filters["compact"] = format_compact


@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Ultra-fast admin dashboard with cached/timeout-guarded telemetry metrics."""
    csrf_token = get_or_create_csrf_token(request)

    # 1. Fast SQLite database queries (< 2ms)
    raw_keys = ApiKeyRepository.list_all_with_stats()
    models = ModelRepository.list_all()

    keys = []
    for k in raw_keys:
        k_dict = dict(k)
        assigned_ids = list(ModelRepository.get_assigned_model_ids_for_key(k_dict["id"]))
        k_dict["assigned_model_ids"] = assigned_ids
        # If assigned_ids is empty, user has access to all models
        if assigned_ids:
            assigned_names = [m["name"] for m in models if m["id"] in assigned_ids]
            k_dict["assigned_model_names"] = assigned_names
        else:
            k_dict["assigned_model_names"] = ["همه مدل‌ها"]
        keys.append(k_dict)

    total_logs = LogRepository.count_total()
    tokens_stats = LogRepository.get_tokens_stats()
    daily_stats = LogRepository.get_daily_stats(days=7)
    model_stats = LogRepository.get_model_distribution()
    cache_stats = prompt_cache.stats()
    semantic_stats = semantic_cache.stats()
    metadata_stats = metadata_cache.stats()
    queue_stats = request_queue.stats()

    active_keys_count = sum(1 for k in keys if k.get("is_active"))
    enabled_models_count = sum(1 for m in models if m["is_enabled"])

    stats = {
        "total_keys": len(keys),
        "active_keys": active_keys_count,
        "total_models": len(models),
        "enabled_models": enabled_models_count,
        "total_requests": total_logs,
        "total_tokens": tokens_stats.get("total_tokens", 0),
        "cached_requests": tokens_stats.get("cached_requests", 0),
        "cache_hit_rate": cache_stats.get("hit_rate_pct", 0.0),
        "semantic_hit_rate": semantic_stats.get("hit_rate_pct", 0.0),
        "metadata_hit_rate": metadata_stats.get("hit_rate_pct", 0.0),
        "active_requests": queue_stats.get("active_requests", 0),
        "queued_requests": queue_stats.get("queued_requests", 0),
        "max_concurrent": queue_stats.get("max_concurrent", 20),
    }

    # 2. Timeout-guarded non-blocking vLLM metrics (< 2.0s maximum wait)
    vllm_client = get_vllm_client()
    gemma_client = get_gemma_client()
    vllm_healthy = False
    vllm_metrics: Dict[str, Any] = {
        "gpu_cache_usage_percent": 0.0,
        "prefix_cache_hit_rate": 0.0,
        "num_requests_running": 0,
        "num_requests_waiting": 0,
        "num_requests_swapped": 0,
        "avg_generation_throughput_tok_s": 0.0,
        "avg_prompt_throughput_tok_s": 0.0,
    }

    try:
        q_health_task = vllm_client.check_health()
        q_metrics_task = vllm_client.get_metrics()
        g_health_task = gemma_client.check_health()
        g_metrics_task = gemma_client.get_metrics()
        results = await asyncio.wait_for(
            asyncio.gather(q_health_task, q_metrics_task, g_health_task, g_metrics_task, return_exceptions=True),
            timeout=2.0,
        )
        q_ok = results[0] is True
        g_ok = results[2] is True
        vllm_healthy = q_ok or g_ok

        q_m = results[1] if isinstance(results[1], dict) else {}
        g_m = results[3] if isinstance(results[3], dict) else {}

        vllm_metrics = {
            "gpu_cache_usage_percent": max(q_m.get("gpu_cache_usage_percent", 0.0), g_m.get("gpu_cache_usage_percent", 0.0)),
            "prefix_cache_hit_rate": max(q_m.get("prefix_cache_hit_rate", 0.0), g_m.get("prefix_cache_hit_rate", 0.0)),
            "num_requests_running": q_m.get("num_requests_running", 0) + g_m.get("num_requests_running", 0),
            "num_requests_waiting": q_m.get("num_requests_waiting", 0) + g_m.get("num_requests_waiting", 0),
            "num_requests_swapped": q_m.get("num_requests_swapped", 0) + g_m.get("num_requests_swapped", 0),
            "avg_generation_throughput_tok_s": round(q_m.get("avg_generation_throughput_tok_s", 0.0) + g_m.get("avg_generation_throughput_tok_s", 0.0), 1),
            "avg_prompt_throughput_tok_s": round(q_m.get("avg_prompt_throughput_tok_s", 0.0) + g_m.get("avg_prompt_throughput_tok_s", 0.0), 1),
        }
    except Exception:
        pass

    new_key = request.session.pop("newly_created_key", None)
    rotated_key = request.session.pop("newly_rotated_key", None)
    error_msg = request.session.pop("flash_error", None)
    flash = request.session.pop("flash", None)
    flash_success = request.session.pop("flash_success", None)
    gpu_metrics = get_gpu_temperature()

    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "keys": keys,
            "all_models": models,
            "stats": stats,
            "daily_stats": daily_stats,
            "model_stats": model_stats,
            "vllm_healthy": vllm_healthy,
            "vllm_metrics": vllm_metrics,
            "cache_stats": cache_stats,
            "semantic_cache_stats": semantic_stats,
            "metadata_cache_stats": metadata_stats,
            "gpu_metrics": gpu_metrics,
            "queue_stats": queue_stats,
            "new_key": new_key,
            "rotated_key": rotated_key,
            "error_msg": error_msg,
            "flash": flash,
            "flash_success": flash_success,
            "default_model": settings.default_model,
            "vllm_base_url": settings.vllm_base_url,
        },
    )


@router.get("/api/live-stats", response_class=JSONResponse)
async def live_stats():
    """Background polling JSON endpoint to update dashboard in real-time without page reload."""
    keys_rows = ApiKeyRepository.list_all_with_stats()
    models_rows = ModelRepository.list_all()
    total_logs = LogRepository.count_total()
    tokens_stats = LogRepository.get_tokens_stats()
    daily_stats = LogRepository.get_daily_stats(days=7)
    model_stats = LogRepository.get_model_distribution()
    cache_stats = prompt_cache.stats()
    semantic_stats = semantic_cache.stats()
    metadata_stats = metadata_cache.stats()
    queue_stats = request_queue.stats()

    vllm_client = get_vllm_client()
    gemma_client = get_gemma_client()
    vllm_healthy = False
    vllm_status = "offline"
    vllm_metrics: Dict[str, Any] = {
        "gpu_cache_usage_percent": 0.0,
        "prefix_cache_hit_rate": 0.0,
        "num_requests_running": 0,
        "num_requests_waiting": 0,
        "num_requests_swapped": 0,
        "avg_generation_throughput_tok_s": 0.0,
        "avg_prompt_throughput_tok_s": 0.0,
    }

    try:
        q_status_task = vllm_client.get_health_status()
        q_metrics_task = vllm_client.get_metrics()
        g_status_task = gemma_client.get_health_status()
        g_metrics_task = gemma_client.get_metrics()
        results = await asyncio.wait_for(
            asyncio.gather(q_status_task, q_metrics_task, g_status_task, g_metrics_task, return_exceptions=True),
            timeout=2.5,
        )
        q_status = results[0] if isinstance(results[0], str) else "offline"
        g_status = results[2] if isinstance(results[2], str) else "offline"

        if q_status == "healthy" or g_status == "healthy":
            vllm_healthy = True
            vllm_status = "healthy"
        elif q_status == "loading" or g_status == "loading":
            vllm_status = "loading"
        else:
            vllm_status = "offline"

        # Combine metrics across both backends
        q_m = results[1] if isinstance(results[1], dict) else {}
        g_m = results[3] if isinstance(results[3], dict) else {}

        vllm_metrics = {
            "gpu_cache_usage_percent": max(q_m.get("gpu_cache_usage_percent", 0.0), g_m.get("gpu_cache_usage_percent", 0.0)),
            "prefix_cache_hit_rate": max(q_m.get("prefix_cache_hit_rate", 0.0), g_m.get("prefix_cache_hit_rate", 0.0)),
            "num_requests_running": q_m.get("num_requests_running", 0) + g_m.get("num_requests_running", 0),
            "num_requests_waiting": q_m.get("num_requests_waiting", 0) + g_m.get("num_requests_waiting", 0),
            "num_requests_swapped": q_m.get("num_requests_swapped", 0) + g_m.get("num_requests_swapped", 0),
            "avg_generation_throughput_tok_s": round(q_m.get("avg_generation_throughput_tok_s", 0.0) + g_m.get("avg_generation_throughput_tok_s", 0.0), 1),
            "avg_prompt_throughput_tok_s": round(q_m.get("avg_prompt_throughput_tok_s", 0.0) + g_m.get("avg_prompt_throughput_tok_s", 0.0), 1),
        }
    except Exception:
        pass

    keys = [dict(k) for k in keys_rows]
    models = [dict(m) for m in models_rows]

    active_keys_count = sum(1 for k in keys if k.get("is_active"))
    enabled_models_count = sum(1 for m in models if m["is_enabled"])

    stats = {
        "total_keys": len(keys),
        "active_keys": active_keys_count,
        "total_models": len(models),
        "enabled_models": enabled_models_count,
        "total_requests": total_logs,
        "total_tokens": tokens_stats.get("total_tokens", 0),
        "cached_requests": tokens_stats.get("cached_requests", 0),
        "cache_hit_rate": cache_stats.get("hit_rate_pct", 0.0),
        "semantic_hit_rate": semantic_stats.get("hit_rate_pct", 0.0),
        "metadata_hit_rate": metadata_stats.get("hit_rate_pct", 0.0),
        "active_requests": queue_stats.get("active_requests", 0),
        "queued_requests": queue_stats.get("queued_requests", 0),
        "max_concurrent": queue_stats.get("max_concurrent", 20),
    }

    gpu_metrics = get_gpu_temperature()

    return {
        "stats": stats,
        "vllm_healthy": vllm_healthy,
        "vllm_status": vllm_status,
        "vllm_metrics": vllm_metrics,
        "gpu_metrics": gpu_metrics,
        "cache_stats": cache_stats,
        "semantic_cache_stats": semantic_stats,
        "metadata_cache_stats": metadata_stats,
        "vllm_base_url": settings.vllm_base_url,
        "daily_stats": daily_stats,
        "model_stats": model_stats,
        "queue_stats": queue_stats,
        "keys": keys,
        "models": models,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/keys", response_class=HTMLResponse)
async def create_key(
    request: Request,
    user_name: str = Form(...),
    rpm_limit: int = Form(60),
    expires_at: Optional[str] = Form(None),
    total_tokens_limit: int = Form(0),
    daily_tokens_limit: int = Form(0),
    priority: int = Form(2),
    log_requests: int = Form(1),
    model_ids: List[int] = Form(default=[]),
):
    await verify_csrf_token_form(request)

    import re
    user_name = user_name.strip()
    if not user_name or not re.match(r"^[\w\s\-\.]+$", user_name):
        request.session["flash_error"] = "Invalid user name. Only letters, numbers, spaces, dots, and hyphens are allowed."
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

    exp_val = expires_at.strip() if expires_at and expires_at.strip() else None

    raw_key, record = ApiKeyRepository.create(
        user_name=user_name,
        rpm_limit=max(1, rpm_limit),
        expires_at=exp_val,
        total_tokens_limit=max(0, total_tokens_limit),
        daily_tokens_limit=max(0, daily_tokens_limit),
        priority=1 if priority == 1 else 2,
        log_requests=1 if log_requests else 0,
    )

    if record and model_ids:
        valid_models = ModelRepository.list_all()
        valid_model_ids = {m["id"] for m in valid_models}
        validated_model_ids = [mid for mid in model_ids if mid in valid_model_ids]
        ModelRepository.set_key_models(record["id"], validated_model_ids)

    request.session["newly_created_key"] = {
        "raw_key": raw_key,
        "user_name": user_name,
        "key_prefix": record.get("key_prefix", ""),
    }

    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/toggle")
async def toggle_key(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        new_status = not bool(key["is_active"])
        ApiKeyRepository.update_status(key_id, new_status)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/rate-limit")
async def update_key_rate_limit(
    request: Request,
    key_id: int,
    rpm_limit: int = Form(...),
):
    await verify_csrf_token_form(request)
    ApiKeyRepository.update_rate_limit(key_id, max(1, rpm_limit))
    rate_limiter.reset_key(key_id)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/priority")
async def update_key_priority(
    request: Request,
    key_id: int,
    priority: int = Form(...),
):
    await verify_csrf_token_form(request)
    ApiKeyRepository.update_priority(key_id, 1 if priority == 1 else 2)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/quota")
async def update_key_quota(
    request: Request,
    key_id: int,
    expires_at: Optional[str] = Form(None),
    total_tokens_limit: int = Form(0),
    daily_tokens_limit: int = Form(0),
):
    await verify_csrf_token_form(request)
    exp_val = expires_at.strip() if expires_at and expires_at.strip() else None
    ApiKeyRepository.update_quota_and_expiration(
        key_id=key_id,
        expires_at=exp_val,
        total_tokens_limit=max(0, total_tokens_limit),
        daily_tokens_limit=max(0, daily_tokens_limit),
    )
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/keys/{key_id}/models", response_class=HTMLResponse)
async def key_models_page(request: Request, key_id: int):
    key = ApiKeyRepository.get_by_id(key_id)
    if not key:
        raise HTTPException(status_code=404, detail="Key not found")

    csrf_token = get_or_create_csrf_token(request)
    all_models = ModelRepository.list_all()
    assigned_model_ids = ModelRepository.get_assigned_model_ids_for_key(key_id)

    return templates.TemplateResponse(
        request=request,
        name="admin_models.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "key": key,
            "models": all_models,
            "assigned_model_ids": assigned_model_ids,
        },
    )


@router.post("/keys/{key_id}/models")
async def update_key_models(
    request: Request,
    key_id: int,
    model_ids: List[int] = Form(default=[]),
):
    await verify_csrf_token_form(request)
    valid_models = ModelRepository.list_all()
    valid_model_ids = {m["id"] for m in valid_models}
    validated_model_ids = [mid for mid in model_ids if mid in valid_model_ids]
    ModelRepository.set_key_models(key_id, validated_model_ids)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/rotate")
async def rotate_key(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    res = ApiKeyRepository.rotate_key(key_id)
    if res:
        raw_key, key_prefix = res
        key = ApiKeyRepository.get_by_id(key_id)
        request.session["newly_rotated_key"] = {
            "raw_key": raw_key,
            "user_name": key["user_name"] if key else "User",
            "key_prefix": key_prefix,
        }
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/reset-daily")
async def reset_key_daily_usage(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        ApiKeyRepository.reset_daily_usage(key_id)
        request.session["flash_success"] = f"مصرف روزانه کاربر «{key.get('user_name', '')}» صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/reset-all-daily")
async def reset_all_keys_daily_usage(request: Request):
    await verify_csrf_token_form(request)
    count = ApiKeyRepository.reset_all_daily_usage()
    request.session["flash_success"] = f"مصرف روزانه {count} کاربر با موفقیت صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/reset-total")
async def reset_key_total_usage(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        ApiKeyRepository.reset_total_usage(key_id)
        request.session["flash_success"] = f"مصرف کل کاربر «{key.get('user_name', '')}» صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/reset-all-total")
async def reset_all_keys_total_usage(request: Request):
    await verify_csrf_token_form(request)
    count = ApiKeyRepository.reset_all_total_usage()
    request.session["flash_success"] = f"مصرف کل {count} کاربر با موفقیت صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/toggle-logging")
async def toggle_key_logging(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        current = bool(key["log_requests"]) if "log_requests" in key.keys() else True
        ApiKeyRepository.update_logging_status(key_id, not current)
        status_label = "غیرفعال" if current else "فعال"
        request.session["flash_success"] = f"ثبت لاگ برای کاربر «{key.get('user_name', '')}» {status_label} شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/delete")
async def delete_key(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    ApiKeyRepository.delete(key_id)
    rate_limiter.reset_key(key_id)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/keys/{key_id}", response_class=HTMLResponse)
async def key_details(request: Request, key_id: int, page: int = 1):
    key = ApiKeyRepository.get_by_id(key_id)
    if not key:
        raise HTTPException(status_code=404, detail="Key not found")

    csrf_token = get_or_create_csrf_token(request)
    limit = 50
    offset = (page - 1) * limit
    logs = LogRepository.list_for_key(key_id, limit=limit, offset=offset)
    flash_success = request.session.pop("flash_success", None)
    flash_error = request.session.pop("flash_error", None)

    return templates.TemplateResponse(
        request=request,
        name="key_details.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "key": key,
            "logs": logs,
            "page": page,
            "flash_success": flash_success,
            "flash_error": flash_error,
        },
    )


def deep_parse_json(val: Any) -> Any:
    """
    Recursively unwraps and parses JSON data whether it is:
    - a JSON string
    - a double/triple escaped JSON string (e.g. '"[{\\"role\\": ...}]"')
    - a list containing stringified JSON elements or dicts
    - a dictionary with stringified JSON values (like msg['content'])
    - or already parsed objects.
    """
    if isinstance(val, str):
        trimmed = val.strip()
        if (
            (trimmed.startswith("{") and trimmed.endswith("}"))
            or (trimmed.startswith("[") and trimmed.endswith("]"))
            or (trimmed.startswith('"') and trimmed.endswith('"') and len(trimmed) > 1)
        ):
            try:
                parsed = json.loads(trimmed)
                return deep_parse_json(parsed)
            except Exception:
                pass
        return val

    if isinstance(val, list):
        return [deep_parse_json(item) for item in val]

    if isinstance(val, dict):
        new_dict = {}
        for k, v in val.items():
            new_dict[k] = deep_parse_json(v)
        return new_dict

    return val


@router.get("/logs/{log_id}", response_class=HTMLResponse)
async def log_details(request: Request, log_id: int):
    log = LogRepository.get_log_by_id(log_id)
    if not log:
        raise HTTPException(status_code=404, detail="Log entry not found")

    csrf_token = get_or_create_csrf_token(request)
    flash_success = request.session.pop("flash_success", None)
    flash_error = request.session.pop("flash_error", None)

    prompt_data = None
    if log.get("prompt"):
        prompt_data = deep_parse_json(log["prompt"])

    if prompt_data is not None:
        try:
            prompt_json_str = json.dumps(prompt_data, ensure_ascii=False, indent=2)
        except Exception:
            prompt_json_str = str(prompt_data)
    else:
        prompt_json_str = "{}"

    return templates.TemplateResponse(
        request=request,
        name="log_details.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "log": log,
            "prompt_data": prompt_data,
            "prompt_json_str": prompt_json_str,
            "flash_success": flash_success,
            "flash_error": flash_error,
        },
    )


@router.post("/logs/{log_id}/delete")
async def delete_log_entry(request: Request, log_id: int):
    await verify_csrf_token_form(request)
    log = LogRepository.get_by_id(log_id)
    key_id = log.get("api_key_id") if log else None
    LogRepository.delete_by_id(log_id)
    request.session["flash_success"] = f"لاگ شماره #{log_id} با موفقیت حذف شد."
    if key_id:
        return RedirectResponse(url=f"/admin/keys/{key_id}", status_code=status.HTTP_303_SEE_OTHER)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/logs/clear")
async def clear_key_logs(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    count = LogRepository.delete_for_key(key_id)
    request.session["flash_success"] = f"{count} لاگ با موفقیت برای این کلید حذف شدند."
    return RedirectResponse(url=f"/admin/keys/{key_id}", status_code=status.HTTP_303_SEE_OTHER)
