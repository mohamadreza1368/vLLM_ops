import json
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...config import settings
from ...core.rate_limiter import rate_limiter
from ...core.request_queue import request_queue
from ...db.repositories.api_keys import ApiKeyRepository
from ...db.repositories.logs import LogRepository
from ...db.repositories.models import ModelRepository
from ...services.model_service import ModelService
from ...services.vllm_client import get_vllm_client
from ..deps import (
    admin_required,
    get_or_create_csrf_token,
    verify_csrf_token_form,
)

router = APIRouter(dependencies=[Depends(admin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    csrf_token = get_or_create_csrf_token(request)
    api_keys = ApiKeyRepository.list_all()

    # Calculate aggregate metrics
    total_tokens_all = sum(k["tokens_used"] for k in api_keys)
    total_daily_all = sum(k["daily_tokens_used"] for k in api_keys)
    active_keys_count = sum(1 for k in api_keys if k["is_active"])

    # 7-day usage chart and model distribution
    chart_data = LogRepository.get_7day_token_metrics()
    model_dist = LogRepository.get_model_usage_distribution()

    # Sync and fetch models
    all_models = ModelRepository.list_all()
    if not all_models:
        await ModelService.sync_from_vllm()
        all_models = ModelRepository.list_all()

    # Fetch live vLLM Prometheus metrics
    vllm_client = get_vllm_client()
    vllm_healthy = await vllm_client.check_health()
    vllm_metrics = await vllm_client.get_metrics()
    queue_stats = request_queue.stats()

    new_key = request.session.pop("newly_created_key", None)
    rotated_key = request.session.pop("newly_rotated_key", None)
    error_msg = request.session.pop("flash_error", None)

    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "api_keys": api_keys,
            "all_models": all_models,
            "total_tokens_all": total_tokens_all,
            "total_daily_all": total_daily_all,
            "active_keys_count": active_keys_count,
            "chart_data_json": json.dumps(chart_data),
            "model_dist_json": json.dumps(model_dist),
            "vllm_healthy": vllm_healthy,
            "vllm_metrics": vllm_metrics,
            "queue_stats": queue_stats,
            "new_key": new_key,
            "rotated_key": rotated_key,
            "error_msg": error_msg,
            "default_model": settings.default_model,
        },
    )


@router.post("/keys", response_class=HTMLResponse)
async def create_key(
    request: Request,
    user_name: str = Form(...),
    rpm_limit: int = Form(60),
    expires_at: Optional[str] = Form(None),
    total_tokens_limit: int = Form(0),
    daily_tokens_limit: int = Form(0),
    priority: int = Form(2),
    model_ids: List[int] = Form(default=[]),
):
    await verify_csrf_token_form(request)

    user_name = user_name.strip()
    if not user_name:
        request.session["flash_error"] = "User name cannot be empty."
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

    exp_val = expires_at.strip() if expires_at and expires_at.strip() else None

    raw_key, record = ApiKeyRepository.create(
        user_name=user_name,
        rpm_limit=max(1, rpm_limit),
        expires_at=exp_val,
        total_tokens_limit=max(0, total_tokens_limit),
        daily_tokens_limit=max(0, daily_tokens_limit),
        priority=1 if priority == 1 else 2,
    )

    if record and model_ids:
        ModelRepository.set_key_models(record["id"], model_ids)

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


@router.post("/keys/{key_id}/models")
async def update_key_models(
    request: Request,
    key_id: int,
    model_ids: List[int] = Form(default=[]),
):
    await verify_csrf_token_form(request)
    ModelRepository.set_key_models(key_id, model_ids)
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


@router.post("/keys/{key_id}/delete")
async def delete_key(request: Request, key_id: int):
    await verify_csrf_token_form(request)
    ApiKeyRepository.delete(key_id)
    rate_limiter.reset_key(key_id)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/keys/{key_id}", response_class=HTMLResponse)
async def key_details(request: Request, key_id: int):
    key = ApiKeyRepository.get_by_id(key_id)
    if not key:
        raise HTTPException(status_code=404, detail="Key not found")

    csrf_token = get_or_create_csrf_token(request)
    logs = LogRepository.get_logs_by_key(key_id, limit=100)
    all_models = ModelRepository.list_all()
    assigned_model_ids = ModelRepository.get_assigned_model_ids_for_key(key_id)

    return templates.TemplateResponse(
        request=request,
        name="key_details.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "key": key,
            "logs": logs,
            "all_models": all_models,
            "assigned_model_ids": assigned_model_ids,
        },
    )


@router.get("/logs/{log_id}", response_class=HTMLResponse)
async def log_details(request: Request, log_id: int):
    log = LogRepository.get_log_by_id(log_id)
    if not log:
        raise HTTPException(status_code=404, detail="Log entry not found")

    csrf_token = get_or_create_csrf_token(request)

    prompt_data = None
    if log["prompt"]:
        try:
            prompt_data = json.loads(log["prompt"])
        except Exception:
            prompt_data = log["prompt"]

    return templates.TemplateResponse(
        request=request,
        name="log_details.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "log": log,
            "prompt_data": prompt_data,
            "prompt_json_str": json.dumps(prompt_data, ensure_ascii=False, indent=2) if prompt_data else "",
        },
    )
