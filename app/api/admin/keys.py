import re
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...core.formatters import format_compact
from ...core.rate_limiter import rate_limiter
from ...db.repositories.api_keys import ApiKeyRepository
from ...db.repositories.logs import LogRepository
from ...db.repositories.models import ModelRepository
from ..deps import admin_required, get_or_create_csrf_token, superadmin_required, verify_csrf_token_form

router = APIRouter(dependencies=[Depends(admin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))
templates.env.filters["compact"] = format_compact


@router.post("/keys")
async def create_key(
    request: Request,
    user_name: str = Form(...),
    rpm_limit: int = Form(60),
    expires_at: Optional[str] = Form(None),
    total_tokens_limit: int = Form(0),
    daily_tokens_limit: int = Form(0),
    priority: int = Form(2),
    log_requests: int = Form(1),
    enable_prompt_cache: int = Form(1),
    enable_semantic_cache: int = Form(1),
    model_ids: List[int] = Form(default=[]),
):
    """Create a new API Key with optional quotas, expiration, priority, and cache controls."""
    await verify_csrf_token_form(request)

    user_name = user_name.strip()
    if not user_name or not re.match(r"^[\w\s\-\.]+$", user_name):
        request.session["flash_error"] = "نام کاربری نامعتبر است. فقط حروف، اعداد، فاصله، نقطه و خط تیره مجاز است."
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
        enable_prompt_cache=1 if enable_prompt_cache else 0,
        enable_semantic_cache=1 if enable_semantic_cache else 0,
    )

    if record and record.get("id") and model_ids:
        valid_models = ModelRepository.list_all()
        valid_model_ids = {m["id"] for m in valid_models}
        validated_model_ids = [mid for mid in model_ids if mid in valid_model_ids]
        ModelRepository.set_key_models(record["id"], validated_model_ids)

    request.session["newly_created_key"] = {
        "raw_key": raw_key,
        "user_name": user_name,
        "rpm_limit": rpm_limit,
    }
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/cache-settings")
async def update_key_cache_settings(
    request: Request,
    key_id: int,
    enable_prompt_cache: int = Form(0),
    enable_semantic_cache: int = Form(0),
):
    """Update cache inclusion flags (exact prompt cache, semantic cache) for an API key."""
    await verify_csrf_token_form(request)
    ApiKeyRepository.update_cache_settings(
        key_id=key_id,
        enable_prompt_cache=bool(enable_prompt_cache),
        enable_semantic_cache=bool(enable_semantic_cache),
    )
    request.session["flash_success"] = "تنظیمات کش برای کلید API با موفقیت به‌روزرسانی شد."
    referer = request.headers.get("referer", "/admin")
    return RedirectResponse(url=referer, status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/toggle")
async def toggle_key(request: Request, key_id: int):
    """Toggle API Key active/inactive status."""
    await verify_csrf_token_form(request)
    try:
        key = ApiKeyRepository.get_by_id(key_id)
        if key:
            new_status = not bool(key["is_active"])
            ApiKeyRepository.update_status(key_id, new_status)
            status_label = "فعال" if new_status else "غیرفعال"
            request.session["flash_success"] = f"وضعیت کلید کاربر «{dict(key).get('user_name', '')}» به {status_label} تغییر یافت."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در تغییر وضعیت کلید: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/rate-limit")
async def update_key_rate_limit(
    request: Request,
    key_id: int,
    rpm_limit: int = Form(...),
):
    """Update RPM rate limit for an API Key."""
    await verify_csrf_token_form(request)
    try:
        ApiKeyRepository.update_rate_limit(key_id, max(1, rpm_limit))
        rate_limiter.reset_key(key_id)
        key = ApiKeyRepository.get_by_id(key_id)
        user_name = key["user_name"] if key else "کاربر"
        request.session["flash_success"] = f"محدودیت نرخ (RPM) کاربر «{user_name}» با موفقیت به {rpm_limit} تغییر یافت."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در تغییر محدودیت نرخ: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/priority")
async def update_key_priority(
    request: Request,
    key_id: int,
    priority: int = Form(...),
):
    """Update queue priority tier for an API Key (1=VIP, 2=Normal)."""
    await verify_csrf_token_form(request)
    try:
        ApiKeyRepository.update_priority(key_id, 1 if priority == 1 else 2)
        key = ApiKeyRepository.get_by_id(key_id)
        user_name = key["user_name"] if key else "کاربر"
        label = "VIP (اولویت ۱)" if priority == 1 else "عادی (اولویت ۲)"
        request.session["flash_success"] = f"اولویت کاربر «{user_name}» به {label} تغییر یافت."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در تغییر اولویت: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/quota")
async def update_key_quota(
    request: Request,
    key_id: int,
    daily_tokens_limit: int = Form(0),
    total_tokens_limit: int = Form(0),
    expires_at: Optional[str] = Form(None),
):
    """Update token limits and expiration datetime."""
    await verify_csrf_token_form(request)
    try:
        exp_val = expires_at.strip() if expires_at and expires_at.strip() else None
        ApiKeyRepository.update_quota(
            key_id=key_id,
            daily_tokens_limit=max(0, daily_tokens_limit),
            total_tokens_limit=max(0, total_tokens_limit),
            expires_at=exp_val,
        )
        key = ApiKeyRepository.get_by_id(key_id)
        user_name = key["user_name"] if key else "کاربر"
        request.session["flash_success"] = f"سهمیه و تاریخ انقضای کاربر «{user_name}» با موفقیت ذخیره شد."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در ذخیره سهمیه و تاریخ انقضا: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/keys/{key_id}/models", response_class=HTMLResponse)
async def get_key_models(request: Request, key_id: int):
    """Dedicated page for configuring allowed models for an API key."""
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
            "all_models": all_models,
            "assigned_model_ids": assigned_model_ids,
        },
    )


@router.post("/keys/{key_id}/models")
async def update_key_models(
    request: Request,
    key_id: int,
    model_ids: List[int] = Form(default=[]),
):
    """Assign permitted models for an API key."""
    await verify_csrf_token_form(request)
    try:
        valid_models = ModelRepository.list_all()
        valid_model_ids = {m["id"] for m in valid_models}
        validated_model_ids = [mid for mid in model_ids if mid in valid_model_ids]
        ModelRepository.set_key_models(key_id, validated_model_ids)
        key = ApiKeyRepository.get_by_id(key_id)
        user_name = key["user_name"] if key else "کاربر"
        request.session["flash_success"] = f"مدل‌های مجاز کاربر «{user_name}» با موفقیت ذخیره شد."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در به‌روزرسانی مدل‌ها: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/rotate")
async def rotate_key(request: Request, key_id: int):
    """Regenerate secret token for an existing API Key."""
    await verify_csrf_token_form(request)
    try:
        key = ApiKeyRepository.get_by_id(key_id)
        user_name = key["user_name"] if key else "User"
        res = ApiKeyRepository.rotate_key(key_id)
        if res:
            raw_key, key_prefix = res
            request.session["newly_rotated_key"] = {
                "raw_key": raw_key,
                "user_name": user_name,
                "key_prefix": key_prefix,
            }
            request.session["flash_success"] = f"توکن جدید کاربر «{user_name}» با موفقیت صادر شد."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در صدور مجدد توکن: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/reset-daily")
async def reset_key_daily_usage(request: Request, key_id: int):
    """Reset daily consumed tokens to zero for a single key."""
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        ApiKeyRepository.reset_daily_usage(key_id)
        request.session["flash_success"] = f"مصرف روزانه کاربر «{dict(key).get('user_name', '')}» صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/reset-all-daily")
async def reset_all_keys_daily_usage(request: Request):
    """Reset daily consumed tokens to zero for all keys."""
    await verify_csrf_token_form(request)
    count = ApiKeyRepository.reset_all_daily_usage()
    request.session["flash_success"] = f"مصرف روزانه {count} کاربر با موفقیت صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/reset-total", dependencies=[Depends(superadmin_required)])
async def reset_key_total_usage(request: Request, key_id: int):
    """Reset all-time total consumed tokens to zero for a single key (Super Admin only)."""
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        ApiKeyRepository.reset_total_usage(key_id)
        request.session["flash_success"] = f"مصرف کل کاربر «{dict(key).get('user_name', '')}» صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/reset-all-total", dependencies=[Depends(superadmin_required)])
async def reset_all_keys_total_usage(request: Request):
    """Reset all-time total consumed tokens to zero for all keys (Super Admin only)."""
    await verify_csrf_token_form(request)
    count = ApiKeyRepository.reset_all_total_usage()
    request.session["flash_success"] = f"مصرف کل {count} کاربر با موفقیت صفر شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/toggle-logging")
async def toggle_key_logging(request: Request, key_id: int):
    """Toggle request audit logging for a specific API Key."""
    await verify_csrf_token_form(request)
    key = ApiKeyRepository.get_by_id(key_id)
    if key:
        current = bool(key["log_requests"]) if "log_requests" in key.keys() else True
        ApiKeyRepository.update_logging_status(key_id, not current)
        status_label = "غیرفعال" if current else "فعال"
        request.session["flash_success"] = f"ثبت لاگ برای کاربر «{dict(key).get('user_name', '')}» {status_label} شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/delete", dependencies=[Depends(superadmin_required)])
async def delete_key(request: Request, key_id: int):
    """Permanently delete an API Key (Super Admin only)."""
    await verify_csrf_token_form(request)
    try:
        key = ApiKeyRepository.get_by_id(key_id)
        user_name = key["user_name"] if key else "کاربر"
        ApiKeyRepository.delete(key_id)
        rate_limiter.reset_key(key_id)
        request.session["flash_success"] = f"کاربر «{user_name}» با موفقیت حذف شد."
    except Exception as exc:
        request.session["flash_error"] = f"خطا در حذف کاربر: {exc}"
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/keys/{key_id}", response_class=HTMLResponse)
async def key_details(request: Request, key_id: int, page: int = 1):
    """View key details, assigned models, usage history, and request logs."""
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
