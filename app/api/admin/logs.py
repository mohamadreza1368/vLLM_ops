import json
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...core.formatters import format_compact
from ...core.json_utils import deep_parse_json
from ...db.repositories.logs import LogRepository
from ..deps import (
    admin_required,
    get_or_create_csrf_token,
    superadmin_required,
    verify_csrf_token_form,
)

router = APIRouter(dependencies=[Depends(admin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))
templates.env.filters["compact"] = format_compact


@router.get("/logs/{log_id}", response_class=HTMLResponse)
async def log_details(request: Request, log_id: int):
    """Detailed audit view for an individual prompt and completion request."""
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


@router.post("/logs/{log_id}/delete", dependencies=[Depends(superadmin_required)])
async def delete_log_entry(request: Request, log_id: int):
    """Delete a single audit log entry by ID (Super Admin only)."""
    await verify_csrf_token_form(request)
    log = LogRepository.get_by_id(log_id)
    key_id = log.get("api_key_id") if log else None
    LogRepository.delete_by_id(log_id)
    request.session["flash_success"] = f"لاگ شماره #{log_id} با موفقیت حذف شد."
    if key_id:
        return RedirectResponse(url=f"/admin/keys/{key_id}", status_code=status.HTTP_303_SEE_OTHER)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/keys/{key_id}/logs/clear", dependencies=[Depends(superadmin_required)])
async def clear_key_logs(request: Request, key_id: int):
    """Purge all logged completions and prompt history for a specific API Key (Super Admin only)."""
    await verify_csrf_token_form(request)
    count = LogRepository.delete_for_key(key_id)
    request.session["flash_success"] = f"{count} لاگ با موفقیت برای این کلید حذف شدند."
    return RedirectResponse(url=f"/admin/keys/{key_id}", status_code=status.HTTP_303_SEE_OTHER)
