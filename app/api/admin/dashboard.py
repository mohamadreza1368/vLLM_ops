from pathlib import Path
from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...core.cache import prompt_cache
from ...core.formatters import format_compact
from ...core.metadata_cache import metadata_cache
from ...core.rate_limiter import rate_limiter
from ...core.semantic_cache import semantic_cache
from ...services.dashboard_service import DashboardService
from ..deps import admin_required, get_or_create_csrf_token, verify_csrf_token_form

router = APIRouter(dependencies=[Depends(admin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))
templates.env.filters["compact"] = format_compact


@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Ultra-fast admin dashboard rendering comprehensive telemetry and key state."""
    csrf_token = get_or_create_csrf_token(request)
    context = await DashboardService.get_dashboard_data(request, csrf_token)
    return templates.TemplateResponse(request=request, name="admin.html", context=context)


@router.get("/api/live-stats", response_class=JSONResponse)
async def live_stats():
    """Background polling JSON endpoint to update dashboard in real-time without full page reload."""
    payload = await DashboardService.get_live_stats()
    return JSONResponse(content=payload)


@router.post("/cache/clear")
async def clear_cache(
    request: Request,
    cache_type: str = Form("all"),
):
    """Administrative action to purge prompt, semantic, and/or metadata caches."""
    await verify_csrf_token_form(request)
    cleared = []
    if cache_type in ("all", "prompt"):
        prompt_cache.clear()
        cleared.append("کش پرامپت")
    if cache_type in ("all", "semantic"):
        semantic_cache.clear()
        cleared.append("کش معنایی")
    if cache_type in ("all", "metadata"):
        metadata_cache.clear()
        cleared.append("کش متادیتا")

    label = "، ".join(cleared) if cleared else "تمام کش‌ها"
    request.session["flash_success"] = f"{label} با موفقیت پاکسازی شد."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/rate-limit/reset")
async def reset_rate_limit(request: Request):
    """Reset all active in-memory rate limiting sliding windows."""
    await verify_csrf_token_form(request)
    rate_limiter.reset_all()
    request.session["flash_success"] = "تمام محدودیت‌های نرخ مصرف (Rate Limiter) صفر شدند."
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)
