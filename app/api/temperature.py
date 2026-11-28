import secrets
from pathlib import Path
from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..config import settings
from ..core.security import (
    generate_csrf_token,
    get_client_ip,
    is_ip_locked,
    record_failed_login,
    reset_failed_login,
    verify_csrf_token,
    verify_password,
)
from ..db.repositories.admin_users import AdminUserRepository
from ..core.templates import templates
from ..services.gpu_service import get_gpu_temperature
from .deps import get_or_create_csrf_token, temperature_viewer_required, verify_csrf_token_form

router = APIRouter(tags=["temperature"])


@router.get("/temperature", response_class=HTMLResponse)
async def temperature_page(request: Request, _: None = Depends(temperature_viewer_required)):
    """
    Dedicated minimal GPU Temperature Monitoring Dashboard for Network / Infrastructure / NOC teams.
    Strictly isolated: does NOT expose any models, API keys, request queues, tokens, or logs.
    """
    csrf_token = get_or_create_csrf_token(request)
    gpu_metrics = get_gpu_temperature()
    username = request.session.get("admin_username", "کاربر پایش")
    role = request.session.get("admin_role", "network")

    return templates.TemplateResponse(
        request=request,
        name="temperature.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "gpu_metrics": gpu_metrics,
            "username": username,
            "role": role,
        },
    )


@router.get("/temperature/api/live", response_class=JSONResponse)
async def temperature_live_api(request: Request, _: None = Depends(temperature_viewer_required)):
    """
    Lightweight, isolated live polling endpoint for the temperature gauge.
    Returns exclusively hardware temperature and device status (zero exposure of other system metrics).
    """
    gpu_metrics = get_gpu_temperature()
    return JSONResponse(
        content={
            "temperature": gpu_metrics.get("temperature"),
            "color": gpu_metrics.get("color", "#10b981"),
            "bg_color": gpu_metrics.get("bg_color", "rgba(16, 185, 129, 0.15)"),
            "label": gpu_metrics.get("label", "طبیعی"),
            "device_name": gpu_metrics.get("device_name", "NVIDIA GPU"),
            "available": gpu_metrics.get("available", False),
        }
    )


@router.get("/temperature/login", response_class=HTMLResponse)
async def temperature_login_page(request: Request):
    """Clean, focused login page tailored for Network / NOC monitoring personnel."""
    if request.session.get("admin"):
        return RedirectResponse(url="/temperature", status_code=status.HTTP_303_SEE_OTHER)

    csrf_token = get_or_create_csrf_token(request)
    return templates.TemplateResponse(
        request=request,
        name="temperature_login.html",
        context={"request": request, "csrf_token": csrf_token, "error": None},
    )


@router.post("/temperature/login", response_class=HTMLResponse)
async def temperature_login_submit(
    request: Request,
    username: str = Form(default=""),
    password: str = Form(default=""),
    csrf_token: str = Form(default=""),
):
    """Authenticate monitoring personnel with brute-force defense and CSRF protection."""
    client_ip = get_client_ip(request)

    # 1. IP Lockout check
    if is_ip_locked(client_ip):
        new_token = get_or_create_csrf_token(request)
        return templates.TemplateResponse(
            request=request,
            name="temperature_login.html",
            context={
                "request": request,
                "csrf_token": new_token,
                "error": "به دلیل تلاش‌های ناموفق مکرر، ورود موقتاً مسدود شده است. لطفاً ۵ دقیقه دیگر تلاش کنید.",
            },
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    # 2. CSRF check
    session_csrf = str(request.session.get("csrf_token", ""))
    csrf_valid = verify_csrf_token(csrf_token, session_csrf) if session_csrf else False
    if not csrf_valid:
        new_token = generate_csrf_token()
        request.session["csrf_token"] = new_token
        return templates.TemplateResponse(
            request=request,
            name="temperature_login.html",
            context={
                "request": request,
                "csrf_token": new_token,
                "error": "توکن امنیتی منقضی شده است. لطفاً صفحه را بازخوانی کنید.",
            },
            status_code=status.HTTP_403_FORBIDDEN,
        )

    # 3. Database Credentials Check
    admin_user = AdminUserRepository.authenticate(username, password)
    if admin_user:
        reset_failed_login(client_ip)
        request.session.clear()
        request.session["admin"] = True
        request.session["admin_id"] = admin_user["id"]
        request.session["admin_username"] = admin_user["username"]

        role = admin_user.get("role", "network")
        if secrets.compare_digest(admin_user["username"], settings.superadmin_username):
            role = "superadmin"
        elif secrets.compare_digest(admin_user["username"], settings.admin_username):
            role = "admin"
        elif secrets.compare_digest(admin_user["username"], settings.temperature_username):
            role = "network"

        if admin_user.get("role") != role:
            AdminUserRepository.update_role(admin_user["id"], role)

        request.session["admin_role"] = role
        request.session["csrf_token"] = generate_csrf_token()
        AdminUserRepository.record_login(admin_user["id"])
        return RedirectResponse(url="/temperature", status_code=status.HTTP_303_SEE_OTHER)

    # Fallback to configured environment credentials
    clean_user = username.strip()
    is_temp = secrets.compare_digest(clean_user, settings.temperature_username) and verify_password(password, settings.temperature_password)
    is_super = secrets.compare_digest(clean_user, settings.superadmin_username) and verify_password(password, settings.superadmin_password)
    is_admin = secrets.compare_digest(clean_user, settings.admin_username) and verify_password(password, settings.admin_password)
    if is_temp or is_super or is_admin:
        if is_temp:
            matched_user = settings.temperature_username
            matched_pass = settings.temperature_password
            fallback_role = "network"
        elif is_super:
            matched_user = settings.superadmin_username
            matched_pass = settings.superadmin_password
            fallback_role = "superadmin"
        else:
            matched_user = settings.admin_username
            matched_pass = settings.admin_password
            fallback_role = "admin"

        db_admin = AdminUserRepository.get_by_username(matched_user)
        if not db_admin:
            db_admin = AdminUserRepository.create(
                username=matched_user,
                password=matched_pass,
                role=fallback_role,
            )
        else:
            if db_admin.get("role") != fallback_role:
                AdminUserRepository.update_role(db_admin["id"], fallback_role)
            AdminUserRepository.update_password(db_admin["id"], matched_pass)

        admin_id = db_admin["id"] if db_admin else 1
        admin_role = fallback_role

        reset_failed_login(client_ip)
        request.session.clear()
        request.session["admin"] = True
        request.session["admin_id"] = admin_id
        request.session["admin_username"] = matched_user
        request.session["admin_role"] = admin_role
        request.session["csrf_token"] = generate_csrf_token()
        return RedirectResponse(url="/temperature", status_code=status.HTTP_303_SEE_OTHER)

    # 4. Failed login
    record_failed_login(client_ip)
    new_token = get_or_create_csrf_token(request)
    return templates.TemplateResponse(
        request=request,
        name="temperature_login.html",
        context={
            "request": request,
            "csrf_token": new_token,
            "error": "نام کاربری یا رمز عبور نامعتبر است.",
        },
        status_code=status.HTTP_401_UNAUTHORIZED,
    )


@router.post("/temperature/logout")
async def temperature_logout(request: Request):
    """Log out monitoring user and redirect to login page."""
    session_csrf = str(request.session.get("csrf_token", ""))
    form = await request.form()
    submitted_token = form.get("csrf_token", "")
    if session_csrf and submitted_token:
        verify_csrf_token(str(submitted_token), session_csrf)

    request.session.clear()
    return RedirectResponse(url="/temperature/login", status_code=status.HTTP_303_SEE_OTHER)
