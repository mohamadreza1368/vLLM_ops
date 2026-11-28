import secrets
from pathlib import Path
from fastapi import APIRouter, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...config import settings
from ...core.security import (
    generate_csrf_token,
    get_client_ip,
    is_ip_locked,
    record_failed_login,
    reset_failed_login,
    verify_csrf_token,
    verify_password,
)
from ...core.templates import templates
from ..deps import get_or_create_csrf_token, verify_csrf_token_form

router = APIRouter()


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if request.session.get("admin"):
        if request.session.get("admin_role") == "network":
            return RedirectResponse(url="/temperature", status_code=status.HTTP_303_SEE_OTHER)
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

    csrf_token = get_or_create_csrf_token(request)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"request": request, "csrf_token": csrf_token, "error": None},
    )


@router.post("/login", response_class=HTMLResponse)
async def login_submit(
    request: Request,
    username: str = Form(default=""),
    password: str = Form(default=""),
    csrf_token: str = Form(default=""),
):
    client_ip = get_client_ip(request)

    # 1. Check IP lockout (brute-force defense)
    if is_ip_locked(client_ip):
        new_token = get_or_create_csrf_token(request)
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "request": request,
                "csrf_token": new_token,
                "error": "به دلیل تلاش‌های ناموفق مکرر، ورود موقتاً مسدود شده است. لطفاً ۵ دقیقه دیگر تلاش کنید.",
            },
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    # 2. CSRF Verification (graceful HTML fallback)
    session_csrf = str(request.session.get("csrf_token", ""))
    csrf_valid = verify_csrf_token(csrf_token, session_csrf) if session_csrf else False

    if not csrf_valid:
        new_token = generate_csrf_token()
        request.session["csrf_token"] = new_token
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "request": request,
                "csrf_token": new_token,
                "error": "توکن امنیتی منقضی شده است. لطفاً مجدداً تلاش فرمایید.",
            },
            status_code=status.HTTP_403_FORBIDDEN,
        )

    # 3. Credentials validation (Database Admin Users with environment fallback)
    from ...db.repositories.admin_users import AdminUserRepository

    admin = AdminUserRepository.authenticate(username, password)
    if admin:
        reset_failed_login(client_ip)
        request.session.clear()
        request.session["admin"] = True
        request.session["admin_id"] = admin["id"]
        request.session["admin_username"] = admin["username"]

        # Strictly enforce role based on system user definitions
        role = admin.get("role", "admin")
        if secrets.compare_digest(admin["username"], settings.superadmin_username):
            role = "superadmin"
        elif secrets.compare_digest(admin["username"], settings.admin_username):
            role = "admin"
        elif secrets.compare_digest(admin["username"], settings.temperature_username):
            role = "network"

        if admin.get("role") != role:
            AdminUserRepository.update_role(admin["id"], role)

        request.session["admin_role"] = role
        request.session["csrf_token"] = generate_csrf_token()
        AdminUserRepository.record_login(admin["id"])
        if role == "network":
            return RedirectResponse(url="/temperature", status_code=status.HTTP_303_SEE_OTHER)
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

    # Fallback check against configured environment credentials (auto-seeds superadmin, admin or temperature monitor)
    clean_user = username.strip()
    is_super = secrets.compare_digest(clean_user, settings.superadmin_username) and verify_password(password, settings.superadmin_password)
    is_admin = secrets.compare_digest(clean_user, settings.admin_username) and verify_password(password, settings.admin_password)
    is_temp = secrets.compare_digest(clean_user, settings.temperature_username) and verify_password(password, settings.temperature_password)

    if is_super or is_admin or is_temp:
        if is_super:
            matched_user = settings.superadmin_username
            matched_pass = settings.superadmin_password
            fallback_role = "superadmin"
        elif is_admin:
            matched_user = settings.admin_username
            matched_pass = settings.admin_password
            fallback_role = "admin"
        else:
            matched_user = settings.temperature_username
            matched_pass = settings.temperature_password
            fallback_role = "network"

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
        target_url = "/temperature" if admin_role == "network" else "/admin"
        return RedirectResponse(url=target_url, status_code=status.HTTP_303_SEE_OTHER)

    # 4. Failed login recording
    record_failed_login(client_ip)
    new_token = get_or_create_csrf_token(request)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "request": request,
            "csrf_token": new_token,
            "error": "نام کاربری یا رمز عبور اشتباه است.",
        },
        status_code=status.HTTP_401_UNAUTHORIZED,
    )


@router.post("/logout")
async def logout(request: Request):
    """Secure logout with CSRF protection to prevent unauthorized logout attacks."""
    session_csrf = str(request.session.get("csrf_token", ""))
    form = await request.form()
    submitted_token = form.get("csrf_token", "")
    if session_csrf and submitted_token:
        verify_csrf_token(str(submitted_token), session_csrf)

    request.session.clear()
    return RedirectResponse(url="/admin/login", status_code=status.HTTP_303_SEE_OTHER)
