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
from ..deps import get_or_create_csrf_token, verify_csrf_token_form

router = APIRouter()
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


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
        request.session["admin_role"] = admin.get("role", "admin")
        request.session["csrf_token"] = generate_csrf_token()
        AdminUserRepository.record_login(admin["id"])
        if admin.get("role") == "network":
            return RedirectResponse(url="/temperature", status_code=status.HTTP_303_SEE_OTHER)
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

    # Fallback check against configured environment credentials (auto-seeds superadmin)
    valid_env_user = secrets.compare_digest(username.strip(), settings.admin_username)
    valid_env_pass = verify_password(password, settings.admin_password)

    if valid_env_user and valid_env_pass:
        db_admin = AdminUserRepository.get_by_username(settings.admin_username)
        if not db_admin:
            db_admin = AdminUserRepository.create(
                username=settings.admin_username,
                password=password,
                role="superadmin",
            )
        admin_id = db_admin["id"] if db_admin else 1
        admin_role = db_admin.get("role", "superadmin") if db_admin else "superadmin"

        reset_failed_login(client_ip)
        request.session.clear()
        request.session["admin"] = True
        request.session["admin_id"] = admin_id
        request.session["admin_username"] = settings.admin_username
        request.session["admin_role"] = admin_role
        request.session["csrf_token"] = generate_csrf_token()
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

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
