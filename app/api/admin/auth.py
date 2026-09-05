from pathlib import Path
from fastapi import APIRouter, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...config import settings
from ...core.security import (
    is_ip_locked,
    record_failed_login,
    reset_failed_login,
)
from ..deps import get_or_create_csrf_token, verify_csrf_token_form

router = APIRouter()
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if request.session.get("admin"):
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
    username: str = Form(...),
    password: str = Form(...),
):
    await verify_csrf_token_form(request)

    client_ip = request.client.host if request.client else "unknown"
    if is_ip_locked(client_ip):
        csrf_token = get_or_create_csrf_token(request)
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "request": request,
                "csrf_token": csrf_token,
                "error": "Too many failed login attempts. IP temporarily locked. Please try again in 5 minutes.",
            },
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    # Verify credentials
    valid_user = (username == settings.admin_username)
    valid_pass = (password == settings.admin_password)

    if valid_user and valid_pass:
        reset_failed_login(client_ip)
        request.session["admin"] = True
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)

    record_failed_login(client_ip)
    csrf_token = get_or_create_csrf_token(request)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "error": "Invalid username or password.",
        },
        status_code=status.HTTP_401_UNAUTHORIZED,
    )


@router.post("/logout")
@router.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/admin/login", status_code=status.HTTP_303_SEE_OTHER)
