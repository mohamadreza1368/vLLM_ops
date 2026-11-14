import re
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...db.repositories.admin_users import AdminUserRepository
from ..deps import get_or_create_csrf_token, superadmin_required, verify_csrf_token_form

router = APIRouter(dependencies=[Depends(superadmin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


@router.get("/admins", response_class=HTMLResponse)
async def list_admins_page(request: Request):
    """Render admin user management page (Super Admin only)."""
    csrf_token = get_or_create_csrf_token(request)
    admins = AdminUserRepository.list_all()
    current_admin_id = request.session.get("admin_id")

    return templates.TemplateResponse(
        request=request,
        name="admin_users.html",
        context={
            "request": request,
            "csrf_token": csrf_token,
            "admins": admins,
            "admin_users": admins,
            "current_admin_id": current_admin_id,
            "msg": request.session.pop("flash_success", None),
            "error": request.session.pop("flash_error", None),
        },
    )


@router.post("/admins")
async def create_admin(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    role: str = Form("admin"),
):
    """Create a new administrator with role assignment ('admin' or 'superadmin')."""
    await verify_csrf_token_form(request)

    clean_user = username.strip()
    if not clean_user or not re.match(r"^[\w\-\.]{3,32}$", clean_user):
        request.session["flash_error"] = "نام کاربری نامعتبر است (باید بین ۳ تا ۳۲ کاراکتر شامل حروف، اعداد یا خط تیره باشد)."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    if len(password) < 6:
        request.session["flash_error"] = "رمز عبور باید حداقل ۶ کاراکتر باشد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    role_clean = role.strip().lower()
    if role_clean == "superadmin":
        clean_role = "superadmin"
        role_label = "مدیر ارشد (Super Admin)"
    elif role_clean == "network":
        clean_role = "network"
        role_label = "پایش شبکه (Network Monitor - اختصاصی دما)"
    else:
        clean_role = "admin"
        role_label = "مدیر عادی (Admin)"

    existing = AdminUserRepository.get_by_username(clean_user)
    if existing:
        request.session["flash_error"] = f"نام کاربری «{clean_user}» قبلاً ثبت شده است."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    AdminUserRepository.create(
        username=clean_user,
        password=password,
        role=clean_role,
        is_active=True,
    )
    request.session["flash_success"] = f"حساب کاربری «{clean_user}» با نقش {role_label} با موفقیت ایجاد شد."
    return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/admins/{admin_id}/role")
async def update_admin_role(
    request: Request,
    admin_id: int,
    role: str = Form(...),
):
    """Update role between 'admin' and 'superadmin'."""
    await verify_csrf_token_form(request)

    current_id = request.session.get("admin_id")
    target = AdminUserRepository.get_by_id(admin_id)
    if not target:
        request.session["flash_error"] = "مدیر مورد نظر یافت نشد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    role_clean = role.strip().lower()
    if role_clean == "superadmin":
        new_role = "superadmin"
    elif role_clean == "network":
        new_role = "network"
    else:
        new_role = "admin"

    # Prevent demoting oneself if you are the current superadmin
    if admin_id == current_id and new_role != "superadmin":
        request.session["flash_error"] = "شما نمی‌توانید نقش حساب فعال خود را از مدیر ارشد کاهش دهید."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    # Prevent demoting the last remaining active superadmin
    if target["role"] == "superadmin" and new_role != "superadmin":
        if AdminUserRepository.count_superadmins() <= 1:
            request.session["flash_error"] = "امکان کاهش نقش وجود ندارد؛ حداقل یک مدیر ارشد فعال در سیستم الزامی است."
            return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    AdminUserRepository.update_role(admin_id, new_role)
    request.session["flash_success"] = f"نقش مدیر «{target['username']}» به روز شد."
    return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/admins/{admin_id}/password")
async def update_admin_password(
    request: Request,
    admin_id: int,
    new_password: str = Form(...),
):
    """Reset administrator password."""
    await verify_csrf_token_form(request)

    target = AdminUserRepository.get_by_id(admin_id)
    if not target:
        request.session["flash_error"] = "مدیر مورد نظر یافت نشد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    if len(new_password) < 6:
        request.session["flash_error"] = "رمز عبور جدید باید حداقل ۶ کاراکتر باشد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    AdminUserRepository.update_password(admin_id, new_password)
    request.session["flash_success"] = f"رمز عبور مدیر «{target['username']}» با موفقیت تغییر یافت."
    return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/admins/{admin_id}/toggle")
async def toggle_admin_status(
    request: Request,
    admin_id: int,
):
    """Activate or deactivate administrator account."""
    await verify_csrf_token_form(request)

    current_id = request.session.get("admin_id")
    if admin_id == current_id:
        request.session["flash_error"] = "شما نمی‌توانید حساب جاری خود را غیرفعال کنید."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    target = AdminUserRepository.get_by_id(admin_id)
    if not target:
        request.session["flash_error"] = "مدیر مورد نظر یافت نشد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    if target["role"] == "superadmin" and target["is_active"] and AdminUserRepository.count_superadmins() <= 1:
        request.session["flash_error"] = "امکان غیرفعال کردن آخرین مدیر ارشد فعال سیستم وجود ندارد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    AdminUserRepository.toggle_active(admin_id)
    new_status = "غیرفعال" if target["is_active"] else "فعال"
    request.session["flash_success"] = f"وضعیت مدیر «{target['username']}» به {new_status} تغییر یافت."
    return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/admins/{admin_id}/delete")
async def delete_admin(
    request: Request,
    admin_id: int,
):
    """Permanently delete an administrator account."""
    await verify_csrf_token_form(request)

    current_id = request.session.get("admin_id")
    if admin_id == current_id:
        request.session["flash_error"] = "شما نمی‌توانید حساب کاربری فعال خود را حذف کنید."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    target = AdminUserRepository.get_by_id(admin_id)
    if not target:
        request.session["flash_error"] = "مدیر مورد نظر یافت نشد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    if target["role"] == "superadmin" and AdminUserRepository.count_superadmins() <= 1:
        request.session["flash_error"] = "امکان حذف آخرین مدیر ارشد سیستم وجود ندارد."
        return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)

    AdminUserRepository.delete(admin_id)
    request.session["flash_success"] = f"حساب مدیر «{target['username']}» با موفقیت حذف گردید."
    return RedirectResponse(url="/admin/admins", status_code=status.HTTP_303_SEE_OTHER)
