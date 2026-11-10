from pathlib import Path
from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ...db.repositories.models import ModelRepository
from ...services.model_service import ModelService
from ..deps import (
    admin_required,
    get_or_create_csrf_token,
    superadmin_required,
    verify_csrf_token_form,
)

router = APIRouter(dependencies=[Depends(admin_required)])
templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


@router.get("/models-list", response_class=HTMLResponse)
async def list_models_page(request: Request):
    csrf_token = get_or_create_csrf_token(request)
    models = ModelRepository.list_all()
    return templates.TemplateResponse(
        request=request,
        name="admin_models.html",
        context={"request": request, "csrf_token": csrf_token, "models": models},
    )


@router.post("/models/sync", dependencies=[Depends(superadmin_required)])
async def sync_models_from_vllm(request: Request):
    await verify_csrf_token_form(request)
    await ModelService.sync_from_vllm(force=True)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/models/{model_id}/toggle", dependencies=[Depends(superadmin_required)])
async def toggle_model(request: Request, model_id: int):
    await verify_csrf_token_form(request)
    models = ModelRepository.list_all()
    target = next((m for m in models if m["id"] == model_id), None)
    if target:
        new_state = not bool(target["is_enabled"])
        ModelRepository.set_enabled(model_id, new_state)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)
