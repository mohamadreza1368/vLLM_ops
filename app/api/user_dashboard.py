from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path

from ..services.vllm_client import get_all_backends_status

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


@router.get("/dashboard", response_class=HTMLResponse, tags=["User Dashboard"])
async def user_dashboard(request: Request):
    """
    Public dashboard for users to check their API Key token usage and discover active models.
    Instant HTML render (<5ms) using non-blocking cached telemetry.
    """
    backends = await get_all_backends_status(wait_for_probe=False)
    return templates.TemplateResponse(
        request=request,
        name="user_dashboard.html",
        context={"request": request, "backends": backends},
    )


@router.get("/api/public/models-status", response_class=JSONResponse, tags=["User Dashboard"])
async def public_models_status():
    """
    Live model availability status for user dashboard dropdown/selector.
    """
    backends = await get_all_backends_status(wait_for_probe=True)
    return {"backends": backends}

