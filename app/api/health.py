from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ..core.security import utcnow_iso
from ..db.session import get_db_connection
from ..services.vllm_client import get_vllm_client

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    summary="Full System Health Check",
    description="Check status of Convertot Gateway, SQLite database, and vLLM backend.",
)
async def health_check():
    db_ok = False
    try:
        with get_db_connection() as db:
            db.execute("SELECT 1")
            db_ok = True
    except Exception:
        db_ok = False

    vllm_ok = await get_vllm_client().check_health()
    all_healthy = db_ok and vllm_ok
    status_code = 200 if all_healthy else 503

    return JSONResponse(
        status_code=status_code,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "gateway": "online",
            "database": "connected" if db_ok else "unreachable",
            "vllm_backend": "connected" if vllm_ok else "unreachable",
            "timestamp": utcnow_iso(),
        },
    )


@router.get(
    "/health/live",
    summary="Gateway Liveness Check",
    description="Check if Gateway process and internal DB are responsive (used by Docker healthchecks).",
)
async def liveness_check():
    db_ok = False
    try:
        with get_db_connection() as db:
            db.execute("SELECT 1")
            db_ok = True
    except Exception:
        db_ok = False

    status_code = 200 if db_ok else 500
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "alive" if db_ok else "unhealthy",
            "gateway": "online",
            "database": "connected" if db_ok else "unreachable",
            "timestamp": utcnow_iso(),
        },
    )

