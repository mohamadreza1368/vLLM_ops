import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import ClientDisconnect

try:
    from starlette.middleware.sessions import SessionMiddleware
except ImportError:
    from .core.middleware import FallbackSessionMiddleware as SessionMiddleware

from .api.admin.router import admin_router
from .api.health import router as health_router
from .api.temperature import router as temperature_router
from .api.user_dashboard import router as user_dashboard_router
from .api.v1.router import v1_router
from .config import settings
from .core.exceptions import OpenAIException, openai_exception_handler
from .core.middleware import RequestBodyLimitMiddleware, SecurityHeadersMiddleware
from .core.security import validate_production_security
from .db.migrations import init_db
from .db.session import get_db_connection
from .db.repositories.api_keys import ApiKeyRepository
from .services.model_service import ModelService
from .services.vllm_client import (
    close_all_vllm_clients,
    get_vllm_client,
    start_all_vllm_clients,
    wait_for_vllm_ready,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for database initialization and persistent clients."""
    # 1. Audit security configuration
    warnings = validate_production_security(settings)
    for w in warnings:
        logger.warning(w)

    # 2. Initialize database schema & safe migrations
    init_db()

    # 3. Start persistent vLLM client connection pools
    await start_all_vllm_clients()

    # 4. Wait for vLLM model engine to finish loading (if configured)
    if settings.wait_for_vllm_ready:
        logger.info(
            f"[Convertor vLLM] Startup sequencing: Waiting up to {settings.wait_for_vllm_timeout}s for vLLM backend at {settings.vllm_base_url} to be 100% ready..."
        )
        is_ready = await wait_for_vllm_ready(timeout=settings.wait_for_vllm_timeout)
        if is_ready:
            logger.info("[Convertor vLLM] vLLM backend is healthy and fully loaded. Opening Gateway to traffic.")
        else:
            logger.warning(
                f"[Convertor vLLM] vLLM backend did not become healthy within {settings.wait_for_vllm_timeout}s timeout. Starting Gateway in degraded mode."
            )

    # 5. Synchronize model catalog from backend
    try:
        await ModelService.sync_from_vllm(force=True)
    except Exception as exc:
        logger.debug(f"[Convertor vLLM] Initial model sync note: {exc}")

    # 6. Initialize GPU hardware telemetry
    try:
        from .services.gpu_service import get_gpu_temperature
        gpu_init = get_gpu_temperature()
        if gpu_init.get("available"):
            logger.info(f"[Convertor vLLM] GPU Telemetry initialized: {gpu_init.get('temperature')}°C ({gpu_init.get('gpus')})")
        else:
            logger.debug(f"[Convertor vLLM] GPU Telemetry note: Direct GPU telemetry not yet detected ({gpu_init.get('label_en')})")
    except Exception as exc:
        logger.debug(f"[Convertor vLLM] GPU Telemetry startup note: {exc}")

    yield

    # Gracefully close connection pools on shutdown
    await close_all_vllm_clients()


def create_app() -> FastAPI:
    """FastAPI Application Factory for Convertor vLLM Gateway."""
    application = FastAPI(
        title="Convertor - vLLM OpenAI Gateway",
        description="High-performance, modular OpenAI-compatible API Gateway for vLLM models with API Key governance, Token Quotas, Rate Limiting, and Prometheus Metrics.",
        version="3.1.0",
        lifespan=lifespan,
    )

    # 1. Security Headers Hardening Middleware (Clickjacking, MIME-sniffing, XSS defense)
    application.add_middleware(SecurityHeadersMiddleware)

    # 2. CORS Middleware (allows integration with web-based LLM frontends)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials="*" not in settings.cors_allow_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 3. Request Body Size Limiting (DoS prevention)
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=settings.max_request_body_bytes,
    )

    # 4. Session Middleware for Admin Dashboard (HttpOnly, SameSite, long-lived)
    application.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret,
        max_age=settings.session_max_age,
        same_site="lax",
        https_only=settings.session_cookie_secure,
    )

    # 5. Standard Exception Handlers
    application.add_exception_handler(OpenAIException, openai_exception_handler)

    @application.exception_handler(ClientDisconnect)
    async def client_disconnect_handler(request: Request, exc: ClientDisconnect):
        logger.debug(f"[Convertor vLLM] Client disconnected while processing {request.method} {request.url.path}")
        return Response(status_code=499, content="Client Closed Request")

    # 6. Mount Static Files
    static_dir = Path(__file__).resolve().parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # 7. Mount Route Controllers
    application.include_router(health_router)
    application.include_router(v1_router)
    application.include_router(admin_router)
    application.include_router(user_dashboard_router)
    application.include_router(temperature_router)

    return application


app = create_app()

# Helpers & Backward Compatibility
connect = get_db_connection


def create_api_key(user_name: str, rpm_limit: int = 60) -> str:
    raw_key, _ = ApiKeyRepository.create(user_name, rpm_limit)
    return raw_key


vllm = get_vllm_client()
