import base64
import hashlib
import hmac
import json
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

try:
    from starlette.middleware.sessions import SessionMiddleware
except ImportError:
    class SessionMiddleware:
        """Lightweight fallback session middleware using HMAC-SHA256."""

        def __init__(
            self,
            app: ASGIApp,
            secret_key: str,
            session_cookie: str = "session",
            max_age: int = 14 * 24 * 3600,
            same_site: str = "lax",
            https_only: bool = False,
        ):
            self.app = app
            self.secret_key = secret_key.encode("utf-8")
            self.session_cookie = session_cookie
            self.max_age = max_age
            self.same_site = same_site
            self.https_only = https_only

        def _sign(self, data: bytes) -> bytes:
            sig = hmac.new(self.secret_key, data, hashlib.sha256).digest()
            return base64.urlsafe_b64encode(data + b"." + sig)

        def _unsign(self, token: bytes) -> bytes | None:
            try:
                decoded = base64.urlsafe_b64decode(token)
                data, sig = decoded.rsplit(b".", 1)
                expected_sig = hmac.new(self.secret_key, data, hashlib.sha256).digest()
                if hmac.compare_digest(sig, expected_sig):
                    return data
            except Exception:
                pass
            return None

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] not in ("http", "websocket"):
                await self.app(scope, receive, send)
                return

            from starlette.requests import HTTPConnection

            connection = HTTPConnection(scope)
            session_data = {}
            if self.session_cookie in connection.cookies:
                raw_cookie = connection.cookies[self.session_cookie].encode("utf-8")
                unsigned = self._unsign(raw_cookie)
                if unsigned:
                    try:
                        session_data = json.loads(unsigned.decode("utf-8"))
                    except Exception:
                        session_data = {}

            scope["session"] = session_data

            async def send_wrapper(message: dict) -> None:
                if message["type"] == "http.response.start":
                    headers = MutableHeaders(scope=message)
                    if session_data:
                        raw = json.dumps(session_data).encode("utf-8")
                        signed_val = self._sign(raw).decode("utf-8")
                        headers.append(
                            "set-cookie",
                            f"{self.session_cookie}={signed_val}; Path=/; Max-Age={self.max_age}; SameSite={self.same_site}",
                        )
                    elif self.session_cookie in connection.cookies:
                        headers.append(
                            "set-cookie",
                            f"{self.session_cookie}=; Path=/; Max-Age=0",
                        )
                await send(message)

            await self.app(scope, receive, send_wrapper)


from .api.admin.router import admin_router
from .api.health import router as health_router
from .api.v1.router import v1_router
from .config import settings
from .core.exceptions import OpenAIException, openai_exception_handler
from .db.migrations import init_db
from .db.session import get_db_connection
from .db.repositories.api_keys import ApiKeyRepository
from .services.model_service import ModelService
from .services.vllm_client import close_all_vllm_clients, get_vllm_client, start_all_vllm_clients


class RequestBodyLimitMiddleware:
    """Middleware enforcing maximum request body payload size (DoS prevention)."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = dict(scope.get("headers", []))
            content_length = headers.get(b"content-length")
            if content_length:
                try:
                    if int(content_length) > self.max_bytes:
                        response = JSONResponse(
                            {
                                "error": {
                                    "message": f"Payload too large. Maximum allowed size is {self.max_bytes // (1024 * 1024)} MB.",
                                    "type": "invalid_request_error",
                                    "code": "payload_too_large",
                                }
                            },
                            status_code=413,
                        )
                        await response(scope, receive, send)
                        return
                except ValueError:
                    pass

        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for database initialization and persistent clients."""
    init_db()

    await start_all_vllm_clients()

    try:
        await ModelService.sync_from_vllm(force=True)
    except Exception as exc:
        print(f"[Convertot vLLM] Initial model sync note: {exc}")

    try:
        from .services.gpu_service import get_gpu_temperature
        gpu_init = get_gpu_temperature()
        if gpu_init.get("available"):
            print(f"[Convertot vLLM] GPU Telemetry initialized: {gpu_init.get('temperature')}°C ({gpu_init.get('gpus')})")
        else:
            print(f"[Convertot vLLM] GPU Telemetry note: Direct GPU telemetry not yet detected ({gpu_init.get('label_en')})")
    except Exception as exc:
        print(f"[Convertot vLLM] GPU Telemetry startup note: {exc}")

    yield

    await close_all_vllm_clients()


def create_app() -> FastAPI:
    """FastAPI Application Factory for Convertot vLLM Gateway."""
    application = FastAPI(
        title="Convertot - vLLM OpenAI Gateway",
        description="High-performance, OpenAI-compatible API Gateway for vLLM models with API Key governance, Token Quotas, Rate Limiting, and Prometheus Metrics.",
        version="3.0.0",
        lifespan=lifespan,
    )

    # 1. Request Body Size Limiting (DoS prevention)
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=settings.max_request_body_bytes,
    )

    # 2. Session Middleware for Admin Dashboard (Long-lived session)
    application.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret,
        max_age=settings.session_max_age,
        same_site="lax",
        https_only=False,
    )


    # 3. Standard OpenAI Exception Handling
    application.add_exception_handler(OpenAIException, openai_exception_handler)

    # 4. Mount Static Files
    static_dir = Path(__file__).resolve().parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # 5. Mount Route Controllers
    from .api.user_dashboard import router as user_dashboard_router
    
    application.include_router(health_router)
    application.include_router(v1_router)
    application.include_router(admin_router)
    application.include_router(user_dashboard_router)

    return application


app = create_app()

# Helpers
connect = get_db_connection


def create_api_key(user_name: str, rpm_limit: int = 60) -> str:
    raw_key, _ = ApiKeyRepository.create(user_name, rpm_limit)
    return raw_key


vllm = get_vllm_client()
