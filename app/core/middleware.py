import base64
import hashlib
import hmac
import json
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .exceptions import PayloadTooLargeException


class SecurityHeadersMiddleware:
    """
    Applies security-hardening HTTP headers to all incoming responses.
    Mitigates Clickjacking, MIME sniffing, Cross-Site Scripting, and credential leaks.
    """

    def __init__(
        self,
        app: ASGIApp,
        frame_options: str = "SAMEORIGIN",
        content_type_options: str = "nosniff",
        referrer_policy: str = "strict-origin-when-cross-origin",
        xss_protection: str = "1; mode=block",
        permissions_policy: str = "geolocation=(), camera=(), microphone=()",
    ):
        self.app = app
        self.headers = [
            ("x-frame-options", frame_options),
            ("x-content-type-options", content_type_options),
            ("referrer-policy", referrer_policy),
            ("x-xss-protection", xss_protection),
            ("permissions-policy", permissions_policy),
        ]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: dict) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for header_name, header_value in self.headers:
                    if header_name not in headers:
                        headers.append(header_name, header_value)
            await send(message)

        await self.app(scope, receive, send_wrapper)


class RequestBodyLimitMiddleware:
    """
    Middleware enforcing maximum request body payload size (DoS prevention).
    Rejects oversized requests with 413 Payload Too Large before allocating memory.
    Protects against both Content-Length declarations and chunked/streaming bypasses.
    """

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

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

        received_bytes = 0

        async def limited_receive() -> dict:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received_bytes += len(body)
                if received_bytes > self.max_bytes:
                    raise PayloadTooLargeException(self.max_bytes)
            return message

        await self.app(scope, limited_receive, send)


class FallbackSessionMiddleware:
    """
    Cryptographically secure fallback session middleware using HMAC-SHA256.
    Ensures HttpOnly and SameSite cookie attributes are strictly set.
    """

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
        sig = hmac.new(self.secret_key, data, hashlib.sha256).hexdigest().encode("ascii")
        return base64.urlsafe_b64encode(data + b"." + sig)

    def _unsign(self, token: bytes) -> bytes | None:
        try:
            decoded = base64.urlsafe_b64decode(token)
            data, sig = decoded.rsplit(b".", 1)
            expected_sig = hmac.new(self.secret_key, data, hashlib.sha256).hexdigest().encode("ascii")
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
                secure_flag = "; Secure" if self.https_only else ""
                if session_data:
                    raw = json.dumps(session_data).encode("utf-8")
                    signed_val = self._sign(raw).decode("utf-8")
                    headers.append(
                        "set-cookie",
                        f"{self.session_cookie}={signed_val}; Path=/; Max-Age={self.max_age}; SameSite={self.same_site}; HttpOnly{secure_flag}",
                    )
                elif self.session_cookie in connection.cookies:
                    headers.append(
                        "set-cookie",
                        f"{self.session_cookie}=; Path=/; Max-Age=0; HttpOnly{secure_flag}",
                    )
            await send(message)

        await self.app(scope, receive, send_wrapper)
