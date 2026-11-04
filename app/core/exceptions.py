from typing import Any, Dict, Optional
from fastapi import Request
from fastapi.responses import JSONResponse


class OpenAIException(Exception):
    """
    Standard OpenAI-compliant HTTP exception.
    Renders standard error payloads: {"error": {"message": "...", "type": "...", "code": "..."}}
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str = "invalid_request_error",
        code: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
    ):
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.headers = headers or {}
        super().__init__(message)

    def to_dict(self) -> Dict[str, Any]:
        err: Dict[str, Any] = {
            "message": self.message,
            "type": self.error_type,
        }
        if self.code:
            err["code"] = self.code
        return {"error": err}


class AuthenticationException(OpenAIException):
    def __init__(self, message: str = "Invalid or missing Bearer API key."):
        super().__init__(
            status_code=401,
            message=message,
            error_type="authentication_error",
            code="invalid_api_key",
        )


class RateLimitExceededException(OpenAIException):
    def __init__(self, rpm_limit: int, retry_after: int = 1):
        super().__init__(
            status_code=429,
            message=f"Rate limit exceeded. Maximum allowed is {rpm_limit} requests per minute (RPM).",
            error_type="requests",
            code="rate_limit_exceeded",
            headers={
                "Retry-After": str(max(1, retry_after)),
                "X-RateLimit-Limit-RPM": str(rpm_limit),
            },
        )


class QuotaExceededException(OpenAIException):
    def __init__(self, message: str = "You have exceeded your assigned token quota."):
        super().__init__(
            status_code=429,
            message=message,
            error_type="insufficient_quota",
            code="quota_exceeded",
        )


class ModelNotAllowedException(OpenAIException):
    def __init__(self, model_name: str):
        super().__init__(
            status_code=403,
            message=f"Access denied: This API key is not authorized to use model '{model_name}'.",
            error_type="permission_denied",
            code="model_not_allowed",
        )


class VLLMConnectionException(OpenAIException):
    def __init__(self, detail: str):
        super().__init__(
            status_code=502,
            message=f"vLLM Backend Error: {detail}",
            error_type="server_error",
            code="vllm_backend_unreachable",
        )


class PayloadTooLargeException(OpenAIException):
    def __init__(self, max_bytes: int):
        super().__init__(
            status_code=413,
            message=f"Payload too large. Maximum allowed size is {max_bytes // (1024 * 1024)} MB.",
            error_type="invalid_request_error",
            code="payload_too_large",
        )


async def openai_exception_handler(request: Request, exc: OpenAIException) -> JSONResponse:
    """FastAPI global exception handler formatting all custom exceptions into OpenAI spec."""
    if exc.status_code >= 500:
        import logging
        logging.error(f"[Gateway Error {exc.status_code}] {exc.message}")
    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_dict(),
        headers=exc.headers,
    )
