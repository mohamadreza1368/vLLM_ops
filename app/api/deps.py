from fastapi import Header, HTTPException, Request, status
from starlette.requests import ClientDisconnect

from ..config import settings
from ..core.metadata_cache import metadata_cache
from ..core.exceptions import (
    AuthenticationException,
    QuotaExceededException,
    RateLimitExceededException,
)
from ..core.rate_limiter import dashboard_rate_limiter, rate_limiter
from ..core.security import (
    generate_csrf_token,
    hash_key,
    utcnow_iso,
    verify_csrf_token,
    verify_key_hash,
)
from ..db.repositories.api_keys import ApiKeyRepository


class AuthKey(int):
    """
    Integer subclass representing authenticated API key ID,
    with attached user metadata including priority (1=VIP head-of-line, 2=Normal)
    and per-key cache controls (enable_prompt_cache, enable_semantic_cache).
    """
    key_id: int
    user_name: str
    priority: int
    tokens_used: int
    daily_tokens_used: int
    enable_prompt_cache: bool
    enable_semantic_cache: bool

    def __new__(
        cls,
        key_id: int,
        user_name: str = "",
        priority: int = 2,
        tokens_used: int = 0,
        daily_tokens_used: int = 0,
        enable_prompt_cache: bool = True,
        enable_semantic_cache: bool = True,
    ):
        obj = super().__new__(cls, key_id)
        obj.key_id = key_id
        obj.user_name = user_name
        obj.priority = 1 if priority == 1 else 2
        obj.tokens_used = tokens_used
        obj.daily_tokens_used = daily_tokens_used
        obj.enable_prompt_cache = bool(enable_prompt_cache)
        obj.enable_semantic_cache = bool(enable_semantic_cache)
        return obj


def authenticate_api_key(
    authorization: str | None = None,
    check_quota: bool = True,
    check_rate_limit: bool = True,
) -> AuthKey:
    """
    Authenticate incoming API requests using Bearer token,
    verify active status, expiration date, token quota (if check_quota=True), and enforce rate limiting (if check_rate_limit=True).
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise AuthenticationException("Missing or malformed Bearer API key in Authorization header.")

    raw_token = authorization[7:].strip()
    if not raw_token:
        raise AuthenticationException("Empty API key provided.")

    # Check if client accidentally provided a truncated key prefix from admin UI table
    if raw_token.endswith("...") or (len(raw_token) <= 18 and raw_token.startswith("sk-vllm-")):
        raise AuthenticationException(
            f"You provided a truncated key prefix ('{raw_token}'). "
            "Full secret API keys are 48 characters long and shown only once when generated or rotated. "
            "Please use the Rotate button in the admin dashboard to generate a new full secret key."
        )

    hashed = hash_key(raw_token)
    row = None
    if settings.enable_metadata_cache:
        row = metadata_cache.get_api_key(hashed)

    if row is None:
        db_row = ApiKeyRepository.get_by_hash(hashed)
        if db_row:
            row = dict(db_row)
            if settings.enable_metadata_cache:
                metadata_cache.set_api_key(hashed, row, ttl=settings.metadata_cache_ttl)

    if not row:
        raise AuthenticationException("Invalid API key provided. The key does not exist or has been deleted.")

    if not row["is_active"]:
        raise AuthenticationException("API key is currently disabled/inactive. Please enable it in the admin dashboard.")

    if not verify_key_hash(raw_token, row["key_hash"]):
        raise AuthenticationException("Invalid, inactive, or revoked API key.")

    # 1. Verify Key Expiration
    expires_at = row["expires_at"]
    if expires_at and str(expires_at) < utcnow_iso():
        raise AuthenticationException("API key has expired.")

    # 2. Verify Token Quotas (Daily & Total) if requested
    now_iso = utcnow_iso()
    today_utc = now_iso[:10]

    daily_tokens_limit = row["daily_tokens_limit"]
    daily_reset_date = row["daily_reset_date"]
    effective_daily_used = 0 if daily_reset_date != today_utc else row["daily_tokens_used"]
    tokens_used = row["tokens_used"]
    total_tokens_limit = row["total_tokens_limit"]

    if check_quota:
        # Daily Token Quota Check
        if daily_tokens_limit and daily_tokens_limit > 0 and effective_daily_used >= daily_tokens_limit:
            raise QuotaExceededException(
                f"Daily token quota exceeded ({effective_daily_used:,} / {daily_tokens_limit:,} tokens used today)."
            )

        # Total Token Quota Check
        if total_tokens_limit and total_tokens_limit > 0 and tokens_used >= total_tokens_limit:
            raise QuotaExceededException(
                f"Total token quota exceeded ({tokens_used:,} / {total_tokens_limit:,} tokens used)."
            )

    key_id = row["id"]
    user_name = row["user_name"]
    raw_p = row["priority"] if "priority" in row.keys() else 2
    priority = 1 if raw_p == 1 else 2
    rpm_limit = row["rpm_limit"]

    # 3. High-speed in-memory rate limit verification (RPM) - Only for inference calls
    if check_rate_limit:
        allowed, remaining, retry_after = rate_limiter.check_and_consume(key_id, rpm_limit)
        if not allowed:
            raise RateLimitExceededException(rpm_limit=rpm_limit, retry_after=retry_after)

    return AuthKey(
        key_id=key_id, 
        user_name=user_name, 
        priority=priority,
        tokens_used=tokens_used,
        daily_tokens_used=effective_daily_used,
        enable_prompt_cache=bool(row.get("enable_prompt_cache", 1)),
        enable_semantic_cache=bool(row.get("enable_semantic_cache", 1)),
    )


def require_api_key(authorization: str | None = Header(default=None)) -> AuthKey:
    """Standard API authentication with quota and rate limit checks (for chat completions)."""
    return authenticate_api_key(authorization=authorization, check_quota=True, check_rate_limit=True)


def require_api_key_for_usage(authorization: str | None = Header(default=None)) -> AuthKey:
    """
    API authentication for usage and dashboard checks:
    - Never blocks on exhausted token quotas (allows inspecting usage anytime).
    - Completely isolated from inference rate limiting (never consumes inference RPM).
    - Protected by a dedicated, generous dashboard rate limiter (120 RPM).
    """
    auth_key = authenticate_api_key(authorization=authorization, check_quota=False, check_rate_limit=False)
    allowed, remaining, retry_after = dashboard_rate_limiter.check_and_consume(auth_key.key_id, rpm_limit=120)
    if not allowed:
        raise RateLimitExceededException(rpm_limit=120, retry_after=retry_after)
    return auth_key


def admin_required(request: Request) -> None:
    """Dependency ensuring admin session is active, otherwise redirects to login.
    Network monitor users are strictly restricted to /temperature.
    """
    if not request.session.get("admin"):
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/admin/login"},
        )
    role = request.session.get("admin_role", "admin")
    if role == "network":
        accept_header = request.headers.get("accept", "")
        if "application/json" in accept_header:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: Network monitor users are only permitted to access the temperature page (/temperature).",
            )
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/temperature"},
        )


def temperature_viewer_required(request: Request) -> None:
    """Dependency ensuring user is logged in with access to the temperature monitoring page."""
    if not request.session.get("admin"):
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/temperature/login"},
        )
    role = request.session.get("admin_role", "admin")
    if role not in ("superadmin", "admin", "network"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Your account does not have permission to access temperature monitoring.",
        )


def superadmin_required(request: Request) -> None:
    """Dependency ensuring active session has Super Admin privileges."""
    admin_required(request)
    role = request.session.get("admin_role", "admin")
    if role != "superadmin":
        accept_header = request.headers.get("accept", "")
        if "application/json" in accept_header:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: This action is restricted to Super Admin users only.",
            )
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/admin?error=superadmin_required"},
        )


def get_or_create_csrf_token(request: Request) -> str:
    """Ensure a CSRF token exists in the session and return it."""
    token = request.session.get("csrf_token")
    if not token:
        token = generate_csrf_token()
        request.session["csrf_token"] = token
    return token


async def verify_csrf_token_form(request: Request) -> None:
    """Validate CSRF token submitted in form data against session token."""
    session_token = request.session.get("csrf_token")
    try:
        form = await request.form()
    except ClientDisconnect:
        raise HTTPException(
            status_code=499,
            detail="Client disconnected before form payload was received.",
        )
    form_token = form.get("csrf_token")

    if not verify_csrf_token(str(form_token or ""), str(session_token or "")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Security error: Invalid or expired CSRF token. Please refresh the page.",
        )
