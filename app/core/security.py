import base64
import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# Configuration for cryptographic hashing
SALT_BYTES = 16
PBKDF2_ITERATIONS = 100_000


def utcnow_iso() -> str:
    """Return current UTC timestamp in ISO 8601 string format."""
    return datetime.now(timezone.utc).isoformat()


def generate_api_key(prefix: str = "sk-vllm-") -> Tuple[str, str, str]:
    """
    Generate a cryptographically secure random API key.
    Returns: (raw_key, key_prefix, key_hash)
    """
    random_part = secrets.token_urlsafe(32)
    raw_key = f"{prefix}{random_part}"
    key_prefix = raw_key[:12] + "..."
    key_hash = hash_key(raw_key)
    return raw_key, key_prefix, key_hash


def hash_key(key: str) -> str:
    """Hash raw key string deterministically for fast DB lookup (SHA-256)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a unique salt."""
    salt = os.urandom(SALT_BYTES)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    derived_b64 = base64.b64encode(derived).decode("ascii")
    return f"pbkdf2:sha256:{PBKDF2_ITERATIONS}${salt_b64}${derived_b64}"


def verify_password(password: str, stored_hash_or_plain: str) -> bool:
    """
    Timing-attack-safe password verification.
    Supports PBKDF2-HMAC-SHA256 hashes and falls back safely to plain comparison
    for passwords configured directly in .env.
    """
    if not stored_hash_or_plain or not password:
        return False

    # Check for PBKDF2 format: pbkdf2:sha256:<iters>$<salt>$<hash>
    if stored_hash_or_plain.startswith("pbkdf2:sha256:"):
        try:
            parts = stored_hash_or_plain.split("$")
            if len(parts) == 3:
                meta, salt_b64, derived_b64 = parts
                _, _, iters_str = meta.split(":")
                iterations = int(iters_str)
                salt = base64.b64decode(salt_b64)
                expected_derived = base64.b64decode(derived_b64)
                test_derived = hashlib.pbkdf2_hmac(
                    "sha256",
                    password.encode("utf-8"),
                    salt,
                    iterations,
                )
                return hmac.compare_digest(expected_derived, test_derived)
        except Exception:
            return False
        return False

    # Check for alternate PBKDF2 format: pbkdf2_sha256$<iters>$<salt>$<hash>
    if stored_hash_or_plain.startswith("pbkdf2_sha256$"):
        try:
            parts = stored_hash_or_plain.split("$")
            if len(parts) == 4:
                iterations = int(parts[1])
                salt = parts[2]
                expected_hash = parts[3]
                computed = hashlib.pbkdf2_hmac(
                    "sha256",
                    password.encode("utf-8"),
                    salt.encode("utf-8"),
                    iterations,
                ).hex()
                return hmac.compare_digest(computed, expected_hash)
        except Exception:
            return False
        return False

    # Fallback for plain-text configured password in .env (constant-time comparison)
    return secrets.compare_digest(password, stored_hash_or_plain.strip())


def verify_key_hash(raw_key: str, stored_hash: str) -> bool:
    """Verify raw API key matches stored SHA-256 hash using constant-time comparison."""
    if not raw_key or not stored_hash:
        return False
    computed = hash_key(raw_key)
    return hmac.compare_digest(computed, stored_hash)


def generate_csrf_token() -> str:
    """Generate a random CSRF token."""
    return secrets.token_urlsafe(32)


def verify_csrf_token(submitted_token: str, session_token: str) -> bool:
    """Constant-time validation of CSRF tokens."""
    if not submitted_token or not session_token:
        return False
    return hmac.compare_digest(submitted_token, session_token)


# ------------------------------------------------------------------------------
# Login Attempt Rate Limiter (Brute-force protection)
# ------------------------------------------------------------------------------
_login_failures: Dict[str, list[float]] = {}
MAX_LOGIN_FAILURES = 10
LOCKOUT_WINDOW_SECONDS = 300


def record_failed_login(ip: str) -> None:
    now = time.time()
    history = _login_failures.get(ip, [])
    history = [t for t in history if now - t < LOCKOUT_WINDOW_SECONDS]
    history.append(now)
    _login_failures[ip] = history
    _lazy_cleanup_login_failures(now)


def reset_failed_login(ip: str) -> None:
    _login_failures.pop(ip, None)


def is_ip_locked(ip: str) -> bool:
    now = time.time()
    history = _login_failures.get(ip, [])
    history = [t for t in history if now - t < LOCKOUT_WINDOW_SECONDS]
    if not history:
        _login_failures.pop(ip, None)
    else:
        _login_failures[ip] = history
    return len(history) >= MAX_LOGIN_FAILURES


def _lazy_cleanup_login_failures(now: float) -> None:
    if len(_login_failures) > 1000:
        for k, hist in list(_login_failures.items()):
            valid = [t for t in hist if now - t < LOCKOUT_WINDOW_SECONDS]
            if not valid:
                _login_failures.pop(k, None)
            else:
                _login_failures[k] = valid


def get_client_ip(request: Any) -> str:
    """
    Safely extract the client IP address from the request.
    Prevents header spoofing by only honoring X-Forwarded-For when connection
    comes from a local/trusted loopback proxy (127.0.0.1, ::1, or RFC1918 private network).
    """
    client_host = request.client.host if (hasattr(request, "client") and request.client) else "127.0.0.1"

    trusted_prefixes = (
        "127.",
        "10.",
        *(f"172.{octet}." for octet in range(16, 32)),
        "192.168.",
        "::1",
    )
    is_trusted = client_host in ("localhost", "::1") or any(client_host.startswith(p) for p in trusted_prefixes)

    if is_trusted and hasattr(request, "headers"):
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                return parts[0]
        real_ip = request.headers.get("x-real-ip")
        if real_ip:
            return real_ip.strip()

    return client_host


def validate_production_security(settings_obj: Any) -> List[str]:
    """
    Audit current configuration for security risks and return any warnings.
    """
    warnings = []
    default_secret = "convertor-vllm-super-secret-key-production-change-me"
    if getattr(settings_obj, "session_secret", "") == default_secret:
        warnings.append(
            "[SECURITY WARNING] SESSION_SECRET is set to the default hardcoded key! "
            "Please configure a cryptographically random SESSION_SECRET in .env."
        )

    weak_passwords = ("admin123456", "superadmin123456", "noc123456", "admin", "password", "12345678")
    if getattr(settings_obj, "superadmin_password", "") in weak_passwords:
        warnings.append(
            "[SECURITY WARNING] SUPERADMIN_PASSWORD is set to a default/weak password! "
            "Please configure a strong SUPERADMIN_PASSWORD in .env."
        )
    if getattr(settings_obj, "admin_password", "") in weak_passwords:
        warnings.append(
            "[SECURITY WARNING] ADMIN_PASSWORD is set to a default/weak password! "
            "Please configure a strong ADMIN_PASSWORD in .env."
        )
    if getattr(settings_obj, "temperature_password", "") in weak_passwords:
        warnings.append(
            "[SECURITY WARNING] TEMPERATURE_PASSWORD is set to a default/weak password! "
            "Please configure a strong TEMPERATURE_PASSWORD in .env."
        )

    if not getattr(settings_obj, "session_cookie_secure", False):
        warnings.append(
            "[SECURITY WARNING] SESSION_COOKIE_SECURE is disabled; enable it when serving over HTTPS."
        )

    if "*" in getattr(settings_obj, "cors_allow_origins", []):
        warnings.append(
            "[SECURITY WARNING] CORS_ALLOW_ORIGINS allows '*' (wildcard). Restrict to trusted origins in production."
        )

    return warnings
