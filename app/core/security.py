import base64
import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timezone
from typing import Dict, Tuple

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
                if hmac.compare_digest(expected_derived, test_derived):
                    return True
        except Exception:
            pass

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
                if hmac.compare_digest(computed, expected_hash):
                    return True
        except Exception:
            pass

    # Fallback for plain-text configured password in .env (constant-time comparison)
    return secrets.compare_digest(password.strip(), stored_hash_or_plain.strip())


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
