import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from ...core.security import generate_api_key, utcnow_iso
from ...core.metadata_cache import metadata_cache
from ..session import get_db_connection


class ApiKeyRepository:
    """Repository managing API Keys, permissions, and quota state."""

    @staticmethod
    def create(
        user_name: str,
        rpm_limit: int = 60,
        expires_at: Optional[str] = None,
        total_tokens_limit: int = 0,
        daily_tokens_limit: int = 0,
        priority: int = 2,
        log_requests: int = 1,
        enable_prompt_cache: int = 1,
        enable_semantic_cache: int = 1,
        db_path: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate and store a new API Key with cache controls."""
        raw_key, key_prefix, key_hash = generate_api_key(prefix="sk-vllm-")
        now = utcnow_iso()
        today = now[:10]

        with get_db_connection(db_path) as db:
            cursor = db.execute(
                """
                INSERT INTO api_keys (
                    user_name, key_prefix, key_hash, is_active, rpm_limit,
                    total_tokens_limit, tokens_used, daily_tokens_limit, daily_tokens_used,
                    daily_reset_date, expires_at, priority, log_requests,
                    enable_prompt_cache, enable_semantic_cache, created_at
                )
                VALUES (?, ?, ?, 1, ?, ?, 0, ?, 0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_name,
                    key_prefix,
                    key_hash,
                    rpm_limit,
                    total_tokens_limit,
                    daily_tokens_limit,
                    today,
                    expires_at,
                    priority,
                    1 if log_requests else 0,
                    1 if enable_prompt_cache else 0,
                    1 if enable_semantic_cache else 0,
                    now,
                ),
            )
            key_id = cursor.lastrowid
            row = db.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            return raw_key, dict(row) if row else {}

    @staticmethod
    def get_by_id(key_id: int, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()

    @staticmethod
    def get_by_hash(key_hash: str, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute("SELECT * FROM api_keys WHERE key_hash = ?", (key_hash,)).fetchone()

    @staticmethod
    def list_all(db_path: Optional[str] = None) -> List[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute("SELECT * FROM api_keys ORDER BY id DESC").fetchall()

    @staticmethod
    def list_all_with_stats(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all API keys with aggregated request count and normalized daily usage."""
        today_utc = utcnow_iso()[:10]
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT
                    k.id,
                    k.user_name,
                    k.key_prefix,
                    k.is_active,
                    k.rpm_limit,
                    k.total_tokens_limit,
                    k.tokens_used,
                    k.daily_tokens_limit,
                    k.daily_tokens_used,
                    k.daily_reset_date,
                    k.expires_at,
                    k.priority,
                    COALESCE(k.log_requests, 1) AS log_requests,
                    COALESCE(k.enable_prompt_cache, 1) AS enable_prompt_cache,
                    COALESCE(k.enable_semantic_cache, 1) AS enable_semantic_cache,
                    k.created_at,
                    k.last_used_at,
                    (SELECT COUNT(*) FROM request_logs r WHERE r.api_key_id = k.id) AS request_count
                FROM api_keys k
                ORDER BY k.id DESC
                """
            ).fetchall()

            result = []
            for r in rows:
                item = dict(r)
                if item.get("daily_reset_date") != today_utc:
                    item["daily_tokens_used"] = 0
                result.append(item)
            return result

    @staticmethod
    def get_keys_summary(db_path: Optional[str] = None) -> Dict[str, int]:
        """Ultra-fast summary of key counts without querying request_logs."""
        with get_db_connection(db_path) as db:
            row = db.execute(
                """
                SELECT
                    COUNT(*) AS total_keys,
                    COALESCE(SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END), 0) AS active_keys
                FROM api_keys
                """
            ).fetchone()
            return {
                "total_keys": row["total_keys"] if row else 0,
                "active_keys": row["active_keys"] if row else 0,
            }

    @staticmethod
    def count_total(db_path: Optional[str] = None) -> int:
        with get_db_connection(db_path) as db:
            return db.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0]

    @staticmethod
    def update_status(key_id: int, is_active: bool, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET is_active = ? WHERE id = ?",
                (1 if is_active else 0, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def update_rate_limit(key_id: int, rpm_limit: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET rpm_limit = ? WHERE id = ?",
                (rpm_limit, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def update_priority(key_id: int, priority: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET priority = ? WHERE id = ?",
                (1 if priority == 1 else 2, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def update_quota(
        key_id: int,
        daily_tokens_limit: int = 0,
        total_tokens_limit: int = 0,
        expires_at: Optional[str] = None,
        db_path: Optional[str] = None,
    ) -> bool:
        """Update token limits and expiration datetime for an API key."""
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                UPDATE api_keys
                SET expires_at = ?, total_tokens_limit = ?, daily_tokens_limit = ?
                WHERE id = ?
                """,
                (expires_at, total_tokens_limit, daily_tokens_limit, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def update_quota_and_expiration(
        key_id: int,
        expires_at: Optional[str] = None,
        total_tokens_limit: int = 0,
        daily_tokens_limit: int = 0,
        db_path: Optional[str] = None,
    ) -> bool:
        """Backward-compatible alias for update_quota."""
        return ApiKeyRepository.update_quota(
            key_id=key_id,
            daily_tokens_limit=daily_tokens_limit,
            total_tokens_limit=total_tokens_limit,
            expires_at=expires_at,
            db_path=db_path,
        )

    @staticmethod
    def rotate_key(key_id: int, db_path: Optional[str] = None) -> Optional[Tuple[str, str]]:
        """Rotate key secret, preserving user, quotas, and logs."""
        raw_key, key_prefix, key_hash = generate_api_key(prefix="sk-vllm-")
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET key_prefix = ?, key_hash = ? WHERE id = ?",
                (key_prefix, key_hash, key_id),
            )
            if cur.rowcount > 0:
                metadata_cache.invalidate_key(key_id)
                return raw_key, key_prefix
            return None

    @staticmethod
    def delete(key_id: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def record_usage(
        key_id: int,
        tokens_spent: int = 0,
        db_path: Optional[str] = None,
    ) -> None:
        """Atomic token increment and daily bucket rollover."""
        now = utcnow_iso()
        today = now[:10]

        with get_db_connection(db_path) as db:
            db.execute(
                """
                UPDATE api_keys
                SET tokens_used = tokens_used + ?,
                    daily_tokens_used = CASE 
                        WHEN daily_reset_date = ? THEN daily_tokens_used + ? 
                        ELSE ? 
                    END,
                    daily_reset_date = ?,
                    last_used_at = ?
                WHERE id = ?
                """,
                (tokens_spent, today, tokens_spent, tokens_spent, today, now, key_id),
            )

    @staticmethod
    def reset_daily_usage(key_id: int, db_path: Optional[str] = None) -> bool:
        """Explicitly reset daily tokens used to 0 for a specific API key."""
        now = utcnow_iso()
        today = now[:10]
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                UPDATE api_keys
                SET daily_tokens_used = 0,
                    daily_reset_date = ?
                WHERE id = ?
                """,
                (today, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def reset_all_daily_usage(db_path: Optional[str] = None) -> int:
        """Reset daily tokens used to 0 for all active API keys."""
        now = utcnow_iso()
        today = now[:10]
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                UPDATE api_keys
                SET daily_tokens_used = 0,
                    daily_reset_date = ?
                """,
                (today,),
            )
            count = cur.rowcount
            if count > 0:
                metadata_cache.invalidate_all()
            return count

    @staticmethod
    def reset_total_usage(key_id: int, db_path: Optional[str] = None) -> bool:
        """Explicitly reset total lifetime tokens used to 0 for a specific API key."""
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                UPDATE api_keys
                SET tokens_used = 0
                WHERE id = ?
                """,
                (key_id,),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def reset_all_total_usage(db_path: Optional[str] = None) -> int:
        """Reset total lifetime tokens used to 0 for all active API keys."""
        with get_db_connection(db_path) as db:
            cur = db.execute("UPDATE api_keys SET tokens_used = 0")
            count = cur.rowcount
            if count > 0:
                metadata_cache.invalidate_all()
            return count

    @staticmethod
    def update_logging_status(key_id: int, log_requests: bool, db_path: Optional[str] = None) -> bool:
        """Enable or disable request payload logging for a specific API key."""
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET log_requests = ? WHERE id = ?",
                (1 if log_requests else 0, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

    @staticmethod
    def update_cache_settings(
        key_id: int,
        enable_prompt_cache: bool,
        enable_semantic_cache: bool,
        db_path: Optional[str] = None,
    ) -> bool:
        """Enable or disable exact prompt cache and semantic cache for a specific API key."""
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                UPDATE api_keys
                SET enable_prompt_cache = ?,
                    enable_semantic_cache = ?
                WHERE id = ?
                """,
                (1 if enable_prompt_cache else 0, 1 if enable_semantic_cache else 0, key_id),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(key_id)
            return success

