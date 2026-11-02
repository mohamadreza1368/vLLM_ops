import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ...core.security import utcnow_iso
from ..session import get_db_connection


class LogRepository:
    """Repository handling request logging and analytics metrics with optimized caching and indexes."""

    _stats_cache: Dict[str, Tuple[float, Any]] = {}
    _cache_lock = threading.Lock()
    _CACHE_TTL = 15.0  # seconds

    @classmethod
    def _get_cached_stat(cls, key: str) -> Optional[Any]:
        with cls._cache_lock:
            if key in cls._stats_cache:
                exp, val = cls._stats_cache[key]
                if time.time() < exp:
                    return val
                cls._stats_cache.pop(key, None)
        return None

    @classmethod
    def _set_cached_stat(cls, key: str, val: Any, ttl: Optional[float] = None) -> None:
        duration = ttl if ttl is not None else cls._CACHE_TTL
        with cls._cache_lock:
            cls._stats_cache[key] = (time.time() + duration, val)

    @classmethod
    def invalidate_stats_cache(cls) -> None:
        """Purge in-memory analytics cache."""
        with cls._cache_lock:
            cls._stats_cache.clear()

    @staticmethod
    def create(
        api_key_id: int,
        endpoint: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
        total_tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached: int = 0,
        completion: Optional[str] = None,
        cached_tokens: int = 0,
        db_path: Optional[str] = None,
    ) -> None:
        truncated_prompt = prompt[:2000000] if prompt else None
        truncated_completion = completion[:2000000] if completion else None
        now = utcnow_iso()
        final_cached = 1 if (cached or cached_tokens > 0) else 0
        with get_db_connection(db_path) as db:
            db.execute(
                """
                INSERT INTO request_logs (
                    api_key_id, endpoint, model, prompt, completion,
                    total_tokens, prompt_tokens, completion_tokens, cached, cached_tokens, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    api_key_id,
                    endpoint,
                    model,
                    truncated_prompt,
                    truncated_completion,
                    total_tokens,
                    prompt_tokens,
                    completion_tokens,
                    final_cached,
                    cached_tokens,
                    now,
                ),
            )

    @staticmethod
    def create_log(
        api_key_id: int,
        endpoint: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
        total_tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached: int = 0,
        completion: Optional[str] = None,
        cached_tokens: int = 0,
        db_path: Optional[str] = None,
    ) -> int:
        truncated_prompt = prompt[:2000000] if prompt else None
        truncated_completion = completion[:2000000] if completion else None
        now = utcnow_iso()
        final_cached = 1 if (cached or cached_tokens > 0) else 0
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                INSERT INTO request_logs (
                    api_key_id, endpoint, model, prompt, completion,
                    total_tokens, prompt_tokens, completion_tokens, cached, cached_tokens, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    api_key_id,
                    endpoint,
                    model,
                    truncated_prompt,
                    truncated_completion,
                    total_tokens,
                    prompt_tokens,
                    completion_tokens,
                    final_cached,
                    cached_tokens,
                    now,
                ),
            )
            return cur.lastrowid

    @staticmethod
    def get_by_id(log_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            row = db.execute(
                """
                SELECT l.*, k.user_name, k.key_prefix
                FROM request_logs l
                LEFT JOIN api_keys k ON l.api_key_id = k.id
                WHERE l.id = ?
                """,
                (log_id,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_log_by_id(log_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return LogRepository.get_by_id(log_id, db_path)

    @staticmethod
    def list_for_key(
        api_key_id: int,
        limit: int = 100,
        offset: int = 0,
        db_path: Optional[str] = None,
    ) -> List[sqlite3.Row]:
        """Fetch paginated request logs for a key. Uses substring on prompt for fast list rendering."""
        with get_db_connection(db_path) as db:
            return db.execute(
                """
                SELECT id, endpoint, model, substr(prompt, 1, 300) AS prompt, total_tokens, cached, created_at
                FROM request_logs
                WHERE api_key_id = ?
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (api_key_id, limit, offset),
            ).fetchall()

    @staticmethod
    def get_logs_by_key(
        api_key_id: int, limit: int = 100, db_path: Optional[str] = None
    ) -> List[sqlite3.Row]:
        return LogRepository.list_for_key(api_key_id, limit, 0, db_path)

    @staticmethod
    def get_latest_for_key(api_key_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Fetch the single latest request log for an API key."""
        with get_db_connection(db_path) as db:
            row = db.execute(
                """
                SELECT id, endpoint, model, prompt, completion, total_tokens, prompt_tokens, completion_tokens, cached, cached_tokens, created_at
                FROM request_logs
                WHERE api_key_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (api_key_id,),
            ).fetchone()
            return dict(row) if row else None

    @classmethod
    def count_total(cls, db_path: Optional[str] = None) -> int:
        cached = cls._get_cached_stat("count_total")
        if cached is not None:
            return cached
        with get_db_connection(db_path) as db:
            val = db.execute("SELECT COUNT(*) FROM request_logs").fetchone()[0]
            cls._set_cached_stat("count_total", val)
            return val

    @classmethod
    def get_tokens_stats(cls, db_path: Optional[str] = None) -> Dict[str, Any]:
        cached = cls._get_cached_stat("tokens_stats")
        if cached is not None:
            return cached
        with get_db_connection(db_path) as db:
            row = db.execute(
                """
                SELECT
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(CASE WHEN cached = 1 OR cached_tokens > 0 THEN 1 ELSE 0 END), 0) AS cached_requests,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens
                FROM request_logs
                """
            ).fetchone()
            res = {
                "total_tokens": row["total_tokens"] if row else 0,
                "cached_requests": row["cached_requests"] if row else 0,
                "cached_tokens": row["cached_tokens"] if row else 0,
            }
            cls._set_cached_stat("tokens_stats", res)
            return res

    @staticmethod
    def get_key_token_stats(api_key_id: int, db_path: Optional[str] = None) -> Dict[str, Any]:
        with get_db_connection(db_path) as db:
            row = db.execute(
                """
                SELECT
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(CASE WHEN cached_tokens > 0 THEN cached_tokens WHEN cached = 1 THEN prompt_tokens ELSE 0 END), 0) AS cached_tokens
                FROM request_logs
                WHERE api_key_id = ?
                """,
                (api_key_id,)
            ).fetchone()
            return dict(row) if row else {
                "total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0
            }

    @classmethod
    def get_daily_stats(cls, days: int = 7, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        cache_key = f"daily_stats_{days}"
        cached = cls._get_cached_stat(cache_key)
        if cached is not None:
            return cached
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT
                    substr(created_at, 1, 10) AS day,
                    COUNT(*) AS count,
                    COALESCE(SUM(total_tokens), 0) AS tokens,
                    COALESCE(SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END), 0) AS cached_count
                FROM request_logs
                WHERE created_at >= date('now', ?)
                GROUP BY day
                ORDER BY day ASC
                """,
                (f"-{days} days",),
            ).fetchall()
            res = [dict(r) for r in rows]
            cls._set_cached_stat(cache_key, res)
            return res

    @classmethod
    def get_7day_token_metrics(cls, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        return cls.get_daily_stats(7, db_path)

    @classmethod
    def get_model_distribution(cls, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        cached = cls._get_cached_stat("model_distribution")
        if cached is not None:
            return cached
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT
                    COALESCE(model, 'Unknown') AS model_name,
                    COUNT(*) AS count,
                    COALESCE(SUM(total_tokens), 0) AS tokens
                FROM request_logs
                GROUP BY model_name
                ORDER BY count DESC
                """
            ).fetchall()
            res = [dict(r) for r in rows]
            cls._set_cached_stat("model_distribution", res)
            return res

    @classmethod
    def get_model_usage_distribution(cls, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        return cls.get_model_distribution(db_path)

    @classmethod
    def reconcile_token_counts(cls, db_path: Optional[str] = None) -> None:
        """Sync api_keys.tokens_used with actual SUM from request_logs."""
        with get_db_connection(db_path) as db:
            db.execute(
                """
                UPDATE api_keys SET tokens_used = (
                    SELECT COALESCE(SUM(total_tokens), 0)
                    FROM request_logs WHERE api_key_id = api_keys.id
                )
                """
            )
        cls.invalidate_stats_cache()

    @staticmethod
    def get_model_distribution_for_key(api_key_id: int, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            rows = db.execute(
                '''
                SELECT
                    COALESCE(model, 'Unknown') AS model_name,
                    COUNT(*) AS count,
                    COALESCE(SUM(total_tokens), 0) AS tokens
                FROM request_logs
                WHERE api_key_id = ?
                GROUP BY model_name
                ORDER BY count DESC
                ''',
                (api_key_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    @classmethod
    def delete_by_id(cls, log_id: int, db_path: Optional[str] = None) -> bool:
        """Delete a single request log entry by ID."""
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM request_logs WHERE id = ?", (log_id,))
            success = cur.rowcount > 0
            if success:
                cls.invalidate_stats_cache()
            return success

    @classmethod
    def delete_for_key(cls, api_key_id: int, db_path: Optional[str] = None) -> int:
        """Delete all request logs associated with a specific API key."""
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM request_logs WHERE api_key_id = ?", (api_key_id,))
            count = cur.rowcount
            if count > 0:
                cls.invalidate_stats_cache()
            return count
