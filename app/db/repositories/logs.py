import sqlite3
from typing import Any, Dict, List, Optional

from ...core.security import utcnow_iso
from ..session import get_db_connection


class LogRepository:
    """Repository handling request logging and analytics metrics."""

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
        with get_db_connection(db_path) as db:
            return db.execute(
                """
                SELECT id, endpoint, model, prompt, total_tokens, cached, created_at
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

    @staticmethod
    def count_total(db_path: Optional[str] = None) -> int:
        with get_db_connection(db_path) as db:
            return db.execute("SELECT COUNT(*) FROM request_logs").fetchone()[0]

    @staticmethod
    def get_tokens_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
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
            return {
                "total_tokens": row["total_tokens"] if row else 0,
                "cached_requests": row["cached_requests"] if row else 0,
                "cached_tokens": row["cached_tokens"] if row else 0,
            }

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

    @staticmethod
    def get_daily_stats(days: int = 7, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT
                    substr(created_at, 1, 10) AS day,
                    COUNT(*) AS count,
                    COALESCE(SUM(total_tokens), 0) AS tokens,
                    COALESCE(SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END), 0) AS cached_count
                FROM request_logs
                WHERE substr(created_at, 1, 10) >= date('now', ?)
                GROUP BY day
                ORDER BY day ASC
                """,
                (f"-{days} days",),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def get_7day_token_metrics(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        return LogRepository.get_daily_stats(7, db_path)

    @staticmethod
    def get_model_distribution(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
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
            return [dict(r) for r in rows]

    @staticmethod
    def get_model_usage_distribution(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        return LogRepository.get_model_distribution(db_path)

    @staticmethod
    def reconcile_token_counts(db_path: Optional[str] = None) -> None:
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

    @staticmethod
    def delete_by_id(log_id: int, db_path: Optional[str] = None) -> bool:
        """Delete a single request log entry by ID."""
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM request_logs WHERE id = ?", (log_id,))
            return cur.rowcount > 0

    @staticmethod
    def delete_for_key(api_key_id: int, db_path: Optional[str] = None) -> int:
        """Delete all request logs associated with a specific API key."""
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM request_logs WHERE api_key_id = ?", (api_key_id,))
            return cur.rowcount
