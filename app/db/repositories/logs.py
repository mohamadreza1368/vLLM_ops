import sqlite3
from typing import Any, Dict, List, Optional

from ...core.security import utcnow_iso
from ..session import get_db_connection


class LogRepository:
    """Repository handling request logging and analytics metrics."""

    @staticmethod
    def create_log(
        api_key_id: int,
        endpoint: str,
        model: Optional[str],
        prompt: Optional[str],
        total_tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached: int = 0,
        db_path: Optional[str] = None,
    ) -> int:
        now = utcnow_iso()
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                INSERT INTO request_logs (
                    api_key_id, endpoint, model, prompt,
                    total_tokens, prompt_tokens, completion_tokens, cached, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    api_key_id,
                    endpoint,
                    model,
                    prompt,
                    total_tokens,
                    prompt_tokens,
                    completion_tokens,
                    cached,
                    now,
                ),
            )
            return cur.lastrowid

    @staticmethod
    def get_logs_by_key(
        api_key_id: int, limit: int = 100, db_path: Optional[str] = None
    ) -> List[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute(
                """
                SELECT * FROM request_logs
                WHERE api_key_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (api_key_id, limit),
            ).fetchall()

    @staticmethod
    def get_log_by_id(log_id: int, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute(
                """
                SELECT l.*, k.user_name, k.key_prefix
                FROM request_logs l
                JOIN api_keys k ON l.api_key_id = k.id
                WHERE l.id = ?
                """,
                (log_id,),
            ).fetchone()

    @staticmethod
    def get_7day_token_metrics(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT substr(created_at, 1, 10) as day,
                       SUM(total_tokens) as total_tokens,
                       SUM(prompt_tokens) as prompt_tokens,
                       SUM(completion_tokens) as completion_tokens,
                       COUNT(*) as request_count,
                       SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) as cached_count
                FROM request_logs
                WHERE created_at >= date('now', '-7 days')
                GROUP BY substr(created_at, 1, 10)
                ORDER BY day ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def get_model_usage_distribution(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT COALESCE(model, 'Unknown') as model,
                       COUNT(*) as count,
                       SUM(total_tokens) as total_tokens
                FROM request_logs
                GROUP BY model
                ORDER BY count DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]
