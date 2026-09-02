import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from ...core.security import generate_api_key, utcnow_iso
from ..session import get_db_connection


class ApiKeyRepository:
    """Repository handling CRUD, quotas, and rotation for API keys."""

    @staticmethod
    def create(
        user_name: str,
        rpm_limit: int = 60,
        expires_at: Optional[str] = None,
        total_tokens_limit: int = 0,
        daily_tokens_limit: int = 0,
        priority: int = 2,
        db_path: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        raw_key, key_prefix, key_hash = generate_api_key(prefix="sk-vllm-")
        now = utcnow_iso()
        today_utc = now[:10]

        with get_db_connection(db_path) as db:
            cursor = db.execute(
                """
                INSERT INTO api_keys (
                    user_name, key_prefix, key_hash, is_active, rpm_limit,
                    expires_at, total_tokens_limit, tokens_used,
                    daily_tokens_limit, daily_tokens_used, daily_reset_date,
                    priority, created_at, last_used_at
                )
                VALUES (?, ?, ?, 1, ?, ?, ?, 0, ?, 0, ?, ?, ?, NULL)
                """,
                (
                    user_name,
                    key_prefix,
                    key_hash,
                    rpm_limit,
                    expires_at,
                    total_tokens_limit,
                    daily_tokens_limit,
                    today_utc,
                    priority,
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
            return db.execute(
                "SELECT * FROM api_keys ORDER BY is_active DESC, created_at DESC"
            ).fetchall()

    @staticmethod
    def update_status(key_id: int, is_active: bool, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET is_active = ? WHERE id = ?",
                (1 if is_active else 0, key_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def update_rate_limit(key_id: int, rpm_limit: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET rpm_limit = ? WHERE id = ?",
                (rpm_limit, key_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def update_priority(key_id: int, priority: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE api_keys SET priority = ? WHERE id = ?",
                (1 if priority == 1 else 2, key_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def update_quota_and_expiration(
        key_id: int,
        expires_at: Optional[str],
        total_tokens_limit: int,
        daily_tokens_limit: int,
        db_path: Optional[str] = None,
    ) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                UPDATE api_keys
                SET expires_at = ?, total_tokens_limit = ?, daily_tokens_limit = ?
                WHERE id = ?
                """,
                (expires_at, total_tokens_limit, daily_tokens_limit, key_id),
            )
            return cur.rowcount > 0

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
                return raw_key, key_prefix
            return None

    @staticmethod
    def delete(key_id: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            return cur.rowcount > 0

    @staticmethod
    def record_usage(
        key_id: int,
        tokens_spent: int = 0,
        db_path: Optional[str] = None,
    ) -> None:
        """Increment token counters (total and daily) and update last_used_at."""
        now = utcnow_iso()
        today_utc = now[:10]

        with get_db_connection(db_path) as db:
            row = db.execute(
                "SELECT daily_reset_date, daily_tokens_used, tokens_used FROM api_keys WHERE id = ?",
                (key_id,),
            ).fetchone()

            if not row:
                return

            last_reset = row["daily_reset_date"]
            if last_reset != today_utc:
                # Reset daily counter
                db.execute(
                    """
                    UPDATE api_keys
                    SET last_used_at = ?,
                        tokens_used = tokens_used + ?,
                        daily_tokens_used = ?,
                        daily_reset_date = ?
                    WHERE id = ?
                    """,
                    (now, tokens_spent, tokens_spent, today_utc, key_id),
                )
            else:
                db.execute(
                    """
                    UPDATE api_keys
                    SET last_used_at = ?,
                        tokens_used = tokens_used + ?,
                        daily_tokens_used = daily_tokens_used + ?
                    WHERE id = ?
                    """,
                    (now, tokens_spent, tokens_spent, key_id),
                )
