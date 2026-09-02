import sqlite3
from typing import List, Optional, Set

from ...core.security import utcnow_iso
from ..session import get_db_connection


class ModelRepository:
    """Repository managing served models and API Key permissions."""

    @staticmethod
    def sync_models(model_names: List[str], db_path: Optional[str] = None) -> None:
        """Upsert models discovered from vLLM backend."""
        now = utcnow_iso()
        with get_db_connection(db_path) as db:
            for name in model_names:
                db.execute(
                    """
                    INSERT INTO models (name, is_enabled, created_at, updated_at)
                    VALUES (?, 1, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET updated_at = excluded.updated_at
                    """,
                    (name, now, now),
                )

    @staticmethod
    def list_all(db_path: Optional[str] = None) -> List[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute(
                "SELECT * FROM models ORDER BY is_enabled DESC, name ASC"
            ).fetchall()

    @staticmethod
    def list_enabled(db_path: Optional[str] = None) -> List[sqlite3.Row]:
        with get_db_connection(db_path) as db:
            return db.execute(
                "SELECT * FROM models WHERE is_enabled = 1 ORDER BY name ASC"
            ).fetchall()

    @staticmethod
    def set_enabled(model_id: int, is_enabled: bool, db_path: Optional[str] = None) -> bool:
        now = utcnow_iso()
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE models SET is_enabled = ?, updated_at = ? WHERE id = ?",
                (1 if is_enabled else 0, now, model_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def get_allowed_model_names_for_key(
        api_key_id: int, db_path: Optional[str] = None
    ) -> Set[str]:
        """
        Returns allowed model names for a key.
        If no specific models are assigned, key has global access to all enabled models.
        """
        with get_db_connection(db_path) as db:
            assigned = db.execute(
                """
                SELECT m.name FROM models m
                INNER JOIN api_key_models akm ON m.id = akm.model_id
                WHERE akm.api_key_id = ? AND m.is_enabled = 1
                """,
                (api_key_id,),
            ).fetchall()

            if assigned:
                return {row["name"] for row in assigned}

            # If none assigned, return all enabled models
            all_enabled = db.execute(
                "SELECT name FROM models WHERE is_enabled = 1"
            ).fetchall()
            return {row["name"] for row in all_enabled}

    @staticmethod
    def get_assigned_model_ids_for_key(
        api_key_id: int, db_path: Optional[str] = None
    ) -> Set[int]:
        with get_db_connection(db_path) as db:
            rows = db.execute(
                "SELECT model_id FROM api_key_models WHERE api_key_id = ?",
                (api_key_id,),
            ).fetchall()
            return {row["model_id"] for row in rows}

    @staticmethod
    def set_key_models(
        api_key_id: int, model_ids: List[int], db_path: Optional[str] = None
    ) -> None:
        now = utcnow_iso()
        with get_db_connection(db_path) as db:
            db.execute("DELETE FROM api_key_models WHERE api_key_id = ?", (api_key_id,))
            for mid in model_ids:
                db.execute(
                    """
                    INSERT INTO api_key_models (api_key_id, model_id, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (api_key_id, mid, now),
                )
