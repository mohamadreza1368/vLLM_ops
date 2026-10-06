import sqlite3
from typing import List, Optional, Set

from ...core.security import utcnow_iso
from ...core.metadata_cache import metadata_cache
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
        metadata_cache.invalidate_key(api_key_id)


class ModelAliasRepository:
    """Repository managing per-user private model aliases."""

    @staticmethod
    def set_alias(
        api_key_id: int, alias_name: str, target_model: str, db_path: Optional[str] = None
    ) -> None:
        """Create or update a model alias for a specific API key."""
        now = utcnow_iso()
        cleaned_alias = alias_name.strip()
        cleaned_target = target_model.strip()
        with get_db_connection(db_path) as db:
            db.execute(
                """
                INSERT INTO api_key_model_aliases (api_key_id, alias_name, target_model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(api_key_id, alias_name) DO UPDATE SET
                target_model = excluded.target_model,
                updated_at = excluded.updated_at
                """,
                (api_key_id, cleaned_alias, cleaned_target, now, now),
            )
        metadata_cache.invalidate_key(api_key_id)

    @staticmethod
    def get_target_model(
        api_key_id: int, alias_name: str, db_path: Optional[str] = None
    ) -> Optional[str]:
        """Look up the target model mapped to an alias for a given API key."""
        cleaned_alias = alias_name.strip()
        with get_db_connection(db_path) as db:
            row = db.execute(
                """
                SELECT target_model FROM api_key_model_aliases
                WHERE api_key_id = ? AND alias_name = ?
                """,
                (api_key_id, cleaned_alias),
            ).fetchone()
            return row["target_model"] if row else None

    @staticmethod
    def list_aliases_for_key(
        api_key_id: int, db_path: Optional[str] = None
    ) -> List[sqlite3.Row]:
        """List all model aliases defined by a specific API key."""
        with get_db_connection(db_path) as db:
            return db.execute(
                """
                SELECT id, alias_name, target_model, created_at, updated_at
                FROM api_key_model_aliases
                WHERE api_key_id = ?
                ORDER BY alias_name ASC
                """,
                (api_key_id,),
            ).fetchall()

    @staticmethod
    def delete_alias(
        api_key_id: int, alias_name: str, db_path: Optional[str] = None
    ) -> bool:
        """Delete an alias for a given API key. Returns True if deleted."""
        cleaned_alias = alias_name.strip()
        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                DELETE FROM api_key_model_aliases
                WHERE api_key_id = ? AND alias_name = ?
                """,
                (api_key_id, cleaned_alias),
            )
            success = cur.rowcount > 0
            if success:
                metadata_cache.invalidate_key(api_key_id)
            return success
