import sqlite3
from typing import Any, Dict, List, Optional

from ...core.security import hash_password, utcnow_iso, verify_password
from ..session import get_db_connection


class AdminUserRepository:
    """Repository managing administrator user accounts and RBAC roles."""

    @staticmethod
    def create(
        username: str,
        password: str,
        role: str = "admin",
        is_active: bool = True,
        db_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a new admin user with hashed password and role ('superadmin', 'admin', or 'network')."""
        clean_user = username.strip()
        role_lower = role.strip().lower()
        if role_lower == "superadmin":
            clean_role = "superadmin"
        elif role_lower == "network":
            clean_role = "network"
        else:
            clean_role = "admin"
        now = utcnow_iso()
        pwd_hash = hash_password(password)

        with get_db_connection(db_path) as db:
            cur = db.execute(
                """
                INSERT INTO admin_users (username, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_user, pwd_hash, clean_role, 1 if is_active else 0, now),
            )
            user_id = cur.lastrowid
            row = db.execute(
                "SELECT id, username, role, is_active, created_at, last_login_at FROM admin_users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else {}

    @staticmethod
    def get_by_id(user_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            row = db.execute(
                "SELECT id, username, role, is_active, created_at, last_login_at FROM admin_users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_by_username(username: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            row = db.execute(
                "SELECT * FROM admin_users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def list_all(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all admin users ordered by role (superadmin first) and id."""
        with get_db_connection(db_path) as db:
            rows = db.execute(
                """
                SELECT id, username, role, is_active, created_at, last_login_at
                FROM admin_users
                ORDER BY CASE WHEN role = 'superadmin' THEN 0 ELSE 1 END, id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def update_role(user_id: int, role: str, db_path: Optional[str] = None) -> bool:
        role_lower = role.strip().lower()
        if role_lower == "superadmin":
            clean_role = "superadmin"
        elif role_lower == "network":
            clean_role = "network"
        else:
            clean_role = "admin"
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE admin_users SET role = ? WHERE id = ?",
                (clean_role, user_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def update_password(user_id: int, new_password: str, db_path: Optional[str] = None) -> bool:
        pwd_hash = hash_password(new_password)
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE admin_users SET password_hash = ? WHERE id = ?",
                (pwd_hash, user_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def toggle_active(user_id: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute(
                "UPDATE admin_users SET is_active = CASE WHEN is_active = 1 THEN 0 ELSE 1 END WHERE id = ?",
                (user_id,),
            )
            return cur.rowcount > 0

    @staticmethod
    def delete(user_id: int, db_path: Optional[str] = None) -> bool:
        with get_db_connection(db_path) as db:
            cur = db.execute("DELETE FROM admin_users WHERE id = ?", (user_id,))
            return cur.rowcount > 0

    @staticmethod
    def record_login(user_id: int, db_path: Optional[str] = None) -> None:
        now = utcnow_iso()
        with get_db_connection(db_path) as db:
            db.execute("UPDATE admin_users SET last_login_at = ? WHERE id = ?", (now, user_id))

    @staticmethod
    def count_superadmins(db_path: Optional[str] = None) -> int:
        with get_db_connection(db_path) as db:
            row = db.execute(
                "SELECT COUNT(*) as cnt FROM admin_users WHERE role = 'superadmin' AND is_active = 1"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    @staticmethod
    def authenticate(username: str, password: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Verify username and password against database records."""
        clean_user = username.strip()
        with get_db_connection(db_path) as db:
            row = db.execute(
                "SELECT id, username, password_hash, role, is_active FROM admin_users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if not row:
                return None
            if not row["is_active"]:
                return None
            if verify_password(password, row["password_hash"]):
                return {
                    "id": row["id"],
                    "username": row["username"],
                    "role": row["role"],
                    "is_active": bool(row["is_active"]),
                }
            return None
