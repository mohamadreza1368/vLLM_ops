import sqlite3
from ..config import settings
from ..core.security import utcnow_iso
from .session import get_db_connection, is_corruption_error, recover_corrupted_database


def _column_names(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _run_migrations(db_path: str | None = None) -> None:
    """Internal migration runner."""
    with get_db_connection(db_path) as db:
        # ============================================================
        # 1. API KEYS
        # ============================================================
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_name TEXT NOT NULL,
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                is_active INTEGER NOT NULL DEFAULT 1,
                rpm_limit INTEGER NOT NULL DEFAULT 60,
                expires_at TEXT,
                total_tokens_limit INTEGER NOT NULL DEFAULT 0,
                tokens_used INTEGER NOT NULL DEFAULT 0,
                daily_tokens_limit INTEGER NOT NULL DEFAULT 0,
                daily_tokens_used INTEGER NOT NULL DEFAULT 0,
                daily_reset_date TEXT,
                priority INTEGER NOT NULL DEFAULT 2,
                log_requests INTEGER NOT NULL DEFAULT 1,
                enable_prompt_cache INTEGER NOT NULL DEFAULT 1,
                enable_semantic_cache INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_used_at TEXT
            )
            """
        )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash)"
        )

        # ============================================================
        # 2. MODELS
        # ============================================================
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                is_enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_models_name ON models(name)"
        )

        # ============================================================
        # 3. API KEY -> MODEL ASSIGNMENTS
        # ============================================================
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS api_key_models (
                api_key_id INTEGER NOT NULL,
                model_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (api_key_id, model_id),
                FOREIGN KEY(api_key_id) REFERENCES api_keys(id) ON DELETE CASCADE,
                FOREIGN KEY(model_id) REFERENCES models(id) ON DELETE CASCADE
            )
            """
        )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_api_key_models_key ON api_key_models(api_key_id)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_api_key_models_model ON api_key_models(model_id)"
        )

        # ============================================================
        # 4. REQUEST LOGS
        # ============================================================
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                api_key_id INTEGER NOT NULL,
                endpoint TEXT NOT NULL,
                model TEXT,
                prompt TEXT,
                total_tokens INTEGER DEFAULT 0,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                cached INTEGER DEFAULT 0,
                cached_tokens INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY(api_key_id) REFERENCES api_keys(id) ON DELETE CASCADE
            )
            """
        )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_logs_key_time ON request_logs(api_key_id, created_at)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_logs_key ON request_logs(api_key_id)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_logs_stats ON request_logs(total_tokens, cached, cached_tokens)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_logs_daily ON request_logs(created_at, total_tokens, cached)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_logs_model ON request_logs(model, total_tokens)"
        )

        cols = _column_names(db, "request_logs")
        if "completion" not in cols:
            db.execute("ALTER TABLE request_logs ADD COLUMN completion TEXT")
        if "cached_tokens" not in cols:
            db.execute("ALTER TABLE request_logs ADD COLUMN cached_tokens INTEGER DEFAULT 0")

        key_cols = _column_names(db, "api_keys")
        if "log_requests" not in key_cols:
            db.execute("ALTER TABLE api_keys ADD COLUMN log_requests INTEGER NOT NULL DEFAULT 1")
        if "enable_prompt_cache" not in key_cols:
            db.execute("ALTER TABLE api_keys ADD COLUMN enable_prompt_cache INTEGER NOT NULL DEFAULT 1")
        if "enable_semantic_cache" not in key_cols:
            db.execute("ALTER TABLE api_keys ADD COLUMN enable_semantic_cache INTEGER NOT NULL DEFAULT 1")

        # ============================================================
        # 5. API KEY MODEL ALIASES (Per-user private model aliases)
        # ============================================================
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS api_key_model_aliases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                api_key_id INTEGER NOT NULL,
                alias_name TEXT NOT NULL,
                target_model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(api_key_id, alias_name),
                FOREIGN KEY(api_key_id) REFERENCES api_keys(id) ON DELETE CASCADE
            )
            """
        )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_ak_aliases_key ON api_key_model_aliases(api_key_id)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_ak_aliases_lookup ON api_key_model_aliases(api_key_id, alias_name)"
        )

        # ============================================================
        # 6. ADMIN USERS (RBAC: superadmin vs admin)
        # ============================================================
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS admin_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            )
            """
        )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_admin_users_username ON admin_users(username)"
        )


def init_db(db_path: str | None = None) -> None:
    """
    Initialize SQLite tables and run schema migrations.
    Includes automated self-healing against malformed or corrupted database disk images
    and automated restoration of legacy backup records.
    """
    target_path = db_path or settings.database_path
    try:
        _run_migrations(db_path)
    except sqlite3.DatabaseError as exc:
        if is_corruption_error(exc):
            recover_corrupted_database(target_path, exc)
            _run_migrations(db_path)
        else:
            raise

    # Auto-restore legacy data if active database is empty and a backup exists
    try:
        from .recovery import auto_restore_legacy_data
        auto_restore_legacy_data(target_path)
    except Exception as exc:
        print(f"[Convertor Recovery] Auto-restore notice: {exc}")

    # Auto-seed and synchronize roles/passwords for environment-configured accounts
    try:
        from ..core.security import hash_password, verify_password
        with get_db_connection(target_path) as db:
            # 1. Super Admin: must exist and have role='superadmin'
            super_user = (settings.superadmin_username or "superadmin").strip()
            super_pass = settings.superadmin_password or "superadmin123456"
            super_row = db.execute("SELECT id, role, password_hash FROM admin_users WHERE username = ?", (super_user,)).fetchone()
            if not super_row:
                db.execute(
                    """
                    INSERT INTO admin_users (username, password_hash, role, is_active, created_at)
                    VALUES (?, ?, 'superadmin', 1, ?)
                    """,
                    (super_user, hash_password(super_pass), utcnow_iso()),
                )
            else:
                needs_update = False
                new_hash = super_row["password_hash"]
                if super_row["role"] != "superadmin":
                    needs_update = True
                if not verify_password(super_pass, super_row["password_hash"]):
                    new_hash = hash_password(super_pass)
                    needs_update = True
                if needs_update:
                    db.execute(
                        "UPDATE admin_users SET role = 'superadmin', password_hash = ? WHERE id = ?",
                        (new_hash, super_row["id"]),
                    )

            # 2. Regular Admin: must exist and strictly have role='admin' (demotes any legacy superadmin)
            reg_user = (settings.admin_username or "admin").strip()
            reg_pass = settings.admin_password or "admin123456"
            if reg_user != super_user:
                reg_row = db.execute("SELECT id, role, password_hash FROM admin_users WHERE username = ?", (reg_user,)).fetchone()
                if not reg_row:
                    db.execute(
                        """
                        INSERT INTO admin_users (username, password_hash, role, is_active, created_at)
                        VALUES (?, ?, 'admin', 1, ?)
                        """,
                        (reg_user, hash_password(reg_pass), utcnow_iso()),
                    )
                else:
                    needs_update = False
                    new_hash = reg_row["password_hash"]
                    if reg_row["role"] != "admin":
                        needs_update = True
                    if not verify_password(reg_pass, reg_row["password_hash"]):
                        new_hash = hash_password(reg_pass)
                        needs_update = True
                    if needs_update:
                        db.execute(
                            "UPDATE admin_users SET role = 'admin', password_hash = ? WHERE id = ?",
                            (new_hash, reg_row["id"]),
                        )

            # 3. Temperature / NOC Network Monitor (strictly role='network' - restricted exclusively to /temperature)
            temp_user = (settings.temperature_username or "noc").strip()
            temp_pass = settings.temperature_password or "noc123456"
            if temp_user not in (super_user, reg_user):
                temp_row = db.execute("SELECT id, role, password_hash FROM admin_users WHERE username = ?", (temp_user,)).fetchone()
                if not temp_row:
                    db.execute(
                        """
                        INSERT INTO admin_users (username, password_hash, role, is_active, created_at)
                        VALUES (?, ?, 'network', 1, ?)
                        """,
                        (temp_user, hash_password(temp_pass), utcnow_iso()),
                    )
                else:
                    needs_update = False
                    new_hash = temp_row["password_hash"]
                    if temp_row["role"] != "network":
                        needs_update = True
                    if not verify_password(temp_pass, temp_row["password_hash"]):
                        new_hash = hash_password(temp_pass)
                        needs_update = True
                    if needs_update:
                        db.execute(
                            "UPDATE admin_users SET role = 'network', password_hash = ? WHERE id = ?",
                            (new_hash, temp_row["id"]),
                        )
    except Exception as exc:
        print(f"[Convertor Admin] Auto-seed notice: {exc}")
