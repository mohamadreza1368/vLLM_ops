import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository


class TestKeyCacheSettingsAndMigration(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.temp_file.close()
        self.db_path = self.temp_file.name
        init_db(self.db_path)

    def tearDown(self):
        try:
            if os.path.exists(self.db_path):
                os.remove(self.db_path)
        except Exception:
            pass

    def test_create_key_with_cache_flags(self):
        """Test creating keys with default, enabled, and disabled cache settings."""
        # Default flags should be 1 (enabled)
        _, k_default = ApiKeyRepository.create("UserDefault", db_path=self.db_path)
        self.assertEqual(k_default["enable_prompt_cache"], 1)
        self.assertEqual(k_default["enable_semantic_cache"], 1)

        # Explicitly disabled
        _, k_disabled = ApiKeyRepository.create(
            "UserNoCache",
            enable_prompt_cache=False,
            enable_semantic_cache=False,
            db_path=self.db_path,
        )
        self.assertEqual(k_disabled["enable_prompt_cache"], 0)
        self.assertEqual(k_disabled["enable_semantic_cache"], 0)

        # Check list_all_with_stats
        all_keys = ApiKeyRepository.list_all_with_stats(db_path=self.db_path)
        by_name = {k["user_name"]: k for k in all_keys}
        self.assertEqual(by_name["UserDefault"]["enable_prompt_cache"], 1)
        self.assertEqual(by_name["UserDefault"]["enable_semantic_cache"], 1)
        self.assertEqual(by_name["UserNoCache"]["enable_prompt_cache"], 0)
        self.assertEqual(by_name["UserNoCache"]["enable_semantic_cache"], 0)

    def test_update_cache_settings(self):
        """Test updating cache settings for an existing key."""
        _, key = ApiKeyRepository.create("UserUpdate", db_path=self.db_path)
        self.assertEqual(key["enable_prompt_cache"], 1)
        self.assertEqual(key["enable_semantic_cache"], 1)

        # Disable both
        ApiKeyRepository.update_cache_settings(
            key_id=key["id"],
            enable_prompt_cache=False,
            enable_semantic_cache=False,
            db_path=self.db_path,
        )
        updated = ApiKeyRepository.get_by_id(key["id"], db_path=self.db_path)
        self.assertEqual(updated["enable_prompt_cache"], 0)
        self.assertEqual(updated["enable_semantic_cache"], 0)

        # Enable only prompt cache
        ApiKeyRepository.update_cache_settings(
            key_id=key["id"],
            enable_prompt_cache=True,
            enable_semantic_cache=False,
            db_path=self.db_path,
        )
        updated2 = ApiKeyRepository.get_by_id(key["id"], db_path=self.db_path)
        self.assertEqual(updated2["enable_prompt_cache"], 1)
        self.assertEqual(updated2["enable_semantic_cache"], 0)

    def test_legacy_data_db_migration(self):
        """Verify that an existing Data.db from an older version without cache columns
        is automatically migrated and its rows are safely preserved with default 1."""
        legacy_temp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        legacy_path = legacy_temp.name
        legacy_temp.close()

        try:
            # Create old schema directly in SQLite without enable_prompt_cache / enable_semantic_cache
            conn = sqlite3.connect(legacy_path)
            conn.execute("""
                CREATE TABLE api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_name TEXT NOT NULL,
                    key_hash TEXT UNIQUE NOT NULL,
                    key_prefix TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    rpm_limit INTEGER NOT NULL DEFAULT 60,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_used_at TIMESTAMP,
                    expires_at TIMESTAMP,
                    total_tokens_limit INTEGER NOT NULL DEFAULT 0,
                    daily_tokens_limit INTEGER NOT NULL DEFAULT 0,
                    priority INTEGER NOT NULL DEFAULT 2,
                    log_requests INTEGER NOT NULL DEFAULT 1
                );
            """)
            conn.execute("""
                INSERT INTO api_keys (user_name, key_hash, key_prefix, rpm_limit)
                VALUES ('OldUser', 'dummyhash123', 'sk-old-', 120);
            """)
            conn.commit()
            conn.close()

            # Run init_db on the legacy file
            init_db(legacy_path)

            # Query the migrated DB
            conn = sqlite3.connect(legacy_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM api_keys WHERE user_name = 'OldUser'").fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["user_name"], "OldUser")
            self.assertEqual(row["rpm_limit"], 120)
            self.assertEqual(row["enable_prompt_cache"], 1)
            self.assertEqual(row["enable_semantic_cache"], 1)
            conn.close()

        finally:
            if os.path.exists(legacy_path):
                os.remove(legacy_path)

    def test_database_path_auto_detects_data_db(self):
        """Test config.database_path detects Data.db if present."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_db_path = Path(tmp_dir) / "Data.db"
            data_db_path.write_bytes(b"dummy")

            old_env = os.environ.get("DATABASE_PATH")
            try:
                os.environ["DATABASE_PATH"] = str(Path(tmp_dir) / "app.db")
                settings = Settings()
                self.assertEqual(settings.database_path, str(data_db_path))
            finally:
                if old_env is not None:
                    os.environ["DATABASE_PATH"] = old_env
                else:
                    os.environ.pop("DATABASE_PATH", None)
