import tempfile
import unittest
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.db.repositories.models import ModelRepository
from app.db.repositories.logs import LogRepository


class TestDBRepositories(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)

    def test_api_key_crud(self):
        raw_key, rec = ApiKeyRepository.create("User1", rpm_limit=100, db_path=self.db_path)
        self.assertTrue(raw_key.startswith("sk-vllm-"))
        self.assertEqual(rec["user_name"], "User1")
        self.assertEqual(rec["rpm_limit"], 100)

        # Get by id
        fetched = ApiKeyRepository.get_by_id(rec["id"], db_path=self.db_path)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["user_name"], "User1")

        # Update status
        ApiKeyRepository.update_status(rec["id"], False, db_path=self.db_path)
        updated = ApiKeyRepository.get_by_id(rec["id"], db_path=self.db_path)
        self.assertEqual(updated["is_active"], 0)

        # Rotate key
        rot = ApiKeyRepository.rotate_key(rec["id"], db_path=self.db_path)
        self.assertIsNotNone(rot)
        new_raw, new_prefix = rot
        self.assertTrue(new_raw.startswith("sk-vllm-"))
        self.assertNotEqual(new_raw, raw_key)

    def test_model_sync_and_permissions(self):
        models = ["Qwen/Qwen2.5-Coder-7B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"]
        ModelRepository.sync_models(models, db_path=self.db_path)

        all_models = ModelRepository.list_all(db_path=self.db_path)
        self.assertEqual(len(all_models), 2)

        _, rec = ApiKeyRepository.create("TestPerms", db_path=self.db_path)
        # Global access when no assignment
        allowed = ModelRepository.get_allowed_model_names_for_key(rec["id"], db_path=self.db_path)
        self.assertEqual(len(allowed), 2)

        # Assign only 1 model
        mid = all_models[0]["id"]
        ModelRepository.set_key_models(rec["id"], [mid], db_path=self.db_path)
        allowed_after = ModelRepository.get_allowed_model_names_for_key(rec["id"], db_path=self.db_path)
        self.assertEqual(len(allowed_after), 1)
        self.assertEqual(list(allowed_after)[0], all_models[0]["name"])

    def test_malformed_db_auto_recovery(self):
        """Verify that malformed or corrupted SQLite file is automatically backed up and recovered."""
        import glob
        import os
        corrupt_temp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        corrupt_path = corrupt_temp.name
        # Write corrupted header bytes that make SQLite raise 'database disk image is malformed'
        corrupt_temp.write(b"SQLite format 3\x00" + b"\xff" * 200)
        corrupt_temp.close()

        try:
            # init_db should not crash; it should automatically backup and create a fresh healthy DB
            init_db(corrupt_path)
            
            # Verify the database is now operational
            raw_key, rec = ApiKeyRepository.create("RecoveredUser", rpm_limit=50, db_path=corrupt_path)
            self.assertTrue(raw_key.startswith("sk-vllm-"))
            self.assertEqual(rec["user_name"], "RecoveredUser")

            # Verify that a backup file was created
            backups = glob.glob(f"{corrupt_path}.corrupted.*")
            self.assertGreater(len(backups), 0)
        finally:
            if os.path.exists(corrupt_path):
                try: os.remove(corrupt_path)
                except Exception: pass
            for b in glob.glob(f"{corrupt_path}.corrupted.*"):
                try: os.remove(b)
                except Exception: pass

    def test_auto_restore_legacy_backup(self):
        """Verify that when active database is empty, existing legacy backups are automatically restored."""
        import glob
        import os
        from app.db.repositories.models import ModelAliasRepository
        
        with tempfile.TemporaryDirectory() as tmpdir:
            active_db = os.path.join(tmpdir, "app.db")
            backup_db = os.path.join(tmpdir, "app.db.corrupted.20261006_120000")

            # 1. Populate the backup database with legacy keys and aliases
            init_db(backup_db)
            raw_key_1, k1 = ApiKeyRepository.create("LegacyAlice", rpm_limit=120, db_path=backup_db)
            raw_key_2, k2 = ApiKeyRepository.create("LegacyBob", rpm_limit=60, db_path=backup_db)
            ModelAliasRepository.set_alias(k1["id"], "google model", "Qwen/Qwen3.8-27B-FP8", db_path=backup_db)

            # 2. Run init_db on fresh active_db
            init_db(active_db)

            # 3. Verify that keys and aliases were automatically restored into active_db
            user_alice = ApiKeyRepository.get_by_id(k1["id"], db_path=active_db)
            self.assertIsNotNone(user_alice)
            self.assertEqual(user_alice["user_name"], "LegacyAlice")
            self.assertEqual(user_alice["rpm_limit"], 120)

            user_bob = ApiKeyRepository.get_by_id(k2["id"], db_path=active_db)
            self.assertIsNotNone(user_bob)
            self.assertEqual(user_bob["user_name"], "LegacyBob")

            target_model = ModelAliasRepository.get_target_model(k1["id"], "google model", db_path=active_db)
            self.assertEqual(target_model, "Qwen/Qwen3.8-27B-FP8")


if __name__ == "__main__":
    unittest.main()
