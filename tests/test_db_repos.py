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


if __name__ == "__main__":
    unittest.main()
