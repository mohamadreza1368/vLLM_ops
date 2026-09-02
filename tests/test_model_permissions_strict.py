import os
import tempfile
import unittest
from unittest.mock import patch
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.db.repositories.models import ModelRepository
from app.services.model_service import ModelService


class TestModelPermissionsStrict(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)

    def test_strict_permissions(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            models = ["Qwen/Qwen2.5-Coder-7B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"]
            ModelRepository.sync_models(models, db_path=self.db_path)
            all_models = ModelRepository.list_all(db_path=self.db_path)

            _, rec = ApiKeyRepository.create("UserA", db_path=self.db_path)
            # Assign only Qwen
            ModelRepository.set_key_models(rec["id"], [all_models[0]["id"]], db_path=self.db_path)

            self.assertTrue(ModelService.is_model_allowed(rec["id"], "Qwen/Qwen2.5-Coder-7B-Instruct"))
            self.assertFalse(ModelService.is_model_allowed(rec["id"], "meta-llama/Llama-3.2-3B-Instruct"))


if __name__ == "__main__":
    unittest.main()
