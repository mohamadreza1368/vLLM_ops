import os
import tempfile
import unittest
from unittest.mock import patch
from app.api.deps import require_api_key
from app.core.exceptions import AuthenticationException, QuotaExceededException
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository


class TestQuotaAndExpiration(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)

    def test_expired_key_rejection(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            raw_key, rec = ApiKeyRepository.create(
                "UserExp",
                expires_at="2020-01-01T00:00:00",
                db_path=self.db_path,
            )

            with self.assertRaises(AuthenticationException):
                require_api_key(f"Bearer {raw_key}")

    def test_total_quota_rejection(self):
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            raw_key, rec = ApiKeyRepository.create(
                "UserQuota",
                total_tokens_limit=100,
                db_path=self.db_path,
            )

            ApiKeyRepository.record_usage(rec["id"], tokens_spent=150, db_path=self.db_path)

            with self.assertRaises(QuotaExceededException):
                require_api_key(f"Bearer {raw_key}")


if __name__ == "__main__":
    unittest.main()
