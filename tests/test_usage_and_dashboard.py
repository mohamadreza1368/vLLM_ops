import os
import tempfile
import unittest
from unittest.mock import patch

from app.api.deps import require_api_key, require_api_key_for_usage
from app.core.exceptions import RateLimitExceededException
from app.core.rate_limiter import dashboard_rate_limiter, rate_limiter
from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.db.repositories.logs import LogRepository


class TestUsageAndDashboard(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)
        rate_limiter.reset_all()
        dashboard_rate_limiter.reset_all()

    def tearDown(self):
        try:
            os.remove(self.db_path)
        except OSError:
            pass

    def test_dashboard_rate_limiter_is_isolated_from_api_rate_limiter(self):
        """
        Verify that querying usage / dashboard does NOT consume the user's inference RPM limit (e.g. 10 RPM).
        Even if the user checks usage 15 times, it must NOT raise RateLimitExceededException(rpm=10).
        """
        raw_key, rec = ApiKeyRepository.create("UserTest", rpm_limit=10, db_path=self.db_path)
        auth_header = f"Bearer {raw_key}"

        orig_get_by_hash = ApiKeyRepository.get_by_hash
        with patch("app.api.deps.ApiKeyRepository.get_by_hash", side_effect=lambda h, *a, **kw: orig_get_by_hash(h, db_path=self.db_path)):
            # 1. Call usage 15 times (more than the key's 10 RPM limit)
            for _ in range(15):
                auth_key = require_api_key_for_usage(authorization=auth_header)
                self.assertEqual(auth_key.key_id, rec["id"])

            # 2. Verify inference limiter for this key is completely untouched (0 used)
            self.assertEqual(rate_limiter.get_usage(rec["id"]), 0)

            # 3. Verify user can still make inference requests under their 10 RPM limit
            for _ in range(10):
                require_api_key(authorization=auth_header)

            self.assertEqual(rate_limiter.get_usage(rec["id"]), 10)

            # 4. 11th inference request should be rate-limited by inference limiter (10 RPM)
            with self.assertRaises(RateLimitExceededException) as ctx:
                require_api_key(authorization=auth_header)
            self.assertEqual(ctx.exception.headers.get("X-RateLimit-Limit-RPM"), "10")

            # 5. BUT the user can STILL check their usage / dashboard!
            auth_key = require_api_key_for_usage(authorization=auth_header)
            self.assertEqual(auth_key.key_id, rec["id"])

    def test_get_latest_for_key_returns_only_single_latest_request(self):
        """
        Verify LogRepository.get_latest_for_key returns only the single latest request.
        """
        _, rec = ApiKeyRepository.create("UserA", db_path=self.db_path)
        key_id = rec["id"]

        # When no logs exist, should return None
        self.assertIsNone(LogRepository.get_latest_for_key(key_id, db_path=self.db_path))

        # Insert first request
        LogRepository.create(
            api_key_id=key_id,
            endpoint="/v1/chat/completions",
            model="model-v1",
            prompt="Hello 1",
            completion="Hi 1",
            total_tokens=10,
            prompt_tokens=5,
            completion_tokens=5,
            cached=0,
            db_path=self.db_path,
        )

        latest_1 = LogRepository.get_latest_for_key(key_id, db_path=self.db_path)
        self.assertIsNotNone(latest_1)
        self.assertEqual(latest_1["prompt"], "Hello 1")
        self.assertEqual(latest_1["total_tokens"], 10)

        # Insert second request
        LogRepository.create(
            api_key_id=key_id,
            endpoint="/v1/chat/completions",
            model="model-v2",
            prompt="Hello 2",
            completion="Hi 2",
            total_tokens=25,
            prompt_tokens=15,
            completion_tokens=10,
            cached=1,
            db_path=self.db_path,
        )

        latest_2 = LogRepository.get_latest_for_key(key_id, db_path=self.db_path)
        self.assertIsNotNone(latest_2)
        # Must strictly be the second (latest) request, NOT a list or the older one
        self.assertEqual(latest_2["prompt"], "Hello 2")
        self.assertEqual(latest_2["completion"], "Hi 2")
        self.assertEqual(latest_2["model"], "model-v2")
        self.assertEqual(latest_2["total_tokens"], 25)
        self.assertEqual(latest_2["cached"], 1)


if __name__ == "__main__":
    unittest.main()
