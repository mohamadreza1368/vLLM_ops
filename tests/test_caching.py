import time
import unittest
from app.core.cache import PromptCache


class TestPromptCache(unittest.TestCase):
    def setUp(self):
        self.cache = PromptCache(default_ttl=2, max_entries=5)

    def test_cache_hit_and_miss(self):
        messages = [{"role": "user", "content": "Hello vLLM"}]
        response = {"choices": [{"message": {"content": "Hello human!"}}]}

        # Miss
        self.assertIsNone(self.cache.get("Qwen/Qwen2.5-Coder-7B-Instruct", messages))

        # Set
        self.cache.set("Qwen/Qwen2.5-Coder-7B-Instruct", messages, response)

        # Hit
        cached = self.cache.get("Qwen/Qwen2.5-Coder-7B-Instruct", messages)
        self.assertIsNotNone(cached)
        self.assertEqual(cached["choices"][0]["message"]["content"], "Hello human!")

    def test_cache_ttl_expiry(self):
        messages = [{"role": "user", "content": "Expire test"}]
        response = {"content": "expiring"}

        self.cache.set("model1", messages, response, ttl_seconds=1)
        self.assertIsNotNone(self.cache.get("model1", messages))

        time.sleep(1.1)
        self.assertIsNone(self.cache.get("model1", messages))


if __name__ == "__main__":
    unittest.main()
