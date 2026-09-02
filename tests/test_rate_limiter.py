import time
import unittest
from app.core.rate_limiter import SlidingWindowRateLimiter


class TestRateLimiter(unittest.TestCase):
    def setUp(self):
        self.limiter = SlidingWindowRateLimiter(window_seconds=2)

    def test_rate_limiter_permits_and_blocks(self):
        key_id = 1
        rpm = 3

        allowed, rem, retry = self.limiter.check_and_consume(key_id, rpm)
        self.assertTrue(allowed)
        self.assertEqual(rem, 2)

        allowed, rem, retry = self.limiter.check_and_consume(key_id, rpm)
        self.assertTrue(allowed)
        self.assertEqual(rem, 1)

        allowed, rem, retry = self.limiter.check_and_consume(key_id, rpm)
        self.assertTrue(allowed)
        self.assertEqual(rem, 0)

        # 4th request must be blocked
        allowed, rem, retry = self.limiter.check_and_consume(key_id, rpm)
        self.assertFalse(allowed)
        self.assertEqual(rem, 0)
        self.assertGreater(retry, 0)

        # Wait for window to slide
        time.sleep(2.1)
        allowed, rem, retry = self.limiter.check_and_consume(key_id, rpm)
        self.assertTrue(allowed)


if __name__ == "__main__":
    unittest.main()
