import asyncio
import os
import unittest
from unittest.mock import patch
from app.core.request_queue import RequestQueue


class TestRequestQueue(unittest.TestCase):
    def test_priority_scheduling(self):
        async def run_test():
            with patch.dict(os.environ, {
                "MAX_CONCURRENT_REQUESTS": "1",
                "QUEUE_TYPE": "priority",
                "MAX_QUEUE_SIZE": "10",
            }):
                q = RequestQueue()

                # Acquire slot 1
                w1 = await q._enter_queue(priority=2)
                self.assertIsNone(w1)  # Acquired immediately

                # Queue normal request (P2)
                w2 = await q._enter_queue(priority=2)
                self.assertIsNotNone(w2)

                # Queue VIP request (P1)
                w3 = await q._enter_queue(priority=1)
                self.assertIsNotNone(w3)

                # VIP request must jump ahead of P2 in queue list
                self.assertEqual(q._waiters[0], w3)
                self.assertEqual(q._waiters[1], w2)

                # Release slot 1 -> W3 (VIP) should acquire
                await q._release_slot()
                self.assertTrue(w3.acquired)
                self.assertFalse(w2.acquired)

                # Release slot 2 -> W2 should acquire
                await q._release_slot()
                self.assertTrue(w2.acquired)

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
