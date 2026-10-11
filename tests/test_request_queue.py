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

    def test_wait_in_queue_cancellation_does_not_leak_or_double_release(self):
        """Verify client cancellation while waiting in queue does not release extra slots."""
        async def run_test():
            with patch.dict(os.environ, {
                "MAX_CONCURRENT_REQUESTS": "1",
                "QUEUE_TYPE": "priority",
                "MAX_QUEUE_SIZE": "10",
            }):
                q = RequestQueue()

                # Slot 1 acquired
                async with q.acquire(priority=2):
                    self.assertEqual(q.active_count, 1)

                    # Waiter 2 starts waiting in queue
                    client_disconnected = True
                    async def is_disc():
                        return client_disconnected

                    with self.assertRaises(asyncio.CancelledError):
                        async for _ in q.wait_in_queue(priority=1, interval=0.1, is_disconnected=is_disc):
                            pass

                    # Waiter 2 was cancelled; queue should be empty and active_count should still be 1!
                    self.assertEqual(q.queued_count, 0)
                    self.assertEqual(q.active_count, 1)

                # Now slot 1 is released
                self.assertEqual(q.active_count, 0)

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
