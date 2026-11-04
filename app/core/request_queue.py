import asyncio
import bisect
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

from ..config import settings
from .exceptions import OpenAIException


class ServiceUnavailableException(OpenAIException):
    def __init__(self, message: str = "Server request queue is full. Please try again later."):
        super().__init__(
            status_code=503,
            message=message,
            error_type="service_unavailable",
            code="queue_full",
            headers={"Retry-After": "5"},
        )


class _QueueWaiter:
    """Represents a waiting request in the queue."""

    def __init__(self, priority: int, seq: int, queue_type: str = "priority"):
        # 1 = VIP / Head-of-line, 2 = Normal
        self.priority: int = 1 if priority == 1 else 2
        self.seq: int = seq
        self.queue_type: str = queue_type.lower()
        self.event: asyncio.Event = asyncio.Event()
        self.acquired: bool = False

    @property
    def sort_key(self) -> Tuple[int, int]:
        if self.queue_type == "fifo":
            return (0, self.seq)
        elif self.queue_type == "lifo":
            return (0, -self.seq)
        else:
            # Priority mode: Priority 1 first, then Priority 2; FIFO within tier
            return (self.priority, self.seq)


class RequestQueue:
    """
    Asynchronous Request Queue & Concurrency Limiter for vLLM Gateway.
    - Manages concurrency threshold to protect vLLM server from overload.
    - Supports priority queueing (VIP tier vs Normal tier).
    - Emits SSE keep-alive heartbeats during queue wait times.
    """

    def __init__(self):
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._active_count: int = 0
        self._seq: int = 0
        self._waiters: List[_QueueWaiter] = []
        self._total_processed: int = 0

    def _get_lock(self) -> asyncio.Lock:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._lock is None or (loop is not None and self._lock_loop != loop):
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    @property
    def active_count(self) -> int:
        return self._active_count

    @property
    def queued_count(self) -> int:
        return len(self._waiters)

    @property
    def total_processed(self) -> int:
        return self._total_processed

    def stats(self) -> Dict[str, Any]:
        p1_count = sum(1 for w in self._waiters if w.priority == 1)
        p2_count = sum(1 for w in self._waiters if w.priority == 2)
        q_type = settings.queue_type
        return {
            "active_requests": self._active_count,
            "queued_requests": len(self._waiters),
            "queued_priority_1": p1_count,
            "queued_priority_2": p2_count,
            "queue_type": q_type,
            "max_concurrent": settings.max_concurrent_requests,
            "max_queue_size": settings.max_queue_size,
            "priority_enabled": (q_type == "priority"),
            "total_processed": self._total_processed,
        }

    async def _enter_queue(self, priority: int = 2) -> Optional[_QueueWaiter]:
        """Attempt to acquire a concurrency slot immediately or enqueue."""
        async with self._get_lock():
            q_type = settings.queue_type
            effective_priority = 1 if priority == 1 else 2
            max_concurrent = settings.max_concurrent_requests
            max_queue = settings.max_queue_size

            if len(self._waiters) >= max_queue:
                raise ServiceUnavailableException(
                    f"Server request queue is full ({len(self._waiters)}/{max_queue})."
                )

            if self._active_count < max_concurrent:
                self._active_count += 1
                self._total_processed += 1
                return None

            self._seq += 1
            waiter = _QueueWaiter(priority=effective_priority, seq=self._seq, queue_type=q_type)

            keys = [w.sort_key for w in self._waiters]
            idx = bisect.bisect_right(keys, waiter.sort_key)
            self._waiters.insert(idx, waiter)
            return waiter

    async def _release_slot(self) -> None:
        """Release active slot to next waiting request."""
        async with self._get_lock():
            if self._waiters:
                next_waiter = self._waiters.pop(0)
                next_waiter.acquired = True
                self._total_processed += 1
                next_waiter.event.set()
            else:
                self._active_count = max(0, self._active_count - 1)

    async def _cancel_wait(self, waiter: _QueueWaiter) -> None:
        """Handle client disconnection while waiting in queue."""
        async with self._get_lock():
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            elif waiter.acquired:
                if self._waiters:
                    next_waiter = self._waiters.pop(0)
                    next_waiter.acquired = True
                    self._total_processed += 1
                    next_waiter.event.set()
                else:
                    self._active_count = max(0, self._active_count - 1)

    @asynccontextmanager
    async def acquire(self, priority: int = 2):
        """Acquire a processing slot with priority scheduling."""
        waiter = await self._enter_queue(priority=priority)
        acquired = False
        if waiter is None:
            acquired = True
        else:
            try:
                await waiter.event.wait()
                acquired = True
            except BaseException:
                await self._cancel_wait(waiter)
                raise

        try:
            yield
        finally:
            if acquired:
                await self._release_slot()

    async def wait_in_queue(
        self,
        priority: int = 2,
        interval: float = 3.0,
        is_disconnected: Optional[Any] = None,
    ):
        """
        Enter queue and yield ': keep-alive\\n\\n' while waiting.
        When slot is acquired, generator completes cleanly.
        Guarantees safe cancellation and slot cleanup without double-releases.
        """
        waiter = await self._enter_queue(priority=priority)
        if waiter is None:
            # Acquired immediate slot
            return

        try:
            while not waiter.event.is_set():
                if is_disconnected and await is_disconnected():
                    raise asyncio.CancelledError()
                try:
                    await asyncio.wait_for(waiter.event.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    if is_disconnected and await is_disconnected():
                        raise asyncio.CancelledError()
                    yield ": keep-alive\n\n"
        except BaseException:
            await self._cancel_wait(waiter)
            raise


request_queue = RequestQueue()
