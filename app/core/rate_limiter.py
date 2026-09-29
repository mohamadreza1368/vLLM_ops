import time
import threading
from collections import defaultdict, deque
from typing import Dict, Tuple


class SlidingWindowRateLimiter:
    """
    Thread-safe, high-speed in-memory rate limiter using sliding window algorithm.
    Tracks timestamps of requests per API key over a 60-second window.
    """

    def __init__(self, window_seconds: int = 60):
        self.window_seconds = window_seconds
        self._key_windows: Dict[int, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_consume(self, key_id: int, rpm_limit: int) -> Tuple[bool, int, int]:
        """
        Check if request is permitted under rpm_limit. If permitted, records timestamp.
        Returns: (allowed: bool, remaining_requests: int, retry_after_seconds: int)
        """
        now = time.time()
        window_start = now - self.window_seconds

        with self._lock:
            timestamps = self._key_windows[key_id]

            # Purge timestamps older than the sliding window
            while timestamps and timestamps[0] < window_start:
                timestamps.popleft()

            current_count = len(timestamps)

            if current_count >= rpm_limit:
                # Rate limit exceeded: calculate wait time until oldest request leaves window
                oldest_timestamp = timestamps[0]
                retry_after = max(1, int(oldest_timestamp + self.window_seconds - now) + 1)
                return False, 0, retry_after

            # Permit request and record timestamp
            timestamps.append(now)
            remaining = max(0, rpm_limit - current_count - 1)
            
            # Lazy cleanup for memory leak prevention
            if len(self._key_windows) > 5000:
                self._lazy_cleanup(window_start)
                
            return True, remaining, 0

    def get_usage(self, key_id: int) -> int:
        """Get current active requests in window for a key."""
        now = time.time()
        window_start = now - self.window_seconds
        
        with self._lock:
            timestamps = self._key_windows[key_id]
            while timestamps and timestamps[0] < window_start:
                timestamps.popleft()
            return len(timestamps)

    def reset_key(self, key_id: int) -> None:
        """Reset rate limit history for a specific key."""
        with self._lock:
            self._key_windows.pop(key_id, None)

    def reset_all(self) -> None:
        """Clear all rate limit histories."""
        with self._lock:
            self._key_windows.clear()
            
    def _lazy_cleanup(self, window_start: float) -> None:
        empty_keys = []
        for k, timestamps in self._key_windows.items():
            while timestamps and timestamps[0] < window_start:
                timestamps.popleft()
            if not timestamps:
                empty_keys.append(k)
        for k in empty_keys:
            self._key_windows.pop(k, None)


rate_limiter = SlidingWindowRateLimiter()
dashboard_rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
