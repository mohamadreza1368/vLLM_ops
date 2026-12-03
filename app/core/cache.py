import copy
import hashlib
import json
import threading
import time
from typing import Any, Dict, List, Optional


class PromptCache:
    """
    High-performance In-Memory Prompt Cache with TTL and Thread-Safety.
    Caches responses to identical prompts to save GPU compute and provide < 1ms response latency.
    """

    def __init__(self, default_ttl: int = 3600, max_entries: int = 5000):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._default_ttl = default_ttl
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _generate_key(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tenant_id: Optional[Any] = None,
    ) -> str:
        """Generate deterministic SHA-256 hash key for a request configuration."""
        normalized_data = {
            "model": model,
            "messages": messages,
            "temperature": round(temperature, 4) if temperature is not None else None,
            "max_tokens": max_tokens,
            "top_p": round(top_p, 4) if top_p is not None else None,
            "tools": tools,
            "tenant_id": tenant_id,
        }
        serialized = json.dumps(normalized_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tenant_id: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached response if exists and not expired."""
        key = self._generate_key(model, messages, temperature, max_tokens, top_p, tools, tenant_id=tenant_id)
        now = time.time()

        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._misses += 1
                return None

            if now > entry["expires_at"]:
                self._cache.pop(key, None)
                self._misses += 1
                return None

            self._hits += 1
            # Return a deep copy so callers cannot mutate the cache
            return copy.deepcopy(entry["data"])

    def set(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        response_data: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tenant_id: Optional[Any] = None,
    ) -> None:
        """Store response data in cache."""
        key = self._generate_key(model, messages, temperature, max_tokens, top_p, tools, tenant_id=tenant_id)
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        now = time.time()

        with self._lock:
            if len(self._cache) >= self._max_entries:
                # Purge expired
                expired_keys = [k for k, v in self._cache.items() if now > v["expires_at"]]
                for k in expired_keys:
                    self._cache.pop(k, None)

                if len(self._cache) >= self._max_entries:
                    # Remove oldest entry
                    oldest_key = next(iter(self._cache))
                    self._cache.pop(oldest_key, None)

            self._cache[key] = {
                "data": copy.deepcopy(response_data),
                "expires_at": now + ttl,
            }

    def purge_expired(self) -> int:
        """Remove all expired entries from cache."""
        now = time.time()
        with self._lock:
            expired_keys = [k for k, v in self._cache.items() if now > v["expires_at"]]
            for k in expired_keys:
                self._cache.pop(k, None)
            return len(expired_keys)

    def clear(self) -> None:
        """Flush entire cache."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> Dict[str, Any]:
        """Return cache hit/miss statistics."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total * 100.0) if total > 0 else 0.0
            return {
                "items_count": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_pct": round(hit_rate, 2),
            }

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)


prompt_cache = PromptCache()
