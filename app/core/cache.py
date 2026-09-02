import copy
import hashlib
import json
import time
from typing import Any, Dict, List, Optional


class PromptCache:
    """
    High-performance In-Memory Prompt Cache with TTL.
    Caches responses to identical prompts to save GPU compute and provide < 1ms response latency.
    """

    def __init__(self, default_ttl: int = 3600, max_entries: int = 5000):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._default_ttl = default_ttl
        self._max_entries = max_entries

    def _generate_key(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Generate deterministic SHA-256 hash key for a request configuration."""
        normalized_data = {
            "model": model,
            "messages": messages,
            "temperature": round(temperature, 4) if temperature is not None else None,
            "max_tokens": max_tokens,
            "top_p": round(top_p, 4) if top_p is not None else None,
            "tools": tools,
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
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached response if exists and not expired."""
        key = self._generate_key(model, messages, temperature, max_tokens, top_p, tools)
        entry = self._cache.get(key)
        if entry is None:
            return None

        if time.time() > entry["expires_at"]:
            self._cache.pop(key, None)
            return None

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
    ) -> None:
        """Store response data in cache."""
        if len(self._cache) >= self._max_entries:
            self.purge_expired()
            if len(self._cache) >= self._max_entries:
                # Remove oldest entry
                oldest_key = next(iter(self._cache))
                self._cache.pop(oldest_key, None)

        key = self._generate_key(model, messages, temperature, max_tokens, top_p, tools)
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        self._cache[key] = {
            "data": copy.deepcopy(response_data),
            "expires_at": time.time() + ttl,
        }

    def purge_expired(self) -> int:
        """Remove all expired entries from cache."""
        now = time.time()
        expired_keys = [k for k, v in self._cache.items() if now > v["expires_at"]]
        for k in expired_keys:
            self._cache.pop(k, None)
        return len(expired_keys)

    def clear(self) -> None:
        """Flush entire cache."""
        self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)


prompt_cache = PromptCache()
