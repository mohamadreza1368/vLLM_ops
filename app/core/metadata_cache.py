import threading
import time
from typing import Any, Dict, Optional, Set


class MetadataCache:
    """
    High-performance In-Memory Cache for API Keys, Permissions, and Model Aliases.
    Dramatically reduces SQLite load by serving auth lookups and routing in < 0.05ms.
    """

    def __init__(self, default_ttl: int = 60, max_entries: int = 2000):
        self._default_ttl = default_ttl
        self._max_entries = max_entries
        self._lock = threading.Lock()

        # Cache stores
        self._keys_by_hash: Dict[str, Dict[str, Any]] = {}
        self._models_by_key_id: Dict[int, Dict[str, Any]] = {}
        self._aliases_by_key_id: Dict[int, Dict[str, Any]] = {}
        self._key_id_to_hash: Dict[int, str] = {}

        # Telemetry
        self._hits = 0
        self._misses = 0

    def get_api_key(self, key_hash: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached API Key metadata dict if not expired."""
        now = time.time()
        with self._lock:
            entry = self._keys_by_hash.get(key_hash)
            if entry is None:
                self._misses += 1
                return None
            if now > entry["expires_at"]:
                self._keys_by_hash.pop(key_hash, None)
                self._misses += 1
                return None

            self._hits += 1
            return dict(entry["data"])

    def set_api_key(self, key_hash: str, key_row: Any, ttl: Optional[int] = None) -> None:
        """Store API key metadata in cache."""
        now = time.time()
        ttl_val = ttl if ttl is not None else self._default_ttl
        data = dict(key_row) if key_row is not None else {}
        key_id = data.get("id")

        with self._lock:
            if len(self._keys_by_hash) >= self._max_entries:
                # Evict expired entries
                expired = [k for k, v in self._keys_by_hash.items() if now > v["expires_at"]]
                for k in expired:
                    self._keys_by_hash.pop(k, None)
                if len(self._keys_by_hash) >= self._max_entries:
                    oldest = next(iter(self._keys_by_hash))
                    self._keys_by_hash.pop(oldest, None)

            self._keys_by_hash[key_hash] = {
                "data": data,
                "expires_at": now + ttl_val,
            }
            if key_id:
                self._key_id_to_hash[int(key_id)] = key_hash

    def get_allowed_models(self, api_key_id: int) -> Optional[Set[str]]:
        """Retrieve cached set of allowed model names for a key."""
        now = time.time()
        with self._lock:
            entry = self._models_by_key_id.get(api_key_id)
            if entry is None:
                self._misses += 1
                return None
            if now > entry["expires_at"]:
                self._models_by_key_id.pop(api_key_id, None)
                self._misses += 1
                return None

            self._hits += 1
            return set(entry["data"])

    def set_allowed_models(self, api_key_id: int, models: Set[str], ttl: Optional[int] = None) -> None:
        """Store allowed models set for a key."""
        now = time.time()
        ttl_val = ttl if ttl is not None else self._default_ttl
        with self._lock:
            self._models_by_key_id[api_key_id] = {
                "data": set(models),
                "expires_at": now + ttl_val,
            }

    def get_model_alias(self, api_key_id: int, alias_name: str) -> Optional[str]:
        """Look up target model for a given alias under a specific API key."""
        now = time.time()
        cleaned = alias_name.strip()
        with self._lock:
            entry = self._aliases_by_key_id.get(api_key_id)
            if entry is None:
                self._misses += 1
                return None
            if now > entry["expires_at"]:
                self._aliases_by_key_id.pop(api_key_id, None)
                self._misses += 1
                return None

            alias_map = entry["data"]
            if cleaned in alias_map:
                self._hits += 1
                return alias_map[cleaned]

            # Alias map exists in cache, but alias not defined -> fast miss
            self._misses += 1
            return None

    def set_model_aliases(self, api_key_id: int, alias_map: Dict[str, str], ttl: Optional[int] = None) -> None:
        """Store entire alias map for a key."""
        now = time.time()
        ttl_val = ttl if ttl is not None else self._default_ttl
        with self._lock:
            self._aliases_by_key_id[api_key_id] = {
                "data": dict(alias_map),
                "expires_at": now + ttl_val,
            }

    def set_single_alias(self, api_key_id: int, alias_name: str, target_model: str, ttl: Optional[int] = None) -> None:
        """Add or update a single alias in cache."""
        now = time.time()
        ttl_val = ttl if ttl is not None else self._default_ttl
        cleaned_alias = alias_name.strip()
        cleaned_target = target_model.strip()

        with self._lock:
            entry = self._aliases_by_key_id.get(api_key_id)
            if entry is None or now > entry["expires_at"]:
                self._aliases_by_key_id[api_key_id] = {
                    "data": {cleaned_alias: cleaned_target},
                    "expires_at": now + ttl_val,
                }
            else:
                entry["data"][cleaned_alias] = cleaned_target

    def invalidate_key(self, api_key_id: int) -> None:
        """Invalidate all cached metadata, permissions, and aliases for a key."""
        with self._lock:
            self._models_by_key_id.pop(api_key_id, None)
            self._aliases_by_key_id.pop(api_key_id, None)
            key_hash = self._key_id_to_hash.pop(api_key_id, None)
            if key_hash:
                self._keys_by_hash.pop(key_hash, None)

    def invalidate_hash(self, key_hash: str) -> None:
        """Invalidate cached API key by hash."""
        with self._lock:
            entry = self._keys_by_hash.pop(key_hash, None)
            if entry and "data" in entry and "id" in entry["data"]:
                key_id = entry["data"]["id"]
                self._key_id_to_hash.pop(key_id, None)
                self._models_by_key_id.pop(key_id, None)
                self._aliases_by_key_id.pop(key_id, None)

    def invalidate_all(self) -> None:
        """Purge entire metadata cache."""
        with self._lock:
            self._keys_by_hash.clear()
            self._models_by_key_id.clear()
            self._aliases_by_key_id.clear()
            self._key_id_to_hash.clear()

    def clear(self) -> None:
        """Alias for invalidate_all, conforming to cache clearing interface."""
        self.invalidate_all()

    def __len__(self) -> int:
        """Return number of cached API keys."""
        with self._lock:
            return len(self._keys_by_hash)

    def stats(self) -> Dict[str, Any]:
        """Telemetry statistics on cache performance."""
        with self._lock:
            total = self._hits + self._misses
            rate = round((self._hits / total * 100.0), 2) if total > 0 else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "total_lookups": total,
                "hit_rate_pct": rate,
                "cached_keys_count": len(self._keys_by_hash),
                "cached_permissions_count": len(self._models_by_key_id),
                "cached_aliases_count": len(self._aliases_by_key_id),
            }


# Global singleton instance
metadata_cache = MetadataCache()
