import copy
import hashlib
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


PERSIAN_STOP_WORDS = {
    "است", "هست", "بود", "شد", "شدن", "دارد", "دارند", "چیست", "کیست", "کجاست", "چگونه", "چطور", "چرا",
    "آیا", "چه", "کدام", "این", "آن", "برای", "با", "در", "از", "به", "تا", "یک", "را", "که", "روی", "توی",
    "های", "ها", "کنم", "کردن", "کنیم", "دهید", "لطفا", "میشه", "می", "نمودن", "باشید", "باشند",
    "روش", "نحوه", "طریقه", "طرز", "دستور", "مورد", "درباره", "راه", "راهنمای"
}

ENGLISH_STOP_WORDS = {
    "is", "are", "was", "were", "the", "a", "an", "what", "how", "why", "where", "when", "who", "which",
    "in", "on", "at", "to", "for", "of", "with", "by", "do", "does", "did", "can", "could", "i", "me", "my",
    "please", "tell", "explain", "show", "give", "would", "should"
}

STOP_WORDS = PERSIAN_STOP_WORDS | ENGLISH_STOP_WORDS


@dataclass
class SemanticEntry:
    vector: np.ndarray
    prompt_text: str
    messages: List[Dict[str, Any]]
    response_data: Dict[str, Any]
    created_at: float
    expires_at: float
    system_hash: str = ""
    temperature: Optional[float] = None
    tools: Optional[List[Dict[str, Any]]] = None


class SemanticCache:
    """
    High-performance In-Memory Vector Similarity Cache for LLM Completions.
    Matches semantically equivalent queries using normalized n-gram feature hashing
    and cosine distance, returning cached answers in < 15ms without touching the GPU.
    """

    def __init__(
        self,
        default_ttl: int = 3600,
        threshold: float = 0.70,
        max_entries: int = 5000,
        vector_dim: int = 2048,
    ):
        self._default_ttl = default_ttl
        self._threshold = threshold
        self._max_entries = max_entries
        self._vector_dim = vector_dim
        self._lock = threading.Lock()

        # Model-scoped storage: model_name -> List[SemanticEntry]
        self._cache_by_model: Dict[str, List[SemanticEntry]] = {}

        # Telemetry
        self._hits = 0
        self._misses = 0

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, val: float) -> None:
        self._threshold = max(0.0, min(1.0, float(val)))

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize Persian and English text and strip punctuation."""
        if not text:
            return ""
        # Persian letter standardization (ي -> ی, ك -> ک)
        text = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
        text = text.replace("\u200c", " ")  # ZWNJ to space
        text = text.lower().strip()
        text = re.sub(r'[\?؟!,\.:;\"\'\(\)\[\]{}<>/\\|`~@#\$%\^&\*\-_=+]', " ", text)
        return text

    @classmethod
    def _extract_features(cls, text: str) -> List[str]:
        """Extract word unigrams, bigrams, and character subword n-grams."""
        norm = cls._normalize_text(text)
        words = [w for w in norm.split() if w and w not in STOP_WORDS]

        features: List[str] = []
        for w in words:
            features.append(f"W_{w}")
            # Character 3-4 n-grams for root/affix matching
            if len(w) >= 3:
                for n in (3, 4):
                    for i in range(len(w) - n + 1):
                        features.append(f"C_{w[i:i+n]}")

        # Word bigrams for syntactic context
        for i in range(len(words) - 1):
            features.append(f"B_{words[i]}_{words[i+1]}")

        return features

    def vectorize(self, text: str) -> np.ndarray:
        """
        Convert text into a normalized L2 unit vector in dense float32 space.
        Uses feature hashing with sublinear frequency weighting.
        """
        feats = self._extract_features(text)
        vec = np.zeros(self._vector_dim, dtype=np.float32)
        if not feats:
            return vec

        counts = Counter(feats)
        dim = self._vector_dim
        for f, count in counts.items():
            h = int(hashlib.md5(f.encode("utf-8")).hexdigest()[:8], 16)
            idx = h % dim
            sign = 1.0 if (h & 1) else -1.0
            weight = 4.0 if f.startswith("W_") else (2.0 if f.startswith("B_") else 0.2)
            tf = (1.0 + math.log(float(count))) * weight
            vec[idx] += sign * tf

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    @staticmethod
    def extract_system_and_user_text(messages: List[Dict[str, Any]]) -> Tuple[str, str]:
        """
        Separates static system prompt instructions from dynamic user queries.
        - system_text: used to ensure agent instructions/system roles match.
        - user_text: the actual queries sent by the user, used for semantic similarity calculation.
        """
        system_parts: List[str] = []
        user_parts: List[str] = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                ]
                content = " ".join(text_parts)
            if isinstance(content, str) and content.strip():
                if role == "system":
                    system_parts.append(content.strip())
                elif role == "user":
                    user_parts.append(content.strip())
        system_text = "\n".join(system_parts) if system_parts else ""
        user_text = "\n".join(user_parts) if user_parts else ""
        return system_text, user_text

    @classmethod
    def extract_prompt_text(cls, messages: List[Dict[str, Any]]) -> str:
        """Extract user query text for semantic comparison (backward-compatible)."""
        _, user_text = cls.extract_system_and_user_text(messages)
        return user_text

    def get(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], float, Optional[str]]:
        """
        Search for a semantically similar cached completion.
        Returns: (cached_response_dict, best_similarity_score, matched_prompt_text)
        """
        if tools:
            # Autonomous agent tool calling requires fresh, deterministic tool dispatch
            return None, 0.0, None

        system_text, user_text = self.extract_system_and_user_text(messages)
        if not user_text:
            return None, 0.0, None

        system_hash = hashlib.sha256(system_text.encode("utf-8")).hexdigest() if system_text else ""
        query_vec = self.vectorize(user_text)
        if np.linalg.norm(query_vec) == 0:
            return None, 0.0, None

        now = time.time()
        best_entry: Optional[SemanticEntry] = None
        best_sim = 0.0

        with self._lock:
            entries = self._cache_by_model.get(model, [])
            if not entries:
                self._misses += 1
                return None, 0.0, None

            # Filter valid (unexpired) entries that match the system instruction hash
            valid_entries = [
                e for e in entries
                if now <= e.expires_at and getattr(e, "system_hash", "") == system_hash
            ]
            if len(valid_entries) != len(entries):
                self._cache_by_model[model] = [e for e in entries if now <= e.expires_at]
                entries = valid_entries
            else:
                entries = valid_entries

            if not entries:
                self._misses += 1
                return None, 0.0, None

            # Matrix dot product for microsecond vector comparison
            # Each entry.vector is L2 normalized, so dot product == cosine similarity
            matrix = np.array([e.vector for e in entries], dtype=np.float32)
            similarities = np.dot(matrix, query_vec)

            max_idx = int(np.argmax(similarities))
            max_sim = float(similarities[max_idx])

            if max_sim >= self._threshold:
                best_sim = max_sim
                best_entry = entries[max_idx]
                self._hits += 1
                # Move to end for LRU freshness
                entries.append(entries.pop(max_idx))
                return copy.deepcopy(best_entry.response_data), best_sim, best_entry.prompt_text

            self._misses += 1
            return None, max_sim, None

    def set(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        response_data: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Store completion and its semantic vector in cache."""
        if tools:
            # Never semantically cache tool-calling agent completions
            return

        system_text, user_text = self.extract_system_and_user_text(messages)
        if not user_text:
            return

        vector = self.vectorize(user_text)
        if np.linalg.norm(vector) == 0:
            return

        system_hash = hashlib.sha256(system_text.encode("utf-8")).hexdigest() if system_text else ""
        now = time.time()
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        entry = SemanticEntry(
            vector=vector,
            prompt_text=user_text,
            messages=messages,
            response_data=copy.deepcopy(response_data),
            created_at=now,
            expires_at=now + ttl,
            system_hash=system_hash,
            temperature=temperature,
            tools=tools,
        )

        with self._lock:
            if model not in self._cache_by_model:
                self._cache_by_model[model] = []

            entries = self._cache_by_model[model]

            # Check total entries across all models to enforce max_entries
            total_count = sum(len(lst) for lst in self._cache_by_model.values())
            if total_count >= self._max_entries:
                # Evict oldest entry across models
                oldest_model = None
                oldest_time = float("inf")
                for m_key, m_list in self._cache_by_model.items():
                    if m_list and m_list[0].created_at < oldest_time:
                        oldest_time = m_list[0].created_at
                        oldest_model = m_key
                if oldest_model and self._cache_by_model[oldest_model]:
                    self._cache_by_model[oldest_model].pop(0)

            entries.append(entry)

    def stats(self) -> Dict[str, Any]:
        """Telemetry statistics on semantic cache performance."""
        with self._lock:
            total = self._hits + self._misses
            rate = round((self._hits / total * 100.0), 2) if total > 0 else 0.0
            entries_count = sum(len(lst) for lst in self._cache_by_model.values())
            return {
                "hits": self._hits,
                "misses": self._misses,
                "total_lookups": total,
                "hit_rate_pct": rate,
                "total_entries": entries_count,
                "threshold": self._threshold,
            }

    def clear(self) -> None:
        """Clear all cached semantic items."""
        with self._lock:
            self._cache_by_model.clear()
            self._hits = 0
            self._misses = 0


# Global singleton instance
semantic_cache = SemanticCache()
