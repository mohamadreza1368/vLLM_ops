import time
from typing import List, Optional

from ..config import settings
from ..db.repositories.models import ModelRepository
from .vllm_client import get_vllm_client


class ModelService:
    """Discovers and caches available models from vLLM backend and verifies API key permissions."""

    _last_sync_time: float = 0.0

    @classmethod
    async def sync_from_vllm(cls, force: bool = False) -> List[str]:
        """Fetch active models from vLLM GET /v1/models and upsert into SQLite."""
        now = time.time()
        if not force and (now - cls._last_sync_time) < settings.model_cache_ttl:
            enabled_models = ModelRepository.list_enabled()
            return [m["name"] for m in enabled_models]

        try:
            client = get_vllm_client()
            models_data = await client.list_models()
            model_names = [m["id"] for m in models_data if "id" in m]

            if not model_names:
                # Fallback to configured default model
                model_names = [settings.default_model]

            ModelRepository.sync_models(model_names)
            cls._last_sync_time = now
            return model_names
        except Exception:
            # Fallback to local DB list on connection error
            enabled_models = ModelRepository.list_enabled()
            names = [m["name"] for m in enabled_models]
            if not names:
                names = [settings.default_model]
                ModelRepository.sync_models(names)
            return names

    @staticmethod
    def is_model_allowed(api_key_id: int, model_name: str) -> bool:
        """Check if an API key is authorized to use the specified model."""
        allowed = ModelRepository.get_allowed_model_names_for_key(api_key_id)
        if not allowed:
            return True
        return (model_name in allowed) or any(
            allowed_name.startswith(f"{model_name}:") for allowed_name in allowed
        )
