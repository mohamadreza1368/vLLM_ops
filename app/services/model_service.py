import time
from typing import List, Optional

from ..config import settings
from ..db.repositories.models import ModelRepository
from .vllm_client import get_gemma_client, get_vllm_client


class ModelService:
    """Discovers and caches available models from all vLLM backends and verifies API key permissions."""

    _last_sync_time: float = 0.0

    @classmethod
    async def sync_from_vllm(cls, force: bool = False, db_path: Optional[str] = None) -> List[str]:
        """Fetch active models from both primary (Qwen) and secondary (Gemma) vLLM servers and upsert into SQLite."""
        now = time.time()
        if not force and (now - cls._last_sync_time) < settings.model_cache_ttl:
            enabled_models = ModelRepository.list_enabled(db_path=db_path)
            return [m["name"] for m in enabled_models]

        try:
            client_qwen = get_vllm_client()
            client_gemma = get_gemma_client()

            models_qwen: List[dict] = []
            models_gemma: List[dict] = []

            try:
                models_qwen = await client_qwen.list_models()
            except Exception:
                pass

            try:
                models_gemma = await client_gemma.list_models()
            except Exception:
                pass

            discovered = set()
            for m in models_qwen:
                if isinstance(m, dict) and "id" in m and m["id"]:
                    discovered.add(m["id"])
            for m in models_gemma:
                if isinstance(m, dict) and "id" in m and m["id"]:
                    discovered.add(m["id"])

            # Ensure default models are registered even if servers are starting up
            if settings.default_model:
                discovered.add(settings.default_model)
            if settings.gemma_model_name:
                discovered.add(settings.gemma_model_name)

            model_names = sorted(list(discovered))
            ModelRepository.sync_models(model_names, db_path=db_path)
            cls._last_sync_time = now
            return model_names
        except Exception:
            # Fallback to local DB list on connection error
            enabled_models = ModelRepository.list_enabled(db_path=db_path)
            names = [m["name"] for m in enabled_models]
            if not names:
                names = [settings.default_model, settings.gemma_model_name]
                ModelRepository.sync_models(names, db_path=db_path)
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
