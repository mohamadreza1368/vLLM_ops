import time
from typing import List, Optional

from ..config import settings
from ..db.repositories.models import ModelAliasRepository, ModelRepository
from .vllm_client import get_vllm_client


from ..core.metadata_cache import metadata_cache


class ModelService:
    """Discovers and caches available models from the vLLM backend and verifies API key permissions."""

    _last_sync_time: float = 0.0

    @classmethod
    async def sync_from_vllm(cls, force: bool = False, db_path: Optional[str] = None) -> List[str]:
        """Fetch active models from primary (Qwen) vLLM server and upsert into SQLite."""
        now = time.time()
        if not force and (now - cls._last_sync_time) < settings.model_cache_ttl:
            enabled_models = ModelRepository.list_enabled(db_path=db_path)
            return [m["name"] for m in enabled_models]

        try:
            client_qwen = get_vllm_client()

            models_qwen: List[dict] = []

            try:
                models_qwen = await client_qwen.list_models()
            except Exception:
                pass

            discovered = set()
            for m in models_qwen:
                if isinstance(m, dict) and "id" in m and m["id"]:
                    discovered.add(m["id"])

            # Ensure default model is registered even if server is starting up
            if settings.default_model:
                discovered.add(settings.default_model)

            model_names = sorted(list(discovered))
            ModelRepository.sync_models(model_names, db_path=db_path)
            cls._last_sync_time = now
            return model_names
        except Exception:
            # Fallback to local DB list on connection error
            enabled_models = ModelRepository.list_enabled(db_path=db_path)
            names = [m["name"] for m in enabled_models]
            if not names:
                names = [settings.default_model]
                ModelRepository.sync_models(names, db_path=db_path)
            return names

    @classmethod
    def resolve_model_name(cls, api_key_id: int, model_name: Optional[str], db_path: Optional[str] = None) -> str:
        """
        Resolves a model name for an API key.
        1. If empty or 'default' or 'auto', returns settings.default_model.
        2. If the user has defined an alias for this model_name, returns the target model.
        3. If model matches model_display_name or clean basename, returns settings.default_model.
        4. Otherwise returns model_name unmodified.
        """
        if not model_name or str(model_name).strip().lower() in ("default", "none", "auto", ""):
            return settings.default_model

        model_name_clean = str(model_name).strip()

        target = None
        if settings.enable_metadata_cache and db_path is None:
            target = metadata_cache.get_model_alias(api_key_id, model_name_clean)

        if target is None:
            target = ModelAliasRepository.get_target_model(api_key_id, model_name_clean, db_path=db_path)
            if target and settings.enable_metadata_cache and db_path is None:
                metadata_cache.set_single_alias(api_key_id, model_name_clean, target, ttl=settings.metadata_cache_ttl)

        if target:
            return target

        # Match display name (e.g. "Qwen 3.8-27B") or clean basename
        if model_name_clean.lower() in (
            settings.model_display_name.lower(),
            settings.default_model.split("/")[-1].lower(),
        ):
            return settings.default_model

        return model_name_clean

    @classmethod
    def is_model_allowed(cls, api_key_id: int, model_name: str, db_path: Optional[str] = None) -> bool:
        """Check if an API key is authorized to use the specified model (resolving aliases first)."""
        resolved = cls.resolve_model_name(api_key_id, model_name, db_path=db_path)

        allowed = None
        if settings.enable_metadata_cache and db_path is None:
            allowed = metadata_cache.get_allowed_models(api_key_id)

        if allowed is None:
            allowed = ModelRepository.get_allowed_model_names_for_key(api_key_id, db_path=db_path)
            if settings.enable_metadata_cache and db_path is None:
                metadata_cache.set_allowed_models(api_key_id, allowed, ttl=settings.metadata_cache_ttl)

        if not allowed:
            return True
        return (resolved in allowed) or any(
            allowed_name.startswith(f"{resolved}:") for allowed_name in allowed
        )
