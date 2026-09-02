import time
from fastapi import APIRouter, Depends

from ...db.repositories.models import ModelRepository
from ...schemas.openai import ModelListResponse, ModelObject
from ...services.model_service import ModelService
from ..deps import require_api_key

router = APIRouter()


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List Models",
    description="Discover active models available on the vLLM backend, filtered by API key permissions.",
)
async def list_models(key_id: int = Depends(require_api_key)):
    # 1. Sync active models from vLLM backend if cache expired
    await ModelService.sync_from_vllm()

    # 2. Get allowed models for this specific API key
    allowed_names = ModelRepository.get_allowed_model_names_for_key(key_id)

    created_timestamp = int(time.time())
    model_objects = [
        ModelObject(
            id=name,
            object="model",
            created=created_timestamp,
            owned_by="vllm",
        )
        for name in sorted(allowed_names)
    ]

    return ModelListResponse(object="list", data=model_objects)
