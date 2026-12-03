import re
import time
from fastapi import APIRouter, Depends, HTTPException, status

from ...db.repositories.models import ModelAliasRepository, ModelRepository
from ...schemas.openai import (
    ModelAliasItem,
    ModelAliasListResponse,
    ModelListResponse,
    ModelObject,
    ModelRenameRequest,
    ModelRenameResponse,
)
from ...services.model_service import ModelService
from ..deps import require_api_key

router = APIRouter()


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List Models",
    description="Discover active models available on the vLLM backend, filtered by API key permissions, including user-defined aliases.",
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

    # 3. Include user-defined private aliases
    user_aliases = ModelAliasRepository.list_aliases_for_key(key_id)
    seen_ids = set(m.id for m in model_objects)
    for alias_row in user_aliases:
        alias_name = alias_row["alias_name"]
        if alias_name not in seen_ids:
            seen_ids.add(alias_name)
            model_objects.append(
                ModelObject(
                    id=alias_name,
                    object="model",
                    created=created_timestamp,
                    owned_by="user-alias",
                )
            )

    # 4. Include 'default' alias pointing to the default model
    if "default" not in seen_ids:
        model_objects.append(
            ModelObject(
                id="default",
                object="model",
                created=created_timestamp,
                owned_by="system",
            )
        )

    return ModelListResponse(object="list", data=model_objects)


@router.post(
    "/models/rename",
    response_model=ModelRenameResponse,
    summary="Rename / Set Model Alias",
    description="Assign a custom per-user model alias (e.g. 'fast-qwen' for 'Qwen/Qwen3.8-27B-FP8'). Strictly isolated to the authenticated API key.",
)
@router.post(
    "/rename",
    response_model=ModelRenameResponse,
    include_in_schema=False,
)
async def rename_model(
    body: ModelRenameRequest,
    key_id: int = Depends(require_api_key),
):
    target = (body.model or body.target_model or body.original_model or "").strip()
    alias = (body.alias or body.new_name or "").strip()

    if not target or not alias:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both target model (model/target_model) and custom alias (alias/new_name) must be provided.",
        )

    if not re.match(r"^[a-zA-Z0-9._:/-]{1,128}$", alias):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid alias format. Only letters, numbers, '.', '_', '-', '/', and ':' (max 128 chars) are allowed.",
        )

    if target == alias:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Alias name cannot be identical to target model name.",
        )

    # Validate that user is allowed to access target model
    if not ModelService.is_model_allowed(key_id, target):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to access model '{target}' to create an alias.",
        )

    ModelAliasRepository.set_alias(key_id, alias, target)

    return ModelRenameResponse(
        status="success",
        alias=alias,
        target_model=target,
        message=f"Model '{target}' successfully aliased as '{alias}' for your API key.",
    )


@router.get(
    "/models/aliases",
    response_model=ModelAliasListResponse,
    summary="List User Model Aliases",
    description="List all private model aliases defined by the authenticated API key.",
)
@router.get(
    "/models/rename",
    response_model=ModelAliasListResponse,
    include_in_schema=False,
)
async def list_model_aliases(key_id: int = Depends(require_api_key)):
    rows = ModelAliasRepository.list_aliases_for_key(key_id)
    items = [
        ModelAliasItem(
            id=row["id"],
            alias_name=row["alias_name"],
            target_model=row["target_model"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        for row in rows
    ]
    return ModelAliasListResponse(status="success", aliases=items)


@router.delete(
    "/models/rename/{alias_name}",
    summary="Delete Model Alias",
    description="Delete a private model alias previously configured by the authenticated API key.",
)
@router.delete(
    "/rename/{alias_name}",
    include_in_schema=False,
)
async def delete_model_alias(alias_name: str, key_id: int = Depends(require_api_key)):
    deleted = ModelAliasRepository.delete_alias(key_id, alias_name.strip())
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alias '{alias_name}' not found for your API key.",
        )
    return {
        "status": "success",
        "alias": alias_name,
        "message": f"Alias '{alias_name}' successfully removed.",
    }
