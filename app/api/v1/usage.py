from fastapi import APIRouter, Depends
from typing import Dict, Any
from ...db.repositories.logs import LogRepository
from ..deps import require_api_key

router = APIRouter()

@router.get("/usage", summary="Get API Key Token Usage")
async def get_usage(key_id: int = Depends(require_api_key)) -> Dict[str, Any]:
    """
    Returns the total cumulative token usage for the authenticated API key,
    formatted as an OpenAI-compatible usage object.
    """
    stats = LogRepository.get_key_token_stats(int(key_id))
    model_stats = LogRepository.get_model_distribution_for_key(int(key_id))
    
    return {
        "usage": {
            "prompt_tokens": stats.get("prompt_tokens", 0),
            "completion_tokens": stats.get("completion_tokens", 0),
            "total_tokens": stats.get("total_tokens", 0),
            "prompt_tokens_details": {
                "cached_tokens": stats.get("cached_tokens", 0)
            },
            "completion_tokens_details": {
                "reasoning_tokens": 0
            }
        },
        "model_stats": model_stats
    }
