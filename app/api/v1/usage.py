from fastapi import APIRouter, Depends
from typing import Dict, Any
from ...db.repositories.logs import LogRepository
from ...db.repositories.api_keys import ApiKeyRepository
from ...core.security import utcnow_iso
from ..deps import require_api_key_for_usage

router = APIRouter()

@router.get("/usage", summary="Get API Key Token Usage")
async def get_usage(key_id: int = Depends(require_api_key_for_usage)) -> Dict[str, Any]:
    stats = LogRepository.get_key_token_stats(int(key_id))
    key_row = ApiKeyRepository.get_by_id(int(key_id))
    key_info = dict(key_row) if key_row else {}
    
    now = utcnow_iso()
    today = now[:10]
    if key_info.get("daily_reset_date") != today:
        key_info["daily_tokens_used"] = 0
    
    latest_log = LogRepository.get_latest_for_key(int(key_id))
    if latest_log:
        prompt = latest_log.get("prompt")
        completion = latest_log.get("completion")
        latest_log["prompt"] = (prompt[:250] + "...") if prompt and len(prompt) > 250 else prompt
        latest_log["completion"] = (completion[:250] + "...") if completion and len(completion) > 250 else completion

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
        "limits": {
            "daily_tokens_used": key_info.get("daily_tokens_used", 0),
            "daily_tokens_limit": key_info.get("daily_tokens_limit", 0),
            "total_tokens_used": key_info.get("tokens_used", 0),
            "total_tokens_limit": key_info.get("total_tokens_limit", 0)
        },
        "last_request": latest_log
    }
