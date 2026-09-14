import os

file_path = 'app/api/v1/usage.py'
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

replacement = """from fastapi import APIRouter, Depends
from typing import Dict, Any
from ...db.repositories.logs import LogRepository
from ...db.repositories.api_keys import ApiKeyRepository
from ...core.security import utcnow_iso
from ..deps import require_api_key

router = APIRouter()

@router.get("/usage", summary="Get API Key Token Usage")
async def get_usage(key_id: int = Depends(require_api_key)) -> Dict[str, Any]:
    stats = LogRepository.get_key_token_stats(int(key_id))
    key_row = ApiKeyRepository.get_by_id(int(key_id))
    key_info = dict(key_row) if key_row else {}
    
    now = utcnow_iso()
    today = now[:10]
    if key_info.get("daily_reset_date") != today:
        key_info["daily_tokens_used"] = 0
    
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
        }
    }
"""

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(replacement)

print("Updated usage.py")

