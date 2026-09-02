from typing import Optional
from ..db.repositories.api_keys import ApiKeyRepository
from ..db.repositories.logs import LogRepository


def log_api_request(
    api_key_id: int,
    endpoint: str,
    model: Optional[str],
    prompt: Optional[str],
    total_tokens: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached: int = 0,
) -> None:
    """Non-blocking background logging for API requests and quota consumption."""
    try:
        # 1. Update API Key usage counters
        ApiKeyRepository.record_usage(
            key_id=api_key_id,
            tokens_spent=total_tokens,
        )

        # 2. Record individual request log
        LogRepository.create_log(
            api_key_id=api_key_id,
            endpoint=endpoint,
            model=model,
            prompt=prompt,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached=cached,
        )
    except Exception as exc:
        print(f"[Convertot vLLM] Background logging error: {exc}")
