import logging
from typing import Optional

from ..db.repositories.api_keys import ApiKeyRepository
from ..db.repositories.logs import LogRepository

logger = logging.getLogger(__name__)


def log_api_request(
    api_key_id: int,
    endpoint: str,
    model: Optional[str],
    prompt: Optional[str],
    total_tokens: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached: int = 0,
    completion: Optional[str] = None,
    cached_tokens: int = 0,
) -> None:
    """Non-blocking background logging for API requests and quota consumption using repositories."""
    try:
        # 1. Update API Key usage counters atomically (always updated for quota tracking)
        ApiKeyRepository.record_usage(key_id=api_key_id, tokens_spent=total_tokens)

        # 2. Check if request payload logging is enabled for this API key
        key_row = ApiKeyRepository.get_by_id(api_key_id)
        log_enabled = True
        if key_row is not None:
            try:
                log_enabled = bool(key_row["log_requests"])
            except (IndexError, KeyError):
                log_enabled = True

        # 3. Record individual request log if logging is enabled
        if log_enabled:
            LogRepository.create_log(
                api_key_id=api_key_id,
                endpoint=endpoint,
                model=model,
                prompt=prompt,
                total_tokens=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached=cached,
                completion=completion,
                cached_tokens=cached_tokens,
            )
    except Exception as exc:
        logger.error(f"[Convertor vLLM] Background logging error: {exc}", exc_info=True)
