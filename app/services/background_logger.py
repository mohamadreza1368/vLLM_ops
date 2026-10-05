from typing import Optional
from ..db.session import get_db_connection
from ..core.security import utcnow_iso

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
    """Non-blocking background logging for API requests and quota consumption using an atomic transaction."""
    try:
        truncated_prompt = prompt[:2000000] if prompt else None
        truncated_completion = completion[:2000000] if completion else None
        now = utcnow_iso()
        today = now[:10]
        # Automatically mark as cached if KV cache or prompt cache served cached tokens
        final_cached = 1 if (cached or cached_tokens > 0) else 0

        with get_db_connection() as db:
            # Check if request payload logging is enabled for this API key
            key_row = db.execute("SELECT log_requests FROM api_keys WHERE id = ?", (api_key_id,)).fetchone()
            log_enabled = bool(key_row["log_requests"]) if key_row and "log_requests" in key_row.keys() else True

            # 1. Update API Key usage counters atomically (always updated for quota tracking)
            db.execute(
                """
                UPDATE api_keys
                SET tokens_used = tokens_used + ?,
                    daily_tokens_used = CASE 
                        WHEN daily_reset_date = ? THEN daily_tokens_used + ? 
                        ELSE ? 
                    END,
                    daily_reset_date = ?,
                    last_used_at = ?
                WHERE id = ?
                """,
                (total_tokens, today, total_tokens, total_tokens, today, now, api_key_id),
            )

            # 2. Record individual request log if logging is enabled
            if log_enabled:
                db.execute(
                    """
                    INSERT INTO request_logs (
                        api_key_id, endpoint, model, prompt, completion,
                        total_tokens, prompt_tokens, completion_tokens, cached, cached_tokens, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        api_key_id,
                        endpoint,
                        model,
                        truncated_prompt,
                        truncated_completion,
                        total_tokens,
                        prompt_tokens,
                        completion_tokens,
                        final_cached,
                        cached_tokens,
                        now,
                    ),
                )
    except Exception as exc:
        print(f"[Convertot vLLM] Background logging error: {exc}")
