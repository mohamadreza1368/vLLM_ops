import re
from typing import Any, Dict, Optional


def try_adjust_max_tokens_for_context_overflow(
    error_text: str, payload: Dict[str, Any]
) -> Optional[int]:
    """
    If vLLM returns a 400 context length exceeded error, extract token counts
    and compute the remaining output tokens that fit within the model context window.
    Returns the adjusted max_tokens, or None if prompt exceeds max_context.
    """
    pattern = r"maximum context length is (\d+) tokens.*requested (\d+) output tokens.*prompt contains at least (\d+) input tokens"
    match = re.search(pattern, error_text, re.IGNORECASE)
    if not match:
        return None
    try:
        max_context = int(match.group(1))
        requested_output = int(match.group(2))
        input_tokens = int(match.group(3))

        # Calculate remaining space with a safe 4-token margin for special tokens (BOS/EOS)
        remaining = max_context - input_tokens - 4
        if remaining > 0 and remaining < requested_output:
            return remaining
    except Exception:
        pass
    return None
