import os

file_path = 'app/api/v1/usage.py'
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

replacement = """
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
"""

if 'model_stats' not in text:
    old_code = """
    stats = LogRepository.get_key_token_stats(int(key_id))
    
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
        }
    }
"""
    if old_code.strip() in text:
        text = text.replace(old_code.strip(), replacement.strip())
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print("Updated usage.py")
    else:
        print("Could not find old code in usage.py")

