import json
from typing import Any


def deep_parse_json(val: Any, _depth: int = 0, max_depth: int = 15) -> Any:
    """
    Recursively unwraps and parses JSON data with recursion depth guard:
    - a JSON string
    - a double/triple escaped JSON string (e.g. '"[{\\"role\\": ...}]"')
    - a list containing stringified JSON elements or dicts
    - a dictionary with stringified JSON values (like msg['content'])
    - or already parsed objects.
    """
    if _depth >= max_depth:
        return val

    if isinstance(val, str):
        trimmed = val.strip()
        if (
            (trimmed.startswith("{") and trimmed.endswith("}"))
            or (trimmed.startswith("[") and trimmed.endswith("]"))
            or (trimmed.startswith('"') and trimmed.endswith('"') and len(trimmed) > 1)
        ):
            try:
                parsed = json.loads(trimmed)
                return deep_parse_json(parsed, _depth=_depth + 1, max_depth=max_depth)
            except Exception:
                pass
        return val

    if isinstance(val, list):
        return [deep_parse_json(item, _depth=_depth + 1, max_depth=max_depth) for item in val]

    if isinstance(val, dict):
        new_dict = {}
        for k, v in val.items():
            new_dict[k] = deep_parse_json(v, _depth=_depth + 1, max_depth=max_depth)
        return new_dict

    return val
