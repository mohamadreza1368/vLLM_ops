import json
from typing import Any


def deep_parse_json(val: Any) -> Any:
    """
    Recursively unwraps and parses JSON data whether it is:
    - a JSON string
    - a double/triple escaped JSON string (e.g. '"[{\\"role\\": ...}]"')
    - a list containing stringified JSON elements or dicts
    - a dictionary with stringified JSON values (like msg['content'])
    - or already parsed objects.
    """
    if isinstance(val, str):
        trimmed = val.strip()
        if (
            (trimmed.startswith("{") and trimmed.endswith("}"))
            or (trimmed.startswith("[") and trimmed.endswith("]"))
            or (trimmed.startswith('"') and trimmed.endswith('"') and len(trimmed) > 1)
        ):
            try:
                parsed = json.loads(trimmed)
                return deep_parse_json(parsed)
            except Exception:
                pass
        return val

    if isinstance(val, list):
        return [deep_parse_json(item) for item in val]

    if isinstance(val, dict):
        new_dict = {}
        for k, v in val.items():
            new_dict[k] = deep_parse_json(v)
        return new_dict

    return val
