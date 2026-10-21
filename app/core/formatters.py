from typing import Any


def format_compact(val: Any) -> str:
    """Format large numbers into compact human-readable strings like 1K, 1.5M, 2.1B."""
    if val is None or val == "":
        return "0"
    try:
        n = float(val)
    except (ValueError, TypeError):
        return str(val)

    abs_n = abs(n)
    if abs_n < 1000:
        return str(int(n)) if n.is_integer() else f"{n:.1f}"
    if abs_n < 1_000_000:
        v = n / 1000.0
        formatted = f"{v:.1f}".rstrip("0").rstrip(".") if v < 100 else f"{int(round(v))}"
        return formatted + "K"
    if abs_n < 1_000_000_000:
        v = n / 1_000_000.0
        formatted = f"{v:.1f}".rstrip("0").rstrip(".") if v < 100 else f"{int(round(v))}"
        return formatted + "M"
    v = n / 1_000_000_000.0
    formatted = f"{v:.2f}".rstrip("0").rstrip(".") if v < 100 else f"{v:.1f}".rstrip("0").rstrip(".")
    return formatted + "B"
