import re
from typing import Any, Dict


def parse_prometheus_metrics(text: str) -> Dict[str, Any]:
    """Parse raw Prometheus metrics text exported by vLLM /metrics endpoint."""
    metrics: Dict[str, Any] = {
        "gpu_cache_usage_percent": 0.0,
        "prefix_cache_hit_rate": 0.0,
        "num_requests_running": 0,
        "num_requests_waiting": 0,
        "num_requests_swapped": 0,
        "avg_generation_throughput_tok_s": 0.0,
        "avg_prompt_throughput_tok_s": 0.0,
        "raw_available": True,
    }

    # Extract GPU / KV cache usage factor (supports all vLLM metric variants)
    m = re.search(r"(?:vllm[:_])?(?:gpu_cache_usage_factor|kv_cache_usage_factor)(?:\{[^}]*\})?\s+([0-9.]+)", text)
    if m:
        metrics["gpu_cache_usage_percent"] = round(float(m.group(1)) * 100.0, 1)
    else:
        m_pct = re.search(r"(?:vllm[:_])?gpu_cache_usage_percent(?:\{[^}]*\})?\s+([0-9.]+)", text)
        if m_pct:
            metrics["gpu_cache_usage_percent"] = round(float(m_pct.group(1)), 1)

    # Extract prefix cache hit rate if available (or ratio of queries/tokens)
    m_hit = re.search(
        r"(?:vllm[:_])?(?:gpu_prefix_cache_hit_rate|prefix_cache_hit_rate)(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
        text,
    )
    if m_hit:
        val = float(m_hit.group(1))
        val_pct = val * 100.0 if val <= 1.0 else val
        metrics["prefix_cache_hit_rate"] = round(min(100.0, max(0.0, val_pct)), 1)
    else:
        m_cached_tokens = re.search(
            r"(?:vllm[:_])?(?:cache_hit_prompt_tokens_total|prefix_cache_hits_total)(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
            text,
        )
        m_prompt_tokens = re.search(
            r"(?:vllm[:_])?prompt_tokens_total(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
            text,
        )
        if m_cached_tokens and m_prompt_tokens:
            c_tok = float(m_cached_tokens.group(1))
            p_tok = float(m_prompt_tokens.group(1))
            if p_tok > 0:
                metrics["prefix_cache_hit_rate"] = round(min(100.0, max(0.0, (c_tok / p_tok) * 100.0)), 1)
        else:
            m_hits_total = re.search(
                r"(?:vllm[:_])?prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
                text,
            )
            m_queries_total = re.search(
                r"(?:vllm[:_])?prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
                text,
            )
            if m_hits_total and m_queries_total:
                hits = float(m_hits_total.group(1))
                queries = float(m_queries_total.group(1))
                if queries > 0:
                    ratio = (hits / queries) * 100.0
                    metrics["prefix_cache_hit_rate"] = round(min(100.0, max(0.0, ratio)), 1)

    # Extract num_requests_running
    m = re.search(r"(?:vllm[:_])?num_requests_running(?:\{[^}]*\})?\s+([0-9.]+)", text)
    if m:
        metrics["num_requests_running"] = int(float(m.group(1)))

    # Extract num_requests_waiting
    m = re.search(r"(?:vllm[:_])?num_requests_waiting(?:\{[^}]*\})?\s+([0-9.]+)", text)
    if m:
        metrics["num_requests_waiting"] = int(float(m.group(1)))

    # Extract num_requests_swapped
    m = re.search(r"(?:vllm[:_])?num_requests_swapped(?:\{[^}]*\})?\s+([0-9.]+)", text)
    if m:
        metrics["num_requests_swapped"] = int(float(m.group(1)))

    # Extract avg_generation_throughput_tok_s
    m = re.search(r"(?:vllm[:_])?avg_generation_throughput_tok_s(?:\{[^}]*\})?\s+([0-9.]+)", text)
    if m:
        metrics["avg_generation_throughput_tok_s"] = round(float(m.group(1)), 2)

    # Extract avg_prompt_throughput_tok_s
    m = re.search(r"(?:vllm[:_])?avg_prompt_throughput_tok_s(?:\{[^}]*\})?\s+([0-9.]+)", text)
    if m:
        metrics["avg_prompt_throughput_tok_s"] = round(float(m.group(1)), 2)

    return metrics
