from typing import Any, Dict, List
from fastapi import Request

from ..config import settings
from ..core.cache import prompt_cache
from ..core.metadata_cache import metadata_cache
from ..core.semantic_cache import semantic_cache
from ..core.request_queue import request_queue
from ..db.repositories.api_keys import ApiKeyRepository
from ..db.repositories.logs import LogRepository
from ..db.repositories.models import ModelRepository
from ..services.gpu_service import get_gpu_temperature
from ..services.vllm_client import get_all_backends_status


class DashboardService:
    """Service encapsulating telemetry metrics, database statistics, and dashboard aggregation."""

    @staticmethod
    def _compute_aggregated_vllm_metrics(backends: List[Dict[str, Any]], tokens_stats: Dict[str, Any]) -> Dict[str, Any]:
        raw_prefix_hit = max([b.get("metrics", {}).get("prefix_cache_hit_rate", 0.0) for b in backends] or [0.0])
        if raw_prefix_hit <= 0.0 and tokens_stats.get("prompt_tokens", 0) > 0:
            c_tok = tokens_stats.get("cached_tokens", 0)
            p_tok = tokens_stats.get("prompt_tokens", 0)
            raw_prefix_hit = round((c_tok / p_tok) * 100.0, 1) if p_tok > 0 else 0.0
        prefix_hit_rate = round(min(100.0, max(0.0, float(raw_prefix_hit))), 1)

        return {
            "gpu_cache_usage_percent": max([b.get("metrics", {}).get("gpu_cache_usage_percent", 0.0) for b in backends] or [0.0]),
            "prefix_cache_hit_rate": prefix_hit_rate,
            "num_requests_running": sum([b.get("metrics", {}).get("num_requests_running", 0) for b in backends]),
            "num_requests_waiting": sum([b.get("metrics", {}).get("num_requests_waiting", 0) for b in backends]),
            "num_requests_swapped": sum([b.get("metrics", {}).get("num_requests_swapped", 0) for b in backends]),
            "avg_generation_throughput_tok_s": round(sum([b.get("metrics", {}).get("avg_generation_throughput_tok_s", 0.0) for b in backends]), 1),
            "avg_prompt_throughput_tok_s": round(sum([b.get("metrics", {}).get("avg_prompt_throughput_tok_s", 0.0) for b in backends]), 1),
        }

    @classmethod
    async def get_dashboard_data(cls, request: Request, csrf_token: str) -> Dict[str, Any]:
        """Aggregate all dashboard metrics, database statistics, and hardware telemetry."""
        raw_keys = ApiKeyRepository.list_all_with_stats()
        models = ModelRepository.list_all()

        keys = []
        for k in raw_keys:
            k_dict = dict(k)
            assigned_ids = list(ModelRepository.get_assigned_model_ids_for_key(k_dict["id"]))
            k_dict["assigned_model_ids"] = assigned_ids
            if assigned_ids:
                assigned_names = [m["name"] for m in models if m["id"] in assigned_ids]
                k_dict["assigned_model_names"] = assigned_names
            else:
                k_dict["assigned_model_names"] = ["همه مدل‌ها"]
            keys.append(k_dict)

        total_logs = LogRepository.count_total()
        tokens_stats = LogRepository.get_tokens_stats()
        daily_stats = LogRepository.get_daily_stats(days=7)
        model_stats = LogRepository.get_model_distribution()
        cache_stats = prompt_cache.stats()
        semantic_stats = semantic_cache.stats()
        metadata_stats = metadata_cache.stats()
        queue_stats = request_queue.stats()

        active_keys_count = sum(1 for k in keys if k.get("is_active"))
        enabled_models_count = sum(1 for m in models if m["is_enabled"])

        stats = {
            "total_keys": len(keys),
            "active_keys": active_keys_count,
            "total_models": len(models),
            "enabled_models": enabled_models_count,
            "total_requests": total_logs,
            "total_tokens": tokens_stats.get("total_tokens", 0),
            "cached_requests": tokens_stats.get("cached_requests", 0),
            "cache_hit_rate": cache_stats.get("hit_rate_pct", 0.0),
            "semantic_hit_rate": semantic_stats.get("hit_rate_pct", 0.0),
            "metadata_hit_rate": metadata_stats.get("hit_rate_pct", 0.0),
            "active_requests": queue_stats.get("active_requests", 0),
            "queued_requests": queue_stats.get("queued_requests", 0),
            "max_concurrent": queue_stats.get("max_concurrent", 20),
        }

        backends = await get_all_backends_status(wait_for_probe=False)
        vllm_healthy = any(b.get("is_online") for b in backends)
        vllm_metrics = cls._compute_aggregated_vllm_metrics(backends, tokens_stats)

        new_key = request.session.pop("newly_created_key", None)
        rotated_key = request.session.pop("newly_rotated_key", None)
        error_msg = request.session.pop("flash_error", None)
        flash = request.session.pop("flash", None)
        flash_success = request.session.pop("flash_success", None)
        gpu_metrics = get_gpu_temperature()

        return {
            "request": request,
            "csrf_token": csrf_token,
            "keys": keys,
            "all_models": models,
            "stats": stats,
            "daily_stats": daily_stats,
            "model_stats": model_stats,
            "vllm_healthy": vllm_healthy,
            "vllm_metrics": vllm_metrics,
            "backends": backends,
            "cache_stats": cache_stats,
            "semantic_cache_stats": semantic_stats,
            "metadata_cache_stats": metadata_stats,
            "gpu_metrics": gpu_metrics,
            "queue_stats": queue_stats,
            "new_key": new_key,
            "rotated_key": rotated_key,
            "error_msg": error_msg,
            "flash": flash,
            "flash_success": flash_success,
            "default_model": settings.default_model,
            "vllm_base_url": settings.vllm_base_url,
        }

    @classmethod
    async def get_live_stats(cls) -> Dict[str, Any]:
        """Generate JSON live-stats payload for client-side polling without full page load."""
        keys_rows = ApiKeyRepository.list_all_with_stats()
        models_rows = ModelRepository.list_all()
        total_logs = LogRepository.count_total()
        tokens_stats = LogRepository.get_tokens_stats()
        daily_stats = LogRepository.get_daily_stats(days=7)
        model_stats = LogRepository.get_model_distribution()
        cache_stats = prompt_cache.stats()
        semantic_stats = semantic_cache.stats()
        metadata_stats = metadata_cache.stats()
        queue_stats = request_queue.stats()

        backends = await get_all_backends_status()
        vllm_healthy = any(b.get("is_online") for b in backends)
        if vllm_healthy:
            vllm_status = "healthy"
        elif any(b.get("status") == "loading" for b in backends):
            vllm_status = "loading"
        else:
            vllm_status = "offline"

        vllm_metrics = cls._compute_aggregated_vllm_metrics(backends, tokens_stats)

        keys = [dict(k) for k in keys_rows]
        models = [dict(m) for m in models_rows]

        active_keys_count = sum(1 for k in keys if k.get("is_active"))
        enabled_models_count = sum(1 for m in models if m["is_enabled"])

        stats = {
            "total_keys": len(keys),
            "active_keys": active_keys_count,
            "total_models": len(models),
            "enabled_models": enabled_models_count,
            "total_requests": total_logs,
            "total_tokens": tokens_stats.get("total_tokens", 0),
            "cached_requests": tokens_stats.get("cached_requests", 0),
            "cache_hit_rate": cache_stats.get("hit_rate_pct", 0.0),
            "semantic_hit_rate": semantic_stats.get("hit_rate_pct", 0.0),
            "metadata_hit_rate": metadata_stats.get("hit_rate_pct", 0.0),
            "active_requests": queue_stats.get("active_requests", 0),
            "queued_requests": queue_stats.get("queued_requests", 0),
            "max_concurrent": queue_stats.get("max_concurrent", 20),
        }

        gpu_metrics = get_gpu_temperature()

        return {
            "stats": stats,
            "vllm_healthy": vllm_healthy,
            "vllm_status": vllm_status,
            "vllm_metrics": vllm_metrics,
            "backends": backends,
            "cache_stats": cache_stats,
            "semantic_cache_stats": semantic_stats,
            "metadata_cache_stats": metadata_stats,
            "gpu_metrics": gpu_metrics,
            "queue_stats": queue_stats,
            "daily_stats": daily_stats,
            "model_stats": model_stats,
        }
