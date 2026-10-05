import asyncio
import re
from typing import Any, AsyncGenerator, Dict, List, Optional
import httpx

from ..config import settings
from ..core.exceptions import VLLMConnectionException


class VLLMClient:
    """
    High-performance, persistent HTTP client for vLLM OpenAI-compatible server.
    Manages a shared HTTP connection pool with keep-alive to eliminate TCP handshake latency.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None):
        self._custom_base_url = base_url
        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.timeout = timeout or settings.vllm_timeout
        self._client: Optional[httpx.AsyncClient] = None

    def _build_timeout(self) -> httpx.Timeout:
        timeout_val = self.timeout if self.timeout > 0 else None
        return httpx.Timeout(
            timeout=timeout_val,
            connect=settings.vllm_connect_timeout,
            read=timeout_val,
            write=60.0,
            pool=60.0,
        )

    def _get_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if settings.vllm_api_key:
            headers["Authorization"] = f"Bearer {settings.vllm_api_key}"
        return headers

    async def start(self) -> None:
        """Initialize shared HTTP connection pool."""
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(
                max_connections=settings.http_max_connections,
                max_keepalive_connections=settings.http_max_keepalive,
                keepalive_expiry=30.0,
            )
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self._build_timeout(),
                limits=limits,
                headers=self._get_headers(),
            )

    async def close(self) -> None:
        """Gracefully close HTTP connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        current_base = (self._custom_base_url or settings.vllm_base_url).rstrip("/")
        if self._client is not None and not self._client.is_closed:
            if str(self._client.base_url).rstrip("/") != current_base:
                self._client = None

        if self._client is None or self._client.is_closed:
            self.base_url = current_base
            limits = httpx.Limits(
                max_connections=settings.http_max_connections,
                max_keepalive_connections=settings.http_max_keepalive,
                keepalive_expiry=30.0,
            )
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self._build_timeout(),
                limits=limits,
                headers=self._get_headers(),
            )
        return self._client


    async def check_health(self) -> bool:
        """Check if vLLM backend server is healthy and reachable."""
        status = await self.get_health_status()
        return status == "healthy"

    async def get_health_status(self) -> str:
        """
        Check vLLM backend server detailed health:
          - 'healthy': HTTP 200 on /health
          - 'loading': Connection refused or 503 while port or GPU is active
          - 'offline': Unreachable or timeout
        """
        try:
            client = self._get_client()
            response = await client.get("/health", timeout=3.0)
            if response.status_code == 200:
                return "healthy"
            elif response.status_code == 503:
                return "loading"
            return "offline"
        except httpx.ConnectError:
            return "loading"
        except Exception:
            return "offline"

    async def list_models(self) -> List[Dict[str, Any]]:
        """Fetch active models from vLLM standard GET /v1/models."""
        try:
            client = self._get_client()
            response = await client.get("/v1/models")
            response.raise_for_status()
            data = response.json()
            return data.get("data", [])
        except httpx.HTTPError as exc:
            raise VLLMConnectionException(f"Failed to fetch models from vLLM: {exc}")

    async def chat_completion(
        self, request_payload: Dict[str, Any], max_retries: int = 2
    ) -> Dict[str, Any]:
        """Send non-streaming chat request to vLLM POST /v1/chat/completions."""
        client = self._get_client()

        for attempt in range(max_retries):
            try:
                response = await client.post("/v1/chat/completions", json=request_payload)

                if response.status_code == 503 and attempt < max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                response.raise_for_status()
                return response.json()

            except httpx.TimeoutException as exc:
                if attempt == max_retries - 1:
                    raise VLLMConnectionException(f"vLLM request timed out after {self.timeout}s: {exc}")
                await asyncio.sleep(0.5 * (attempt + 1))

            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt == max_retries - 1:
                    raise VLLMConnectionException(f"Cannot connect to vLLM server at {self.base_url}: {exc}")
                await asyncio.sleep(0.5 * (attempt + 1))

            except httpx.HTTPStatusError as exc:
                raise VLLMConnectionException(
                    f"vLLM returned HTTP error {exc.response.status_code}: {exc.response.text}"
                )

            except httpx.HTTPError as exc:
                raise VLLMConnectionException(f"vLLM request error: {exc}")

        raise VLLMConnectionException("vLLM request failed after retries.")

    async def chat_completion_stream(
        self, request_payload: Dict[str, Any]
    ) -> AsyncGenerator[str, None]:
        """Stream SSE tokens from vLLM POST /v1/chat/completions."""
        client = self._get_client()
        payload = request_payload.copy()
        payload["stream"] = True

        try:
            async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
                if response.is_error:
                    error_body = await response.aread()
                    raise VLLMConnectionException(
                        f"vLLM streaming error (HTTP {response.status_code}): {error_body.decode('utf-8', errors='ignore')}"
                    )

                response.raise_for_status()

                async for line in response.aiter_lines():
                    if line:
                        yield line

        except httpx.TimeoutException as exc:
            raise VLLMConnectionException(f"vLLM stream timed out after {self.timeout}s: {exc}")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise VLLMConnectionException(f"Cannot connect to vLLM stream: {exc}")
        except httpx.HTTPError as exc:
            raise VLLMConnectionException(f"vLLM stream error: {exc}")

    async def get_metrics(self) -> Dict[str, Any]:
        """
        Fetch and parse Prometheus metrics from vLLM /metrics.
        Extracts KV cache usage, queue counts, and generation throughput.
        """
        metrics: Dict[str, Any] = {
            "gpu_cache_usage_percent": 0.0,
            "prefix_cache_hit_rate": 0.0,
            "num_requests_running": 0,
            "num_requests_waiting": 0,
            "num_requests_swapped": 0,
            "avg_generation_throughput_tok_s": 0.0,
            "avg_prompt_throughput_tok_s": 0.0,
            "raw_available": False,
        }

        try:
            client = self._get_client()
            response = await client.get("/metrics", timeout=3.0)
            if response.status_code != 200:
                return metrics

            return self._parse_prometheus_metrics(response.text)
        except Exception:
            return metrics

    def _parse_prometheus_metrics(self, text: str) -> Dict[str, Any]:
        """Parse raw Prometheus metrics text exported by vLLM."""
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

        # Extract prefix cache hit rate if available (or ratio of queries and hits)
        m_hit = re.search(r"(?:vllm[:_])?(?:gpu_prefix_cache_hit_rate|prefix_cache_hit_rate)(?:\{[^}]*\})?\s+([0-9.]+)", text)
        if m_hit:
            val = float(m_hit.group(1))
            metrics["prefix_cache_hit_rate"] = round(val * 100.0 if val <= 1.0 else val, 1)
        else:
            m_hits_total = re.search(r"(?:vllm[:_])?prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9.]+)", text)
            m_queries_total = re.search(r"(?:vllm[:_])?prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9.]+)", text)
            if m_hits_total and m_queries_total:
                hits = float(m_hits_total.group(1))
                queries = float(m_queries_total.group(1))
                if queries > 0:
                    metrics["prefix_cache_hit_rate"] = round((hits / queries) * 100.0, 1)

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


_qwen_client_instance: Optional[VLLMClient] = None
_gemma_client_instance: Optional[VLLMClient] = None


def get_vllm_client() -> VLLMClient:
    """Primary vLLM client (Qwen on port 8005)."""
    global _qwen_client_instance
    if _qwen_client_instance is None:
        _qwen_client_instance = VLLMClient(base_url=settings.vllm_base_url)
    return _qwen_client_instance


def get_gemma_client() -> VLLMClient:
    """Secondary vLLM client (Gemma on port 8006)."""
    global _gemma_client_instance
    if _gemma_client_instance is None:
        _gemma_client_instance = VLLMClient(base_url=settings.vllm_gemma_url)
    return _gemma_client_instance


def get_client_for_model(model_name: Optional[str] = None) -> VLLMClient:
    """
    Intelligently routes request to appropriate vLLM backend:
    - If model_name targets Gemma (e.g. contains 'gemma' or matches gemma_model_name): routes to Gemma (port 8006).
    - Otherwise (Qwen or default): routes to Qwen (port 8005).
    """
    if not model_name:
        return get_vllm_client()

    m = model_name.strip().lower()
    if "gemma" in m or m == settings.gemma_model_name.lower():
        return get_gemma_client()

    return get_vllm_client()


async def start_all_vllm_clients() -> None:
    """Initialize connection pools for both vLLM backends."""
    await asyncio.gather(
        get_vllm_client().start(),
        get_gemma_client().start(),
        return_exceptions=True,
    )


async def close_all_vllm_clients() -> None:
    """Gracefully close connection pools for both vLLM backends."""
    await asyncio.gather(
        get_vllm_client().close(),
        get_gemma_client().close(),
        return_exceptions=True,
    )

