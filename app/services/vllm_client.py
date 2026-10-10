import asyncio
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
import httpx

from ..config import settings
from ..core.exceptions import OpenAIException, VLLMConnectionException

logger = logging.getLogger(__name__)


def format_vllm_error(exc: Exception) -> str:
    """Format exception with type name and descriptive text for clear diagnostics."""
    msg = str(exc).strip()
    exc_type = type(exc).__name__
    if not msg:
        if isinstance(exc, httpx.RemoteProtocolError):
            msg = "Server disconnected without sending a response (peer closed connection)"
        elif isinstance(exc, httpx.ReadError):
            msg = "Socket read failed (connection reset by peer)"
        elif isinstance(exc, httpx.WriteError):
            msg = "Socket write failed (broken pipe or connection closed)"
        else:
            msg = repr(exc)
    return f"{exc_type}({msg})"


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
            write=120.0,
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
                keepalive_expiry=3.0,  # Must be strictly less than Uvicorn's 5.0s keepalive to prevent sending requests on half-closed sockets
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

    def reset_client(self) -> None:
        """
        Reset internal HTTP client and connection pool to recover from stale/broken sockets.
        Retires old_client gracefully with generous timeout to avoid forcibly severing in-flight
        requests of concurrent users.
        """
        old_client = self._client
        self._client = None
        if old_client is not None:
            try:
                if not old_client.is_closed:
                    try:
                        loop = asyncio.get_running_loop()
                        async def _safe_close():
                            await asyncio.sleep(60.0)  # Allow in-flight requests to complete naturally
                            try:
                                await old_client.aclose()
                            except Exception:
                                pass
                        loop.create_task(_safe_close())
                    except RuntimeError:
                        pass
            except Exception:
                pass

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
                keepalive_expiry=3.0,  # Must be strictly less than Uvicorn's 5.0s keepalive to prevent sending requests on half-closed sockets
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
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return "loading"
        except Exception:
            return "offline"

    async def list_models(self) -> List[Dict[str, Any]]:
        """Fetch active models from vLLM standard GET /v1/models."""
        try:
            client = self._get_client()
            response = await client.get("/v1/models", timeout=2.0)
            response.raise_for_status()
            data = response.json()
            return data.get("data", [])
        except Exception as exc:
            logger.debug(f"Failed to fetch models from vLLM ({self.base_url}): {exc}")
            return []

    @staticmethod
    def _try_adjust_max_tokens_for_context_overflow(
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

    async def chat_completion(
        self, request_payload: Dict[str, Any], max_retries: int = 3
    ) -> Dict[str, Any]:
        """Send non-streaming chat request to vLLM POST /v1/chat/completions."""
        for attempt in range(max_retries):
            client = self._get_client()
            try:
                response = await client.post("/v1/chat/completions", json=request_payload)

                if response.status_code == 503 and attempt < max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                response.raise_for_status()
                return response.json()

            except httpx.TimeoutException as exc:
                if attempt == max_retries - 1:
                    raise VLLMConnectionException(f"vLLM request timed out after {self.timeout}s: {format_vllm_error(exc)}")
                await asyncio.sleep(0.5 * (attempt + 1))

            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt == max_retries - 1:
                    raise VLLMConnectionException(f"Cannot connect to vLLM server at {self.base_url}: {format_vllm_error(exc)}")
                await asyncio.sleep(0.5 * (attempt + 1))

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400:
                    adjusted = self._try_adjust_max_tokens_for_context_overflow(exc.response.text, request_payload)
                    if adjusted is not None and request_payload.get("max_tokens") != adjusted:
                        request_payload["max_tokens"] = adjusted
                        try:
                            fresh_client = self._get_client()
                            retry_res = await fresh_client.post("/v1/chat/completions", json=request_payload)
                            retry_res.raise_for_status()
                            return retry_res.json()
                        except (httpx.HTTPError, RuntimeError):
                            pass

                    try:
                        err_json = exc.response.json()
                        err_msg = err_json.get("error", {}).get("message", exc.response.text)
                    except Exception:
                        err_msg = exc.response.text
                    raise OpenAIException(
                        status_code=400,
                        message=err_msg,
                        error_type="invalid_request_error",
                        code="context_length_exceeded" if "maximum context length" in err_msg.lower() else "bad_request",
                    )

                if exc.response.status_code in (502, 503, 504) and attempt < max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                raise VLLMConnectionException(
                    f"vLLM returned HTTP error {exc.response.status_code}: {exc.response.text}"
                )

            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.PoolTimeout) as exc:
                # Transient socket disconnect or stale keep-alive connection closed by peer
                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"vLLM request error: {format_vllm_error(exc)}")

            except (httpx.HTTPError, RuntimeError) as exc:
                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"vLLM request error: {format_vllm_error(exc)}")

        raise VLLMConnectionException("vLLM request failed after retries.")

    async def chat_completion_stream(
        self, request_payload: Dict[str, Any]
    ) -> AsyncGenerator[str, None]:
        """Stream SSE tokens from vLLM POST /v1/chat/completions with transient connect retry."""
        max_stream_retries = 3
        payload = request_payload.copy()
        payload["stream"] = True

        for attempt in range(max_stream_retries):
            client = self._get_client()
            try:
                async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
                    if response.is_error:
                        error_body = await response.aread()
                        error_text = error_body.decode('utf-8', errors='ignore')

                        if response.status_code in (502, 503, 504) and attempt < max_stream_retries - 1:
                            await asyncio.sleep(0.5 * (attempt + 1))
                            continue

                        if response.status_code == 400:
                            adjusted = self._try_adjust_max_tokens_for_context_overflow(error_text, payload)
                            if adjusted is not None and payload.get("max_tokens") != adjusted:
                                payload["max_tokens"] = adjusted
                                fresh_client = self._get_client()
                                async with fresh_client.stream("POST", "/v1/chat/completions", json=payload) as retry_res:
                                    if not retry_res.is_error:
                                        async for line in retry_res.aiter_lines():
                                            if line:
                                                yield line
                                        return

                            try:
                                err_json = json.loads(error_text)
                                err_msg = err_json.get("error", {}).get("message", error_text)
                            except Exception:
                                err_msg = error_text
                            raise OpenAIException(
                                status_code=400,
                                message=err_msg,
                                error_type="invalid_request_error",
                                code="context_length_exceeded" if "maximum context length" in err_msg.lower() else "bad_request",
                            )

                        raise VLLMConnectionException(
                            f"vLLM streaming error (HTTP {response.status_code}): {error_text}"
                        )

                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if line:
                            yield line
                    return

            except OpenAIException:
                raise
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt < max_stream_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"Cannot connect to vLLM stream: {format_vllm_error(exc)}")
            except httpx.TimeoutException as exc:
                if attempt < max_stream_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"vLLM stream timed out after {self.timeout}s: {format_vllm_error(exc)}")
            except (httpx.HTTPError, RuntimeError) as exc:
                if attempt < max_stream_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"vLLM stream error: {format_vllm_error(exc)}")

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


def _extract_port(url_str: str, default_port: int) -> int:
    try:
        from urllib.parse import urlparse
        p = urlparse(url_str).port
        if p:
            return p
    except Exception:
        pass
    return default_port


_backends_status_cache: Dict[str, Any] = {"data": None, "timestamp": 0.0}


def reset_backends_status_cache() -> None:
    """Reset backends status cache (useful for testing or configuration changes)."""
    global _backends_status_cache
    _backends_status_cache = {"data": None, "timestamp": 0.0}


async def get_all_backends_status(force: bool = False) -> List[Dict[str, Any]]:
    """
    Probe all configured vLLM backends (Qwen on 8005 and Gemma on 8006)
    with timeout protection and return comprehensive live telemetry.
    Cached for 2.0s to avoid hammering backends during concurrent dashboard loads.
    """
    now = time.time()
    if not force and _backends_status_cache["data"] is not None and (now - _backends_status_cache["timestamp"]) < 2.0:
        return _backends_status_cache["data"]

    qwen = get_vllm_client()
    q_port = _extract_port(qwen.base_url, settings.vllm_port)

    tasks = [
        qwen.get_health_status(),
        qwen.get_metrics(),
    ]

    include_gemma = settings.enable_gemma
    gemma = None
    g_port = settings.gemma_port
    if include_gemma:
        gemma = get_gemma_client()
        g_port = _extract_port(gemma.base_url, settings.gemma_port)
        tasks.extend([
            gemma.get_health_status(),
            gemma.get_metrics(),
        ])

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=2.5,
        )
        q_status = results[0] if isinstance(results[0], str) else "offline"
        q_metrics = results[1] if isinstance(results[1], dict) else {}
        if include_gemma:
            g_status = results[2] if isinstance(results[2], str) else "offline"
            g_metrics = results[3] if isinstance(results[3], dict) else {}
    except Exception:
        q_status = "offline"
        q_metrics = {}
        if include_gemma:
            g_status = "offline"
            g_metrics = {}

    def _format_status(s: str) -> tuple[str, bool]:
        if s == "healthy":
            return "آنلاین و آماده", True
        elif s == "loading":
            return "در حال بارگذاری", False
        return "آفلاین / خارج از دسترس", False

    q_fa, q_online = _format_status(q_status)

    res = [
        {
            "id": settings.default_model,
            "short_name": settings.model_display_name,
            "full_name": settings.default_model,
            "role": "استدلال عمیق، برنامه‌نویسی و کارهای عمومی",
            "port": q_port,
            "base_url": qwen.base_url,
            "status": q_status,
            "status_fa": q_fa,
            "is_online": q_online,
            "metrics": {
                "gpu_cache_usage_percent": q_metrics.get("gpu_cache_usage_percent", 0.0),
                "prefix_cache_hit_rate": q_metrics.get("prefix_cache_hit_rate", 0.0),
                "num_requests_running": q_metrics.get("num_requests_running", 0),
                "num_requests_waiting": q_metrics.get("num_requests_waiting", 0),
                "num_requests_swapped": q_metrics.get("num_requests_swapped", 0),
                "avg_generation_throughput_tok_s": q_metrics.get("avg_generation_throughput_tok_s", 0.0),
                "avg_prompt_throughput_tok_s": q_metrics.get("avg_prompt_throughput_tok_s", 0.0),
            },
        },
    ]

    if include_gemma and gemma is not None:
        g_fa, g_online = _format_status(g_status)
        res.append({
            "id": settings.gemma_model_name,
            "short_name": settings.gemma_display_name,
            "full_name": settings.gemma_model_name,
            "role": "پاسخ سریع، فراخوانی ابزار و کم‌مصرف (CPU Offload)",
            "port": g_port,
            "base_url": gemma.base_url,
            "status": g_status,
            "status_fa": g_fa,
            "is_online": g_online,
            "metrics": {
                "gpu_cache_usage_percent": g_metrics.get("gpu_cache_usage_percent", 0.0),
                "prefix_cache_hit_rate": g_metrics.get("prefix_cache_hit_rate", 0.0),
                "num_requests_running": g_metrics.get("num_requests_running", 0),
                "num_requests_waiting": g_metrics.get("num_requests_waiting", 0),
                "num_requests_swapped": g_metrics.get("num_requests_swapped", 0),
                "avg_generation_throughput_tok_s": g_metrics.get("avg_generation_throughput_tok_s", 0.0),
                "avg_prompt_throughput_tok_s": g_metrics.get("avg_prompt_throughput_tok_s", 0.0),
            },
        })

    _backends_status_cache["data"] = res
    _backends_status_cache["timestamp"] = now
    return res


