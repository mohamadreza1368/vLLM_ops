import asyncio
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
import httpx

from ..config import settings
from ..core.exceptions import OpenAIException, VLLMConnectionException
from .context_guard import try_adjust_max_tokens_for_context_overflow
from .metrics_parser import parse_prometheus_metrics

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

    def _create_client(self, base_url: str) -> httpx.AsyncClient:
        limits = httpx.Limits(
            max_connections=settings.http_max_connections,
            max_keepalive_connections=settings.http_max_keepalive,
            keepalive_expiry=2.0,  # 2.0s is strictly less than Uvicorn's 5.0s keepalive to prevent stale socket reuse
        )
        return httpx.AsyncClient(
            base_url=base_url,
            timeout=self._build_timeout(),
            limits=limits,
            headers=self._get_headers(),
            trust_env=False,
        )

    async def start(self) -> None:
        """Initialize shared HTTP connection pool."""
        if self._client is None or self._client.is_closed:
            self._client = self._create_client(self.base_url)

    async def close(self) -> None:
        """Gracefully close HTTP connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def reset_client(self) -> None:
        """
        Reset internal HTTP client and connection pool to recover from stale/broken sockets.
        Retires old_client gracefully with 300s timeout so that active in-flight LLM generations
        are never abruptly severed while concurrent users stream responses.
        """
        old_client = self._client
        self._client = None
        if old_client is not None:
            try:
                if not old_client.is_closed:
                    try:
                        loop = asyncio.get_running_loop()
                        async def _safe_close():
                            # Generous 300s grace period allows active LLM generations to finish cleanly
                            await asyncio.sleep(300.0)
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
            self._client = self._create_client(self.base_url)
        return self._client

    async def check_health(self) -> bool:
        """Check if vLLM backend server is healthy and reachable."""
        status = await self.get_health_status()
        return status == "healthy"

    async def get_health_status(self) -> str:
        """
        Check vLLM backend server detailed health:
          - 'healthy': HTTP 200 on /health (or /v1/models)
          - 'loading': Connection refused or 503 while port or GPU is active
          - 'offline': Unreachable or timeout
        """
        client = self._get_client()
        try:
            response = await client.get("/health", timeout=6.0)
            if response.status_code == 200:
                return "healthy"
            elif response.status_code == 503:
                return "loading"
            elif response.status_code == 404:
                # Fallback for vLLM endpoints that expose /v1/models instead of /health
                models_res = await client.get("/v1/models", timeout=6.0)
                if models_res.status_code == 200:
                    return "healthy"
            return "offline"
        except (httpx.ConnectError, httpx.ConnectTimeout):
            # Attempt alternative localhost <-> 127.0.0.1 if initial connection was refused
            try:
                alt_base = None
                if "127.0.0.1" in self.base_url:
                    alt_base = self.base_url.replace("127.0.0.1", "localhost")
                elif "localhost" in self.base_url:
                    alt_base = self.base_url.replace("localhost", "127.0.0.1")

                if alt_base:
                    async with httpx.AsyncClient(timeout=3.0, trust_env=False) as temp_client:
                        alt_res = await temp_client.get(f"{alt_base}/health")
                        if alt_res.status_code == 200:
                            logger.info(f"[vLLM Client] Switched vLLM connection URL to responsive fallback: {alt_base}")
                            self.base_url = alt_base
                            self.reset_client()
                            return "healthy"
            except Exception:
                pass
            self.reset_client()
            return "loading"
        except (httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
            self.reset_client()
            return "offline"
        except Exception:
            self.reset_client()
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
        return try_adjust_max_tokens_for_context_overflow(error_text, payload)

    async def chat_completion(
        self, request_payload: Dict[str, Any], max_retries: int = 4
    ) -> Dict[str, Any]:
        """Send non-streaming chat request to vLLM POST /v1/chat/completions with automatic pool recovery."""
        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            client = self._get_client()
            try:
                response = await client.post("/v1/chat/completions", json=request_payload)

                if response.status_code == 503 and attempt < max_retries - 1:
                    logger.warning(f"vLLM returned 503 Service Unavailable, refreshing pool and retrying ({attempt + 1}/{max_retries})...")
                    self.reset_client()
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                response.raise_for_status()
                return response.json()

            except httpx.TimeoutException as exc:
                last_error = exc
                logger.warning(f"vLLM request timed out (attempt {attempt + 1}/{max_retries}): {exc}")
                self.reset_client()
                if attempt == max_retries - 1:
                    raise VLLMConnectionException(f"vLLM request timed out after {self.timeout}s: {format_vllm_error(exc)}")
                await asyncio.sleep(0.5 * (attempt + 1))

            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_error = exc
                logger.warning(f"vLLM connect error (attempt {attempt + 1}/{max_retries}): {exc}")
                self.reset_client()
                if attempt == max_retries - 1:
                    raise VLLMConnectionException(f"Cannot connect to vLLM server at {self.base_url}: {format_vllm_error(exc)}")
                await asyncio.sleep(0.5 * (attempt + 1))

            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code == 400:
                    adjusted = self._try_adjust_max_tokens_for_context_overflow(exc.response.text, request_payload)
                    if adjusted is not None and request_payload.get("max_tokens") != adjusted:
                        request_payload["max_tokens"] = adjusted
                        try:
                            self.reset_client()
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
                    logger.warning(f"vLLM returned HTTP {exc.response.status_code}, refreshing pool and retrying ({attempt + 1}/{max_retries})...")
                    self.reset_client()
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                raise VLLMConnectionException(
                    f"vLLM returned HTTP error {exc.response.status_code}: {exc.response.text}"
                )

            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.PoolTimeout) as exc:
                last_error = exc
                self.reset_client()
                if attempt < max_retries - 1:
                    retry_delay = 0.05 if attempt == 0 else 0.5 * attempt
                    logger.warning(f"vLLM socket/protocol disconnect (attempt {attempt + 1}/{max_retries}), retrying: {format_vllm_error(exc)}")
                    if retry_delay > 0:
                        await asyncio.sleep(retry_delay)
                    continue
                raise VLLMConnectionException(f"vLLM request error: {format_vllm_error(exc)}")

            except (httpx.HTTPError, RuntimeError) as exc:
                last_error = exc
                logger.warning(f"vLLM HTTP error (attempt {attempt + 1}/{max_retries}): {format_vllm_error(exc)}")
                self.reset_client()
                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"vLLM request error: {format_vllm_error(exc)}")

        raise VLLMConnectionException(f"vLLM request failed after {max_retries} retries: {format_vllm_error(last_error) if last_error else 'unknown error'}")

    async def chat_completion_stream(
        self, request_payload: Dict[str, Any]
    ) -> AsyncGenerator[str, None]:
        """Stream SSE tokens from vLLM POST /v1/chat/completions with transient connect retry and pool recovery."""
        max_stream_retries = 3
        payload = request_payload.copy()
        payload["stream"] = True

        for attempt in range(max_stream_retries):
            client = self._get_client()
            has_yielded = False
            try:
                async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
                    if response.is_error:
                        error_body = await response.aread()
                        error_text = error_body.decode('utf-8', errors='ignore')

                        if response.status_code in (502, 503, 504) and attempt < max_stream_retries - 1:
                            self.reset_client()
                            await asyncio.sleep(0.5 * (attempt + 1))
                            continue

                        if response.status_code == 400:
                            adjusted = self._try_adjust_max_tokens_for_context_overflow(error_text, payload)
                            if adjusted is not None and payload.get("max_tokens") != adjusted:
                                payload["max_tokens"] = adjusted
                                self.reset_client()
                                fresh_client = self._get_client()
                                async with fresh_client.stream("POST", "/v1/chat/completions", json=payload) as retry_res:
                                    if not retry_res.is_error:
                                        async for line in retry_res.aiter_lines():
                                            if line:
                                                has_yielded = True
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
                            has_yielded = True
                            yield line
                    return

            except OpenAIException:
                raise
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.ConnectError, httpx.ConnectTimeout) as exc:
                self.reset_client()
                if not has_yielded and attempt < max_stream_retries - 1:
                    retry_delay = 0.05 if attempt == 0 else 0.5 * attempt
                    logger.warning(f"vLLM stream socket disconnect before token yield (attempt {attempt + 1}/{max_stream_retries}), retrying: {format_vllm_error(exc)}")
                    if retry_delay > 0:
                        await asyncio.sleep(retry_delay)
                    continue
                raise VLLMConnectionException(f"Cannot connect to vLLM stream: {format_vllm_error(exc)}")
            except httpx.TimeoutException as exc:
                self.reset_client()
                if not has_yielded and attempt < max_stream_retries - 1:
                    logger.warning(f"vLLM stream timeout before token yield (attempt {attempt + 1}/{max_stream_retries}): {format_vllm_error(exc)}")
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise VLLMConnectionException(f"vLLM stream timed out after {self.timeout}s: {format_vllm_error(exc)}")
            except (httpx.HTTPError, RuntimeError) as exc:
                self.reset_client()
                if not has_yielded and attempt < max_stream_retries - 1:
                    logger.warning(f"vLLM stream error before token yield (attempt {attempt + 1}/{max_stream_retries}): {format_vllm_error(exc)}")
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
            response = await client.get("/metrics", timeout=5.0)
            if response.status_code != 200:
                return metrics

            return parse_prometheus_metrics(response.text)
        except Exception:
            return metrics

    def _parse_prometheus_metrics(self, text: str) -> Dict[str, Any]:
        """Parse raw Prometheus metrics text exported by vLLM."""
        return parse_prometheus_metrics(text)


_qwen_client_instance: Optional[VLLMClient] = None


def get_vllm_client() -> VLLMClient:
    """Primary vLLM client (Qwen on port 8005)."""
    global _qwen_client_instance
    if _qwen_client_instance is None:
        _qwen_client_instance = VLLMClient(base_url=settings.vllm_base_url)
    return _qwen_client_instance


def get_client_for_model(model_name: Optional[str] = None) -> VLLMClient:
    """Routes request to primary vLLM backend."""
    return get_vllm_client()


async def start_all_vllm_clients() -> None:
    """Initialize connection pool for vLLM backend."""
    await get_vllm_client().start()


async def close_all_vllm_clients() -> None:
    """Gracefully close connection pool for vLLM backend."""
    await get_vllm_client().close()


async def wait_for_vllm_ready(timeout: float = 600.0, check_interval: float = 2.0) -> bool:
    """
    Block until primary vLLM backend returns a healthy HTTP 200 status,
    or until timeout is reached. Logs periodically so administrators
    can monitor the model loading progress.
    """
    client = get_vllm_client()
    start_time = time.time()
    last_log_time = 0.0

    while time.time() - start_time < timeout:
        status = "offline"
        try:
            status = await client.get_health_status()
            if status == "healthy":
                elapsed = round(time.time() - start_time, 1)
                logger.info(f"[Convertot vLLM] Model engine at {client.base_url} is fully loaded and ready in {elapsed}s.")
                return True
        except Exception as exc:
            logger.debug(f"[Convertot vLLM] Health probe error during startup wait: {exc}")

        now = time.time()
        if now - last_log_time >= 10.0:
            elapsed_sec = int(now - start_time)
            logger.info(
                f"[Convertot vLLM] Waiting for vLLM model engine to finish loading ({elapsed_sec}s elapsed, status='{status}')..."
            )
            last_log_time = now

        await asyncio.sleep(check_interval)

    elapsed_sec = int(time.time() - start_time)
    logger.warning(
        f"[Convertot vLLM] Timed out after {elapsed_sec}s waiting for vLLM model engine at {client.base_url}."
    )
    return False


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
_backend_health_state: Dict[str, Any] = {
    "consecutive_failures": 0,
    "last_known_status": "offline",
    "last_known_metrics": {},
}


def get_default_backends_status() -> List[Dict[str, Any]]:
    """Instant default backend status payload returned without blocking HTTP network calls."""
    qwen = get_vllm_client()
    q_port = _extract_port(qwen.base_url, settings.vllm_port)
    last_status = _backend_health_state.get("last_known_status", "offline")
    is_online = (last_status == "healthy")
    status_fa = "آنلاین و آماده" if is_online else ("در حال بارگذاری" if last_status == "loading" else "آفلاین / خارج از دسترس")
    metrics = _backend_health_state.get("last_known_metrics", {})
    return [
        {
            "id": settings.default_model,
            "short_name": settings.model_display_name,
            "full_name": settings.default_model,
            "role": "استدلال عمیق، برنامه‌نویسی و کارهای عمومی",
            "port": q_port,
            "base_url": qwen.base_url,
            "status": last_status,
            "status_fa": status_fa,
            "is_online": is_online,
            "metrics": {
                "gpu_cache_usage_percent": metrics.get("gpu_cache_usage_percent", 0.0),
                "prefix_cache_hit_rate": metrics.get("prefix_cache_hit_rate", 0.0),
                "num_requests_running": metrics.get("num_requests_running", 0),
                "num_requests_waiting": metrics.get("num_requests_waiting", 0),
                "num_requests_swapped": metrics.get("num_requests_swapped", 0),
                "avg_generation_throughput_tok_s": metrics.get("avg_generation_throughput_tok_s", 0.0),
                "avg_prompt_throughput_tok_s": metrics.get("avg_prompt_throughput_tok_s", 0.0),
            },
        }
    ]


def reset_backends_status_cache() -> None:
    """Reset backends status cache (useful for testing or configuration changes)."""
    global _backends_status_cache, _backend_health_state
    _backends_status_cache = {"data": None, "timestamp": 0.0}
    _backend_health_state = {
        "consecutive_failures": 0,
        "last_known_status": "offline",
        "last_known_metrics": {},
    }


async def get_all_backends_status(force: bool = False, wait_for_probe: bool = True) -> List[Dict[str, Any]]:
    """
    Probe the configured vLLM backend (Qwen on 8005)
    with timeout protection and return comprehensive live telemetry.
    Cached for 4.0s with anti-flap debouncing to eliminate flickering.
    When wait_for_probe=False, returns cached/default status instantly in <1ms without blocking HTML rendering.
    """
    now = time.time()
    if not force and _backends_status_cache["data"] is not None and (now - _backends_status_cache["timestamp"]) < 4.0:
        return _backends_status_cache["data"]

    # If caller requested instant return (e.g. initial HTML page rendering):
    if not wait_for_probe:
        if _backends_status_cache["data"] is not None:
            # Trigger background refresh if stale
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(get_all_backends_status(force=True, wait_for_probe=True))
            except Exception:
                pass
            return _backends_status_cache["data"]
        else:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(get_all_backends_status(force=True, wait_for_probe=True))
            except Exception:
                pass
            return get_default_backends_status()

    qwen = get_vllm_client()
    q_port = _extract_port(qwen.base_url, settings.vllm_port)

    # 1. Probe health and metrics in PARALLEL with asyncio.gather
    try:
        health_task = asyncio.wait_for(qwen.get_health_status(), timeout=6.0)
        metrics_task = asyncio.wait_for(qwen.get_metrics(), timeout=6.0)
        results = await asyncio.gather(health_task, metrics_task, return_exceptions=True)
        raw_status = results[0] if (not isinstance(results[0], Exception) and isinstance(results[0], str)) else "offline"
        raw_metrics = results[1] if (not isinstance(results[1], Exception) and isinstance(results[1], dict)) else {}
    except Exception:
        raw_status = "offline"
        raw_metrics = {}

    # 2. Hysteresis / Anti-Flap logic:
    # A single timeout or network jitter during heavy inference should not flip an online server to offline
    if raw_status == "healthy":
        _backend_health_state["consecutive_failures"] = 0
        _backend_health_state["last_known_status"] = "healthy"
        q_status = "healthy"
    elif raw_status == "loading":
        _backend_health_state["consecutive_failures"] = 0
        _backend_health_state["last_known_status"] = "loading"
        q_status = "loading"
    else:  # raw_status == "offline"
        _backend_health_state["consecutive_failures"] += 1
        if _backend_health_state["last_known_status"] == "healthy" and _backend_health_state["consecutive_failures"] <= 3:
            # Dampen transient flap: retain healthy for up to 3 missed pings
            q_status = "healthy"
        elif _backend_health_state["last_known_status"] == "loading" and _backend_health_state["consecutive_failures"] <= 3:
            q_status = "loading"
        else:
            _backend_health_state["last_known_status"] = "offline"
            q_status = "offline"

    # 3. Cache metrics safely
    if isinstance(raw_metrics, dict) and raw_metrics.get("raw_available", True):
        _backend_health_state["last_known_metrics"] = raw_metrics
    q_metrics = _backend_health_state.get("last_known_metrics", {})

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

    _backends_status_cache["data"] = res
    _backends_status_cache["timestamp"] = now
    return res


