import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file with dotenv or standard library fallback
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip("'\""))
        except Exception:
            pass


class Settings:
    """Dynamic configuration settings reading from environment variables for vLLM Gateway."""

    @property
    def vllm_port(self) -> int:
        return int(os.getenv("VLLM_PORT", "8005"))

    @property
    def gateway_port(self) -> int:
        return int(os.getenv("GATEWAY_PORT") or os.getenv("PORT") or "8080")

    @property
    def host(self) -> str:
        return os.getenv("HOST", "0.0.0.0")

    @property
    def vllm_base_url(self) -> str:
        custom_url = os.getenv("VLLM_BASE_URL")
        if custom_url:
            clean = custom_url.strip().rstrip("/")
            if not clean.startswith(("http://", "https://")):
                clean = f"http://{clean}"
            return clean
        return f"http://127.0.0.1:{self.vllm_port}"

    @property
    def model_display_name(self) -> str:
        custom = os.getenv("MODEL_DISPLAY_NAME")
        if custom:
            return custom.strip()
        return self.default_model.split("/")[-1]

    @property
    def vllm_api_key(self) -> str:
        return os.getenv("VLLM_API_KEY", "").strip()

    @property
    def vllm_timeout(self) -> float:
        return float(os.getenv("VLLM_TIMEOUT", "600.0"))

    @property
    def vllm_connect_timeout(self) -> float:
        return float(os.getenv("VLLM_CONNECT_TIMEOUT", "30.0"))

    @property
    def wait_for_vllm_ready(self) -> bool:
        """Whether gateway startup lifespan should pause and wait for vLLM /health to be 200 OK."""
        return os.getenv("WAIT_FOR_VLLM_READY", "false").lower() in ("true", "1", "yes")

    @property
    def wait_for_vllm_timeout(self) -> float:
        """Max seconds gateway startup lifespan will wait for vLLM /health to be ready."""
        return float(os.getenv("WAIT_FOR_VLLM_TIMEOUT", "900.0"))

    @property
    def default_model(self) -> str:
        return os.getenv("DEFAULT_MODEL") or os.getenv("MODEL_NAME") or "Qwen/Qwen3.8-27B-FP8"

    @property
    def max_output_tokens(self) -> int:
        return int(os.getenv("MAX_OUTPUT_TOKENS", "16384"))

    @property
    def enable_auto_thinking_tags(self) -> bool:
        return os.getenv("ENABLE_AUTO_THINKING_TAGS", "true").lower() in ("true", "1", "yes")

    @property
    def reasoning_models(self) -> list[str]:
        val = os.getenv("REASONING_MODELS", "qwen,deepseek,r1,qwq,reasoning,thinking,thought,cot")
        return [x.strip().lower() for x in val.split(",") if x.strip()]


    @property
    def database_path(self) -> str:
        env_val = os.getenv("DATABASE_PATH")
        if env_val:
            p = Path(env_val)
            if p.exists() and p.is_file():
                return str(p)
            parent = p.parent
            if parent.exists():
                for alt_name in ("Data.db", "data.db", "app.db", "App.db"):
                    alt_file = parent / alt_name
                    if alt_file.exists() and alt_file.is_file():
                        return str(alt_file)
            return env_val

        default_dir = BASE_DIR / "data"
        for alt_name in ("Data.db", "data.db", "app.db", "App.db"):
            alt_file = default_dir / alt_name
            if alt_file.exists() and alt_file.is_file():
                return str(alt_file)
        return str(default_dir / "Data.db")

    @property
    def superadmin_username(self) -> str:
        return os.getenv("SUPERADMIN_USERNAME") or os.getenv("ADMIN_USERNAME", "superadmin")

    @property
    def superadmin_password(self) -> str:
        return os.getenv("SUPERADMIN_PASSWORD") or os.getenv("ADMIN_PASSWORD", "superadmin123456")

    @property
    def admin_username(self) -> str:
        return os.getenv("ADMIN_USERNAME", "admin")

    @property
    def admin_password(self) -> str:
        return os.getenv("ADMIN_PASSWORD", "admin123456")

    @property
    def temperature_username(self) -> str:
        return os.getenv("TEMPERATURE_USERNAME") or os.getenv("MONITOR_USERNAME", "noc")

    @property
    def temperature_password(self) -> str:
        return os.getenv("TEMPERATURE_PASSWORD") or os.getenv("MONITOR_PASSWORD", "noc123456")

    @property
    def enable_lora(self) -> bool:
        return os.getenv("ENABLE_LORA", "true").lower() in ("true", "1", "yes")

    @property
    def max_lora_rank(self) -> int:
        return int(os.getenv("MAX_LORA_RANK", "32"))

    @property
    def lora_modules(self) -> str:
        return os.getenv("LORA_MODULES", "qwen3.8-opencode=harness-hub/Qwen3.8-27B-opencode-adapted").strip()

    @property
    def lora_model_names(self) -> list[str]:
        raw = self.lora_modules
        if not raw:
            return []
        names = []
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                names.append(item.split("=")[0].strip())
            else:
                names.append(item)
        return names

    @property
    def mamba_cache_mode(self) -> str:
        return os.getenv("MAMBA_CACHE_MODE", "align").strip()

    @property
    def tool_call_parser(self) -> str:
        return os.getenv("TOOL_CALL_PARSER", "qwen3_xml").strip()

    @property
    def reasoning_parser(self) -> str:
        return os.getenv("REASONING_PARSER", "qwen3").strip()

    @property
    def enable_thinking(self) -> bool:
        return os.getenv("ENABLE_THINKING", "false").lower() in ("true", "1", "yes")

    @property
    def default_chat_template_kwargs(self) -> str:
        custom = os.getenv("DEFAULT_CHAT_TEMPLATE_KWARGS")
        if custom:
            return custom.strip()
        return f'{{"enable_thinking": {"true" if self.enable_thinking else "false"}}}'

    @property
    def session_secret(self) -> str:
        return os.getenv("SESSION_SECRET", "convertot-vllm-super-secret-key-production-change-me")

    @property
    def cors_allow_origins(self) -> list[str]:
        raw = os.getenv("CORS_ALLOW_ORIGINS", "*")
        return [o.strip() for o in raw.split(",") if o.strip()]

    @property
    def session_cookie_secure(self) -> bool:
        return os.getenv("SESSION_COOKIE_SECURE", "false").lower() in ("true", "1", "yes")

    @property
    def session_max_age_days(self) -> int:
        return int(os.getenv("SESSION_MAX_AGE_DAYS", "30"))

    @property
    def session_max_age(self) -> int:
        return self.session_max_age_days * 24 * 3600


    @property
    def default_rpm_limit(self) -> int:
        return int(os.getenv("DEFAULT_RPM_LIMIT", "120"))

    @property
    def max_concurrent_requests(self) -> int:
        return max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "64")))

    @property
    def max_queue_size(self) -> int:
        return max(1, int(os.getenv("MAX_QUEUE_SIZE", "500")))

    @property
    def queue_type(self) -> str:
        val = os.getenv("QUEUE_TYPE")
        if val:
            return val.strip().lower()
        if not self.enable_priority_queue:
            return "fifo"
        return "priority"

    @property
    def enable_priority_queue(self) -> bool:
        return os.getenv("ENABLE_PRIORITY_QUEUE", "true").lower() in ("true", "1", "yes")

    @property
    def sse_keep_alive_interval(self) -> float:
        return float(os.getenv("SSE_KEEP_ALIVE_INTERVAL", "3.0"))

    @property
    def enable_prompt_cache(self) -> bool:
        return os.getenv("ENABLE_PROMPT_CACHE", "true").lower() in ("true", "1", "yes")

    @property
    def prompt_cache_ttl(self) -> int:
        return int(os.getenv("PROMPT_CACHE_TTL", "3600"))

    @property
    def enable_metadata_cache(self) -> bool:
        return os.getenv("ENABLE_METADATA_CACHE", "true").lower() in ("true", "1", "yes")

    @property
    def metadata_cache_ttl(self) -> int:
        return int(os.getenv("METADATA_CACHE_TTL", "60"))

    @property
    def metadata_cache_max_entries(self) -> int:
        return int(os.getenv("METADATA_CACHE_MAX_ENTRIES", "2000"))

    @property
    def enable_semantic_cache(self) -> bool:
        return os.getenv("ENABLE_SEMANTIC_CACHE", "true").lower() in ("true", "1", "yes")

    @property
    def semantic_cache_ttl(self) -> int:
        return int(os.getenv("SEMANTIC_CACHE_TTL", "3600"))

    @property
    def semantic_cache_threshold(self) -> float:
        return float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.70"))

    @property
    def semantic_cache_max_entries(self) -> int:
        return int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "5000"))

    @property
    def semantic_cache_embedding_model(self) -> str:
        return os.getenv("SEMANTIC_CACHE_EMBEDDING_MODEL", "").strip()

    @property
    def semantic_cache_embedding_url(self) -> str:
        return os.getenv("SEMANTIC_CACHE_EMBEDDING_URL", "").strip()

    @property
    def model_cache_ttl(self) -> int:
        return int(os.getenv("MODEL_CACHE_TTL", "60"))

    @property
    def http_max_connections(self) -> int:
        return int(os.getenv("HTTP_MAX_CONNECTIONS", "200"))

    @property
    def http_max_keepalive(self) -> int:
        return int(os.getenv("HTTP_MAX_KEEPALIVE", "50"))

    @property
    def max_request_body_bytes(self) -> int:
        return int(os.getenv("MAX_REQUEST_BODY_BYTES", str(10 * 1024 * 1024)))


settings = Settings()
