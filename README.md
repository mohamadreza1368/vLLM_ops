# Convertor vLLM 🚀

> **High-Performance, Production-Ready OpenAI-Compatible API Gateway & Management Dashboard for vLLM (GPU Accelerated)**

[![Docker](https://img.shields.io/badge/docker-compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![vLLM](https://img.shields.io/badge/inference-vLLM-blue.svg)](https://github.com/vllm-project/vllm)
[![FastAPI](https://img.shields.io/badge/gateway-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20v1%20Compatible-412991.svg)](https://platform.openai.com/docs/api-reference)

**Convertor vLLM** is an enterprise-grade API Gateway and Governance Platform designed to front high-throughput **vLLM** inference servers. It bridges autonomous AI coding agents (such as **Cline**, **Cursor**, **Roo Code**, **Mimo**, **LangChain**, and **LlamaIndex**) and production clients directly to your local GPU-accelerated LLMs.

---

## 🌟 Key Features

### ⚡ Extreme Inference & Caching Performance
- **vLLM PagedAttention & Continuous Batching**: Handles tens or hundreds of concurrent streaming requests with maximum GPU compute utilization and low memory fragmentation.
- **Sub-Millisecond Prompt Cache**: Instant `< 1ms` cached responses (`X-Cache: HIT`) for identical prompts, saving GPU compute for repetitive agent loops.
- **Active SSE Keep-Alive Heartbeat**: Sends periodic `: keep-alive\n\n` comments during queue wait and heavy prompt evaluation so IDE clients and proxies never timeout.
- **Priority Queueing & Concurrency Limiting**: 2-tier priority queue (VIP Tier 1 vs Normal Tier 2) with fair FIFO scheduling.

### 🎯 100% Native OpenAI API Compatibility
- **`POST /v1/chat/completions`**: Standard blocking and Server-Sent Events (SSE) streaming with `data: [DONE]`.
- **`GET /v1/models`**: Model discovery filtered by granular API key permissions.
- **`GET /v1/usage`**: Token consumption telemetry endpoint returning prompt, completion, total, cached tokens, and quota limits for the authenticated key.
- **Native Tool Calling / Function Calling**: Fully compliant with OpenAI specification for complex multi-step coding agents.

### 🛡️ Enterprise Security & Token Governance
- **Cryptographic Key Hashing**: API keys are hashed with **PBKDF2-HMAC-SHA256** and revealed only once upon creation.
- **Multi-Tier Token Quotas**: Total lifetime limits and daily token quotas with automatic midnight UTC resets.
- **In-Memory Sliding Window Rate Limiting**: Zero-overhead request rate limiting (RPM) per API key.
- **Model Whitelisting**: Restrict keys to specific served models or grant global access.
- **Brute-Force & CSRF Protection**: IP rate limiting on admin login and double-submit CSRF tokens.

### 💎 Real-Time Observability & Dashboards
- **Admin Management Dashboard (`/admin`)**:
  - **Live GPU Temperature Telemetry**: Direct `nvidia-smi` polling with 3-tier status colors (`< 60°C` Green, `60°C - 80°C` Yellow, `> 80°C` Red) displayed across header badges, top stat cards, and progress meters.
  - **Compact Number Formatting**: Automatic human-readable scaling (`1K`, `1M`, `2B`) for large request and token metrics with exact full counts on hover tooltips.
  - **Live vLLM Prometheus Metrics**: Real-time KV cache utilization %, waiting/running request queues, generation & prompt throughput (tokens/sec).
  - **7-Day Request Analytics**: Pure CSS bar charts with cached response breakdown.
  - **Complete API Key Lifecycle**: Creation, instant secret generation, key rotation, RPM editing, and quota controls.
  - **Granular Usage & Log Governance**: Reset daily or lifetime token usage, selectively purge request audit logs, and toggle request logging per key (`log_requests`) to save database disk space without affecting token counters.
  - **Smart Prompt Inspector**: Formatted chat messages view, unescaped syntax-colored JSON tree, and raw prompt/completion payloads.
- **User Token Usage Dashboard (`/dashboard`)**:
  - Self-service usage monitoring portal for end-users and client applications.
  - Works reliably even if quotas are completely exhausted (no 429 errors breaking usage statistics).
  - Offline, pure CSS conic-gradient pie charts for **Lifetime Total Token Usage** and **Daily Token Usage** against allocated quotas.
  - On-demand manual refresh ("دریافت آمار") and automatic 1-hour background refresh for open browser sessions.
  - Real-time OpenAI-compatible raw JSON usage inspector.

---

## 📁 Architecture & Directory Structure

```
convertot-vllm/
├── docker-compose.yml                 # Multi-container orchestration (vLLM GPU + Gateway)
├── Dockerfile                         # Lightweight, production-grade Gateway container
├── .dockerignore                      # Build exclusions
├── .env.example                       # Complete configuration template
├── .env                               # Active runtime settings
├── requirements.txt                   # Python dependencies
├── run.py                             # Local entrypoint (without Docker)
├── app/
│   ├── main.py                        # FastAPI lifespan, security middlewares & router mounts
│   ├── config.py                      # Dynamic environment settings
│   ├── core/                          # Caching, rate limiting, queues, and security
│   │   ├── cache.py                   # In-memory prompt cache with TTL
│   │   ├── exceptions.py              # OpenAI-compliant error formatting
│   │   ├── rate_limiter.py            # Sliding window RPM limiter
│   │   ├── request_queue.py           # Priority request queue & concurrency limiter
│   │   └── security.py                # PBKDF2 key hashing & CSRF protection
│   ├── db/                            # SQLite connection manager & repositories (WAL mode)
│   │   ├── session.py                 # SQLite WAL connection manager
│   │   ├── migrations.py              # Schema migrations
│   │   └── repositories/
│   │       ├── api_keys.py            # API key CRUD, quotas, and rotation
│   │       ├── models.py              # Model discovery & whitelisting
│   │       └── logs.py                # Request audit logs & metrics
│   ├── schemas/                       # Pydantic schemas (OpenAI & Admin)
│   ├── services/                      # Business logic layer
│   │   ├── vllm_client.py             # Persistent HTTP client & Prometheus metrics parser
│   │   ├── chat_service.py            # Chat execution, streaming, and caching
│   │   ├── model_service.py           # Model discovery & permission checks
│   │   └── background_logger.py       # Asynchronous token logging task
│   ├── api/                           # Endpoints (/health, /v1, /admin, /dashboard)
│   │   ├── admin/                     # Admin control panel routes & templates
│   │   ├── v1/                        # Chat, models, and usage endpoints
│   │   │   ├── chat.py
│   │   │   ├── models.py
│   │   │   └── usage.py               # Token usage & quota limits endpoint
│   │   ├── health.py                  # Health check probes
│   │   └── user_dashboard.py          # User self-service usage dashboard route
│   └── templates/                     # Jinja2 dashboard & prompt inspector templates
│       ├── admin.html                 # Admin portal UI
│       ├── user_dashboard.html        # User usage portal with offline pie charts
│       └── ...
└── tests/                             # Automated test suite (Pytest)
```

---

## 🚀 Quick Start with Docker Compose

### Prerequisites
1. **NVIDIA GPU** with up-to-date drivers.
2. **Docker Engine** & **Docker Compose** with `nvidia-container-toolkit` installed.

### 1. Launch Services
Run single command to start both vLLM (GPU) and Convertor Gateway:

```bash
docker compose up -d
```

### 2. Monitor Startup
```bash
# View vLLM model loading logs
docker compose logs -f vllm

# View Gateway logs
docker compose logs -f gateway
```

Once loaded, access:
- **User Usage Dashboard**: [http://localhost:8080/dashboard](http://localhost:8080/dashboard) (Public token usage self-service)
- **Admin Dashboard**: [http://localhost:8080/admin](http://localhost:8080/admin)
  - Default Username: `admin`
  - Default Password: `admin123456` (Change in `.env`)
- **Gateway Health**: [http://localhost:8080/health](http://localhost:8080/health)
- **OpenAI API Base URL**: `http://localhost:8080/v1`

---

## 🛠️ Configuration Reference (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_NAME` | `Qwen/Qwen2.5-Coder-7B-Instruct` | Hugging Face model ID or local path |
| `GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of GPU VRAM allocated to vLLM (0.0 - 1.0) |
| `MAX_MODEL_LEN` | `8192` | Context window length for the model |
| `HF_TOKEN` | `""` | Hugging Face Token (required for gated models like Llama 3) |
| `HF_CACHE_DIR` | `~/.cache/huggingface` | Host directory to store downloaded model weights |
| `TOOL_CALL_PARSER` | `hermes` | Parser for function calling (`hermes`, `mistral`, `llama3_json`) |
| `GATEWAY_PORT` | `8080` | Port exposed by Convertor Gateway |
| `ADMIN_USERNAME` | `admin` | Admin dashboard username |
| `ADMIN_PASSWORD` | `admin123456` | Admin dashboard password |
| `SESSION_SECRET` | `...` | Secret key for dashboard cookie encryption |
| `ENABLE_PROMPT_CACHE`| `true` | Enable in-memory prompt cache |
| `PROMPT_CACHE_TTL` | `3600` | Time-to-live for cached responses (seconds) |
| `DEFAULT_RPM_LIMIT` | `60` | Default requests-per-minute per API key |

---

## 🔌 Connecting AI Coding Agents (Cline, Cursor, Roo Code, etc.)

### 1. Cline / Roo Code (VS Code Extension)
- **API Provider**: `OpenAI Compatible`
- **Base URL**: `http://localhost:8080/v1`
- **API Key**: `sk-vllm-...` (Generated in Admin Dashboard)
- **Model ID**: `Qwen/Qwen2.5-Coder-7B-Instruct` (or your configured model)

### 2. Python OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-vllm-your-key-here",
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-Coder-7B-Instruct",
    messages=[{"role": "user", "content": "Write a binary search algorithm in Python"}],
    stream=True,
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### 3. Checking Token Usage & Quotas (CLI / API)

Each API key can query its cumulative token usage and active quota limits via the OpenAI-style telemetry endpoint:

```bash
curl -X GET "http://localhost:8080/v1/usage" \
  -H "Authorization: Bearer sk-vllm-your-key-here"
```

**Response Format:**
```json
{
  "usage": {
    "prompt_tokens": 1420,
    "completion_tokens": 580,
    "total_tokens": 2000,
    "prompt_tokens_details": {
      "cached_tokens": 850
    },
    "completion_tokens_details": {
      "reasoning_tokens": 0
    }
  },
  "limits": {
    "daily_tokens_used": 1250,
    "daily_tokens_limit": 50000,
    "total_tokens_used": 2000,
    "total_tokens_limit": 500000
  }
}
```

Users can also visit `http://localhost:8080/dashboard` in any web browser, enter their API key, and view interactive offline pie charts for both **Total Usage** and **Daily Usage** against their quota.

---

## 🧪 Running Automated Tests

Run the test suite locally using pytest:
```bash
python -m pytest tests/
```
