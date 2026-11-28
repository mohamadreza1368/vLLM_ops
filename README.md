# Convertor vLLM 🚀

> **High-Performance, Production-Ready OpenAI-Compatible API Gateway & Management Dashboard for vLLM (GPU Accelerated)**

[![Docker](https://img.shields.io/badge/docker-compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![vLLM](https://img.shields.io/badge/inference-vLLM-blue.svg)](https://github.com/vllm-project/vllm)
[![FastAPI](https://img.shields.io/badge/gateway-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20v1%20Compatible-412991.svg)](https://platform.openai.com/docs/api-reference)
[![Tests](https://img.shields.io/badge/tests-104%20passed-success.svg)](https://docs.pytest.org/)

**Convertor vLLM** is an enterprise-grade API Gateway, Hardware Observability, and Governance Platform designed to front high-throughput **vLLM** inference servers. It bridges autonomous AI coding agents (such as **Cline**, **Cursor**, **Roo Code**, **Mimo**, **LangChain**, and **LlamaIndex**) and production clients directly to your local GPU-accelerated LLMs.

---

## 🌟 Key Features

### ⚡ Extreme Inference & 1M Context Engine
- **vLLM PagedAttention & Continuous Batching**: Handles tens or hundreds of concurrent streaming requests with maximum GPU compute utilization and low memory fragmentation.
- **1,000,000 Token Context Support (YaRN + SimpleCPUOffload)**: Native integration with vLLM's `SimpleCPUOffloadConnector` and automatic prefix caching (`--enable-prefix-caching`), offloading inactive KV-cache blocks directly to host CPU RAM (120+ GB) for ultra-long context inference without GPU Out-Of-Memory (OOM).
- **Thinking / Reasoning Models Support**: Native chain-of-thought parsing via `--reasoning-parser qwen3` (or `deepseek_r1`), with streaming `reasoning_content` deltas and optional auto-thinking tag formatting (`ENABLE_AUTO_THINKING_TAGS`).
- **Active SSE Keep-Alive Heartbeat**: Sends periodic `: keep-alive\n\n` comments during queue wait and heavy prompt evaluation so IDE clients and reverse proxies never timeout.
- **2-Tier Priority Queueing & Concurrency Limiting**: Distinguishes VIP Tier 1 requests (head-of-line) from standard Tier 2 requests with configurable concurrency throttles.

### 🚀 Multi-Tier Caching System
- **Sub-Millisecond Prompt Cache (Exact Match)**: Instant `< 1ms` cached responses (`X-Cache: HIT`) for identical prompts, saving GPU compute for repetitive agent loops.
- **Semantic Cache (Vector Similarity)**: Matches semantically equivalent prompts via embedding cosine similarity with a configurable threshold.
- **Metadata Cache (RAM Layer)**: Eliminates database lookups for API key verification and rate limiting, reducing authorization latency to microseconds.

### 🛡️ Enterprise Security & Multi-Role RBAC
- **3-Tier Role-Based Access Control (RBAC)**:
  - **👑 Super Admin (`superadmin`)**: Full system authority, administrative user provisioning, key deletion, full token reset, model synchronization, and database maintenance.
  - **🛡️ Regular Admin (`admin`)**: Day-to-day operations including API key creation, token quota adjustments, daily token resets, cache purging, and request logging toggles. (Restricted from deleting keys or managing other admins).
  - **🌐 Network Monitor (`network`)**: Dedicated role for NOC and network engineering teams. Restricted **exclusively** to the GPU temperature monitoring page (`/temperature`) with zero access to any keys, models, logs, or system statistics.
- **Cryptographic Key Hashing**: API keys are hashed using **PBKDF2-HMAC-SHA256** with unique salts and revealed only once upon creation.
- **Multi-Tier Token Quotas**: Total lifetime limits and daily token quotas with automated UTC midnight resets.
- **Sliding-Window Rate Limiter (RPM)**: Zero-overhead in-memory rate limiting per key with automated retry-after calculations.
- **Self-Healing SQLite Database Engine**: Automatic corruption detection with instant timestamped backups and live recovery for `.db`, `-wal`, and `-shm` files.

### 💎 Observability & Hardware Telemetry
- **Admin Management Dashboard (`/admin`)**:
  - **Cyber OLED Dynamic Tachometer Gauge**: High-tech SVG radial gauge (0°C, 50°C, 100°C) with thermal gradient color coding (emerald, cyan, amber, rose), ambient glow, and high-temp alert pulsing (>80°C).
  - **Live vLLM Prometheus Metrics**: Real-time KV cache utilization %, waiting/running request queues, generation & prompt throughput (tokens/sec).
  - **Live Polling**: Dynamic background polling every 3 seconds without full-page reloads.
  - **Compact Number Formatting**: Automatic human-readable scaling (`1K`, `1M`, `2B`) for large request and token metrics with exact full counts on hover tooltips.
  - **7-Day Request Analytics**: Pure CSS bar charts with cached response breakdown.
  - **Smart Prompt Inspector**: Formatted chat messages view, unescaped syntax-colored JSON tree, and raw prompt/completion payloads.
- **Dedicated Hardware Temperature Portal (`/temperature`)**:
  - Standalone, isolated dashboard built specifically for infrastructure and network monitoring teams.
  - Exclusively displays the GPU radial gauge and device health; strictly avoids leaking any models, API keys, logs, or user statistics.
  - Dedicated login interface at `/temperature/login` with brute-force lockouts.
- **User Token Usage Dashboard (`/dashboard`)**:
  - Self-service token portal for client applications and end-users.
  - Works reliably even if quotas are completely exhausted (isolated 120 RPM rate limiter).
  - Offline, pure CSS conic-gradient pie charts for **Lifetime Total Token Usage** and **Daily Token Usage**.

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
├── run_vllm_qwen_1m.sh                # Hardened standalone startup script for Qwen 1M
├── app/
│   ├── main.py                        # FastAPI lifespan, security middlewares & router mounts
│   ├── config.py                      # Dynamic environment settings
│   ├── core/                          # Caching, rate limiting, queues, and security
│   │   ├── cache.py                   # In-memory prompt cache with TTL
│   │   ├── semantic_cache.py          # Vector semantic similarity cache
│   │   ├── metadata_cache.py          # High-speed API key RAM cache
│   │   ├── exceptions.py              # OpenAI-compliant error formatting
│   │   ├── rate_limiter.py            # Sliding window RPM limiter
│   │   ├── request_queue.py           # Priority request queue & concurrency limiter
│   │   └── security.py                # PBKDF2 key hashing & CSRF protection
│   ├── db/                            # SQLite connection manager & repositories (WAL mode)
│   │   ├── session.py                 # SQLite WAL connection manager with self-healing recovery
│   │   ├── migrations.py              # Schema migrations
│   │   └── repositories/
│   │       ├── admin_users.py         # Multi-role admin user management (RBAC)
│   │       ├── api_keys.py            # API key CRUD, quotas, and rotation
│   │       ├── models.py              # Model discovery & whitelisting
│   │       └── logs.py                # Request audit logs & metrics
│   ├── schemas/                       # Pydantic schemas (OpenAI & Admin)
│   ├── services/                      # Business logic layer
│   │   ├── vllm_client.py             # Persistent HTTP client & Prometheus metrics parser
│   │   ├── gpu_service.py             # Hardware telemetry & thermal status provider
│   │   ├── dashboard_service.py       # Metrics aggregation service
│   │   ├── chat_service.py            # Chat execution, streaming, and caching
│   │   ├── model_service.py           # Model discovery & permission checks
│   │   └── background_logger.py       # Asynchronous token logging task
│   ├── api/                           # Route controllers
│   │   ├── admin/                     # Admin control panel routes & templates
│   │   │   ├── auth.py                # Admin authentication & logout
│   │   │   ├── dashboard.py           # Primary admin dashboard & cache actions
│   │   │   ├── keys.py                # API key management & quota actions
│   │   │   ├── models.py              # Model management & synchronization
│   │   │   ├── logs.py                # Request audit log inspector
│   │   │   └── admins.py              # Super Admin user management (RBAC)
│   │   ├── temperature.py             # Dedicated GPU temperature portal for Network NOC
│   │   ├── v1/                        # Chat, models, and usage endpoints
│   │   │   ├── chat.py                # OpenAI chat completions (streaming & batch)
│   │   │   ├── models.py              # Model catalog
│   │   │   └── usage.py               # Token usage & quota limits endpoint
│   │   ├── health.py                  # Health check probes
│   │   └── user_dashboard.py          # User self-service usage dashboard route
│   └── templates/                     # Jinja2 templates (Cyber OLED theme)
│       ├── admin.html                 # Admin portal UI with dynamic radial tachometer gauge
│       ├── admin_users.html           # Super Admin user management & RBAC matrix
│       ├── temperature.html           # Isolated GPU temperature monitoring dashboard
│       ├── temperature_login.html     # Dedicated NOC login portal
│       ├── user_dashboard.html        # User usage portal with offline pie charts
│       └── ...
└── tests/                             # Automated test suite (102 passing tests)
    ├── test_rbac.py                   # Role-Based Access Control test suite
    ├── test_temperature_endpoint.py   # Dedicated /temperature isolation tests
    ├── ...
```

---

## 🚀 Quick Start with Docker Compose

### Prerequisites
1. **NVIDIA GPU** with up-to-date drivers.
2. **Docker Engine** & **Docker Compose** with `nvidia-container-toolkit` installed.

### 1. Launch Services
Run a single command to start both vLLM (GPU) and Convertor Gateway:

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
- **Admin Dashboard**: [http://localhost:8080/admin](http://localhost:8080/admin)
  - Default Username: `admin`
  - Default Password: `admin123456` (Configured in `.env`)
- **Network Team Temperature Portal**: [http://localhost:8080/temperature](http://localhost:8080/temperature)
- **User Usage Dashboard**: [http://localhost:8080/dashboard](http://localhost:8080/dashboard) (Public token usage self-service)
- **Gateway Health**: [http://localhost:8080/health](http://localhost:8080/health)
- **OpenAI API Base URL**: `http://localhost:8080/v1`

---

## 👥 Role-Based Access Control (RBAC)

The gateway supports three distinct administrative user tiers managed by Super Admins:

| Capability | 👑 Super Admin (`superadmin`) | 🛡️ Regular Admin (`admin`) | 🌐 Network Monitor (`network`) |
| :--- | :---: | :---: | :---: |
| **Manage Admin Accounts & Roles** | ✅ | ❌ | ❌ |
| **Delete API Keys & Full Token Reset** | ✅ | ❌ | ❌ |
| **Sync Models with Backend** | ✅ | ❌ | ❌ |
| **Create & Edit API Keys / Quotas** | ✅ | ✅ | ❌ |
| **Reset Daily Token Usage** | ✅ | ✅ | ❌ |
| **Purge Prompt / Semantic Cache** | ✅ | ✅ | ❌ |
| **Inspect Audit Logs & Traffic** | ✅ | ✅ | ❌ |
| **View Dedicated Temperature Gauge (`/temperature`)** | ✅ | ✅ | ✅ |
| **Access Admin Control Panel (`/admin`)** | ✅ | ✅ | ❌ (Strictly Blocked) |

---

## 🛠️ Configuration Reference (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_NAME` | `Qwen/Qwen3.8-27B-FP8` | Hugging Face model repository or local path |
| `DEFAULT_MODEL` | `Qwen/Qwen3.8-27B-FP8` | Default model fallback if omitted in client requests |
| `GPU_MEMORY_UTILIZATION` | `0.75` | Fraction of GPU VRAM allocated to vLLM (0.0 - 1.0) |
| `MAX_MODEL_LEN` | `1000000` | Context window length for the model (1M tokens) |
| `CPU_OFFLOAD_BYTES` | `128849018880` | Host RAM allocated to CPU offloading (~120 GB) |
| `ENABLE_LORA` | `true` | Enable dynamic LoRA adapters support in vLLM |
| `MAX_LORA_RANK` | `32` | Maximum rank for LoRA adapters |
| `LORA_MODULES` | `qwen3.8-opencode=harness-hub/...` | LoRA adapter module mappings (`name=path`) |
| `MAMBA_CACHE_MODE` | `align` | Mamba cache alignment mode |
| `TOOL_CALL_PARSER` | `qwen3_xml` | Tool calling parser for Qwen models (`qwen3_xml` / `qwen3_coder`) |
| `REASONING_PARSER` | `qwen3` | Thinking / reasoning content stream parser |
| `DEFAULT_CHAT_TEMPLATE_KWARGS` | `'{"enable_thinking": false}'` | Default chat template arguments passed to vLLM |
| `ENABLE_AUTO_THINKING_TAGS` | `true` | Enforce `<think>` tag preservation for reasoning models |
| `REASONING_MODELS` | `qwen,deepseek,r1,qwq,...` | Comma-separated identifiers for chain-of-thought models |
| `VLLM_PORT` | `8005` | Internal port exposed by the vLLM engine |
| `GATEWAY_PORT` | `8080` | Port exposed by Convertor Gateway |
| `SUPERADMIN_USERNAME` | `superadmin` | Initial Super Admin username (full system control & RBAC) |
| `SUPERADMIN_PASSWORD` | `superadmin123456` | Initial Super Admin password |
| `ADMIN_USERNAME` | `admin` | Initial Regular Admin username (keys, models & quota management) |
| `ADMIN_PASSWORD` | `admin123456` | Initial Regular Admin password |
| `TEMPERATURE_USERNAME` | `noc` | Dedicated NOC / Network Monitor username (`/temperature` portal) |
| `TEMPERATURE_PASSWORD` | `noc123456` | Dedicated NOC / Network Monitor password |
| `SESSION_SECRET` | `...` | Secret key for encrypted session cookies |
| `ENABLE_PROMPT_CACHE` | `true` | Enable exact prompt matching cache |
| `ENABLE_SEMANTIC_CACHE` | `true` | Enable vector semantic prompt cache |
| `ENABLE_METADATA_CACHE` | `true` | Enable high-speed in-memory API key metadata cache |
| `DEFAULT_RPM_LIMIT` | `120` | Default requests-per-minute per API key |

---

## 🔌 Connecting AI Coding Agents (Cline, Cursor, Roo Code, etc.)

### 1. Cline / Roo Code (VS Code Extension)
- **API Provider**: `OpenAI Compatible`
- **Base URL**: `http://localhost:8080/v1`
- **API Key**: `sk-vllm-...` (Generated in Admin Dashboard)
- **Model ID**: `Qwen/Qwen3.8-27B-FP8` (or your configured model)

### 2. Python OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-vllm-your-key-here",
)

response = client.chat.completions.create(
    model="Qwen/Qwen3.8-27B-FP8",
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
      "reasoning_tokens": 120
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

---

## 🧪 Running Automated Tests

The codebase includes comprehensive test coverage for all features, API endpoints, rate limiting, token governance, database recovery, and RBAC authentication:

```bash
# Run the complete test suite (98 tests)
python -m pytest -q

# Run RBAC-specific tests
python -m pytest tests/test_rbac.py -v

# Run Temperature monitoring tests
python -m pytest tests/test_temperature_endpoint.py -v
```

---

## 📄 License
This project is released under the **MIT License**.
