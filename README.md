<div align="center">
  <img src="app/static/logo.png" alt="MRGH Convertor Logo" height="72" />
  <h1>Convertor vLLM</h1>
  <p><strong>High-Performance, OpenAI-Compatible API Gateway, Hardware Telemetry &amp; Governance Platform for vLLM</strong></p>

  <p>
    <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose" /></a>
    <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/Inference-vLLM-0D9488?style=flat-square" alt="vLLM" /></a>
    <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/Gateway-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
    <a href="https://platform.openai.com/docs/api-reference"><img src="https://img.shields.io/badge/API-OpenAI%20v1%20Compatible-1E293B?style=flat-square" alt="OpenAI v1 Compatible" /></a>
  </p>
</div>

---

**Convertor vLLM** is an enterprise-grade API gateway, observability console, and access-governance platform built to front **vLLM** inference servers. It connects autonomous AI coding agents (**Cline**, **Cursor**, **Roo Code**, **Continue.dev**, **Aider**, **LangChain**) and production applications directly to local GPU-accelerated LLMs with strict multi-role RBAC, token quotas, rate limiting, and tenant-isolated caching.

---

## Visual Tour

### Admin Login Portal
Gleaming MRGH brand showcase, CSRF-protected authentication, brute-force IP lockout, and password visibility toggle.

![Admin Login](docs/images/admin_login.png)

### Admin Dashboard — Engine Status, Token Metrics &amp; GPU Thermal Gauge
Real-time vLLM engine health, total gateway tokens processed, concurrency queue depth, and live NVIDIA GPU radial temperature gauge.

![Admin Dashboard Overview](docs/images/admin_dashboard_top.png)

### Inference Telemetry, 3-Tier Cache &amp; API Key Governance
Live generation/prompt throughput (`tok/s`), 3-tier cache efficiency breakdown, 7-day request/token demand chart, and searchable API key management table.

![Admin Dashboard Telemetry](docs/images/admin_dashboard_telemetry.png)

### Create API Key Modal
Fine-grained per-key controls: RPM rate limit, VIP priority lane, daily/lifetime token quotas, expiration, model allowlisting, audit logging, and per-key caching toggles.

![Create API Key Modal](docs/images/create_api_key_modal.png)

### Isolated NOC GPU Temperature Portal (`/temperature`)
Dedicated, strictly isolated dashboard for Network &amp; Infrastructure Operations teams. Displays only live GPU core temperature and health with zero exposure of models, API keys, logs, or traffic.

![NOC GPU Temperature Portal](docs/images/temperature_portal.png)

---

## Key Features

### Inference &amp; Streaming Engine
- **vLLM Integration (`Qwen/Qwen3.5-2B`)**: Configured out-of-the-box with `VLLM_USE_RUST_FRONTEND=1`, `--trust-remote-code`, `--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, and `--reasoning-parser qwen3`.
- **Reasoning &amp; Tool-Call Support**: Native chain-of-thought (`reasoning_content`) streaming deltas and tool-call normalization.
- **SSE Keep-Alive Heartbeats**: Periodic `: keep-alive\n\n` comments during queue wait and prompt evaluation so IDE clients and reverse proxies never time out.
- **2-Tier Priority Queueing**: Separates VIP Priority 1 requests (head-of-line) from Standard Priority 2 requests with configurable concurrency limits.

### Tenant-Isolated Multi-Tier Caching
- **Exact Prompt Cache (L1)**: Sub-millisecond in-memory responses (`X-Cache: HIT`, `X-Cache-Type: EXACT`) scoped strictly by `tenant_id` (API key ID) to prevent cross-tenant data leakage.
- **Semantic Vector Cache (L2)**: Cosine-similarity matching over normalized query vectors, scoped per `tenant_id` and system prompt hash.
- **Metadata Cache (RAM Layer)**: Fast in-memory lookup for API key validation and permissions.

### Security &amp; 3-Tier RBAC
- **Role-Based Access Control**:
  - `superadmin`: Full system authority, admin user provisioning, key deletion, lifetime token resets, model synchronization, and log purging.
  - `admin`: Day-to-day operations including key creation, quota/RPM updates, daily token resets, cache purging, and logging toggles.
  - `network`: Strictly isolated to `/temperature` and `/temperature/api/live`.
- **Cryptographic Hashing &amp; Hardening**:
  - API keys are generated via `secrets.token_urlsafe(32)` and stored as `SHA-256` hashes with constant-time verification (`hmac.compare_digest`).
  - Admin passwords are hashed with `PBKDF2-HMAC-SHA256` (100,000 iterations, unique 16-byte random salts).
  - CSRF token validation enforced on all state-changing routes including `/admin/logout` and `/temperature/logout`.
  - IP-based login brute-force lockout, `SecurityHeadersMiddleware`, `RequestBodyLimitMiddleware`, and safe CORS credential handling.
- **Self-Healing SQLite (WAL Mode)**: Automatic corruption detection with timestamped backups and subprocess-safe recovery (`shell=False`).

---

## Architecture

```text
vllm_convertor/
├── docker-compose.yml              # Multi-container orchestration (vLLM GPU + Gateway + Autoheal)
├── Dockerfile                      # Production-ready Python 3.11 Gateway container
├── .env.example                    # Environment configuration template
├── requirements.txt                # Python dependencies
├── run.py                          # Local Gateway entrypoint
├── run_vllm_qwen_1m.sh             # Standalone vLLM launch script
├── app/
│   ├── main.py                     # FastAPI factory, lifespan, middlewares & router mounts
│   ├── config.py                   # Dynamic environment settings
│   ├── core/                       # Exact/Semantic/Metadata caches, rate limiter, queue, security
│   ├── db/                         # SQLite WAL session manager, migrations, recovery & repositories
│   ├── schemas/                    # Pydantic schemas (OpenAI & Admin)
│   ├── services/                   # vLLM client, Prometheus parser, chat, GPU, dashboard services
│   ├── api/
│   │   ├── admin/                  # Admin dashboard, auth, keys, models, logs, RBAC admins
│   │   ├── v1/                     # OpenAI-compatible /v1/chat/completions, /v1/models, /v1/usage
│   │   ├── temperature.py          # Isolated NOC GPU temperature portal
│   │   ├── user_dashboard.py       # Self-service user token usage portal
│   │   └── health.py               # /health and /health/live probes
│   ├── static/                     # MRGH logo & static assets
│   └── templates/                  # Cyber OLED Jinja2 templates
└── tests/                          # Automated pytest suite
```

---

## Quick Start

### Option 1: Docker Compose (Recommended for GPU Servers)

1. Copy the environment template and update all default passwords and `SESSION_SECRET`:
   ```bash
   cp .env.example .env
   ```
2. Launch the vLLM backend and Convertor Gateway:
   ```bash
   docker compose up -d
   ```
3. Monitor container startup:
   ```bash
   docker compose logs -f vllm
   docker compose logs -f gateway
   ```

### Option 2: Local Development (Gateway Standalone)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure `.env` (set `WAIT_FOR_VLLM_READY=false` if starting Gateway before vLLM) and run:
   ```bash
   python run.py
   ```
3. Start vLLM separately (Linux / WSL with CUDA):
   ```bash
   export VLLM_USE_RUST_FRONTEND=1
   vllm serve Qwen/Qwen3.5-2B \
     --trust-remote-code \
     --tensor-parallel-size 1 \
     --enable-auto-tool-choice \
     --tool-call-parser qwen3_coder \
     --reasoning-parser qwen3
   ```

---

## Portals &amp; Endpoints

| Portal / Endpoint | URL | Access |
| :--- | :--- | :--- |
| **Admin Login** | `http://localhost:8080/admin/login` | `superadmin` / `admin` |
| **Admin Dashboard** | `http://localhost:8080/admin` | Authenticated Admins |
| **User Usage Dashboard** | `http://localhost:8080/dashboard` | API Key (`sk-vllm-...`) |
| **NOC Temperature Portal** | `http://localhost:8080/temperature/login` | `network` / `admin` / `superadmin` |
| **OpenAI Base URL** | `http://localhost:8080/v1` | Bearer API Key |
| **Health Probe** | `http://localhost:8080/health/live` | Public |

---

## OpenAI SDK Example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-vllm-YOUR_KEY_HERE",
)

stream = client.chat.completions.create(
    model="Qwen/Qwen3.5-2B",
    messages=[{"role": "user", "content": "Write a thread-safe LRU cache in Python."}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

---

## Running Tests

```bash
pytest tests -v
```
