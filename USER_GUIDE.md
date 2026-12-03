# 🚀 Convertor AI Gateway — Developer & Coding Agent Guide
### Step-by-step setup guide for AI Coding Agents, IDEs, and OpenAI-compatible clients
**Version:** 2.0  
**API Base URL:** `http://localhost:8080/v1`  
**User Usage Dashboard:** `http://localhost:8080/dashboard`

---

## 🎯 1. Overview & Key Benefits for Coding Agents

Autonomous AI coding agents—such as **Cline**, **Roo Code**, **Continue.dev**, **Aider**, and **Cursor**—scan repositories, read files, execute tests, and refactor code iteratively. **Convertor AI** provides a high-throughput, OpenAI-compatible gateway in front of local **vLLM** GPU inference servers.

```mermaid
flowchart LR
    subgraph IDE ["Development Environment (IDE / CLI)"]
        direction TB
        C1["Cline / Roo Code"]
        C2["Continue.dev"]
        C3["Aider CLI"]
        C4["Cursor / Windsurf"]
    end

    subgraph GW ["Convertor vLLM Gateway (:8080)"]
        direction TB
        A["API Key Auth & Token Quotas"]
        B["Model Aliases"]
        K["Multi-Tier Cache & KV Prefix Cache"]
        Q["2-Tier Priority Queue"]
    end

    subgraph GPU ["vLLM GPU Engine (:8005)"]
        M1["Qwen3.8-27B-FP8 + LoRA"]
    end

    IDE -->|"OpenAI API (/v1/chat/completions)"| GW
    GW -->|"High-Throughput Streaming"| GPU
```

### 💎 Why Use Convertor Gateway?
1. **🔒 100% On-Premise Privacy:** Source code, environment variables, and architecture never leave your local network.
2. **⚡ Accelerated KV Prefix Caching:** Coding agents resend project rules and file trees on every turn. vLLM Automatic Prefix Caching (APC) + Convertor's multi-tier RAM cache cut latency dramatically.
3. **🏷️ Model Aliases:** Map any client-expected model name (e.g., `gpt-4o` or `claude-3-5-sonnet`) to your local vLLM model without changing agent code.
4. **🔔 Quota Alerts:** The `/dashboard` portal provides real-time token tracking with 85% and 100% daily quota alerts.

---

## ⚙️ 2. Connection Specifications

Configure any OpenAI-compatible client with the following settings:

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **API Provider** | `OpenAI Compatible` / `Generic OpenAI` | Standard OpenAI v1 protocol |
| **Base URL** | `http://<gateway-host>:8080/v1` | Always include the `/v1` suffix |
| **API Key** | `sk-vllm-...` | Generated in the Admin Dashboard |
| **Default Model ID** | `Qwen/Qwen3.8-27B-FP8` | Active vLLM model (or LoRA module name) |
| **Context Window** | `32768` (up to `1000000`) | Supports 1M context via YaRN + CPU Offload |
| **Max Output Tokens** | `4096` – `16384` | Maximum generated tokens per turn |
| **Streaming** | `true` | Full SSE streaming with keep-alive heartbeats |
| **Temperature** | `0.0` – `0.2` | Recommended for deterministic code generation |

---

## 🛠️ 3. IDE & Coding Agent Setup

### 1. Cline (VS Code)
1. Install **Cline** from the VS Code Marketplace and open **Settings ⚙️**.
2. Set **API Provider** to **OpenAI Compatible**.
3. Enter:
   - **Base URL:** `http://<gateway-host>:8080/v1`
   - **API Key:** Your `sk-vllm-...` key
   - **Model ID:** `Qwen/Qwen3.8-27B-FP8` (or your configured alias)
4. Set **Temperature** to `0.1` and click **Done**.

### 2. Roo Code (Roo-Cline)
1. Open Roo Code **Settings ⚙️** → **Providers**.
2. Select **OpenAI Compatible**.
3. Enter the same **Base URL**, **API Key**, and **Model ID**.

### 3. Continue.dev (VS Code / JetBrains)
Add the following to `~/.continue/config.json`:
```json
{
  "models": [
    {
      "title": "Convertor Qwen 3.8",
      "provider": "openai",
      "model": "Qwen/Qwen3.8-27B-FP8",
      "apiBase": "http://<gateway-host>:8080/v1",
      "apiKey": "sk-vllm-YOUR_KEY_HERE"
    }
  ]
}
```

### 4. Aider CLI
```bash
export OPENAI_API_BASE=http://<gateway-host>:8080/v1
export OPENAI_API_KEY=sk-vllm-YOUR_KEY_HERE
aider --model openai/Qwen/Qwen3.8-27B-FP8
```

### 5. Python OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<gateway-host>:8080/v1",
    api_key="sk-vllm-YOUR_KEY_HERE",
)

resp = client.chat.completions.create(
    model="Qwen/Qwen3.8-27B-FP8",
    messages=[{"role": "user", "content": "Write a thread-safe LRU cache in Python."}],
    stream=True,
)
for chunk in resp:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

---

## 📊 4. User Dashboard & Quota Monitoring

Visit `http://<gateway-host>:8080/dashboard` and enter your API key to view:
- **Lifetime & Daily Token Usage** (works even when quotas are exhausted)
- **Active Server Models** and live online/loading/offline status
- **Latest Request Inspector** (prompt, completion, KV cache hits)
- **Browser & In-Page Alerts** at 85% and 100% daily quota utilization
