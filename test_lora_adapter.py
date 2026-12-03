#!/usr/bin/env python3
"""
Convertor vLLM - LoRA Adapter Test Script
Test and validation script for the LoRA adapter model (qwen3.8-opencode) via Convertor Gateway

Usage:
    python test_lora_adapter.py
Or with a dedicated API key:
    python test_lora_adapter.py --api-key sk-vllm-your-key-here
"""

import argparse
import json
import os
import sys
import time

try:
    from openai import OpenAI
except ImportError:
    print("⚠️ openai package is not installed. Falling back to standard library urllib...")
    OpenAI = None


def parse_args():
    parser = argparse.ArgumentParser(description="Test LoRA adapter model on Convertor vLLM")
    parser.add_argument(
        "--url",
        default=os.getenv("GATEWAY_URL", "http://localhost:8080/v1"),
        help="Gateway base URL (default: http://localhost:8080/v1)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("CONVERTOR_API_KEY", ""),
        help="API key created in the admin dashboard (sk-vllm-...)",
    )
    parser.add_argument(
        "--model",
        default="qwen3.8-opencode",
        help="Adapter model name to test (default: qwen3.8-opencode)",
    )
    parser.add_argument(
        "--prompt",
        default="Write a complete LRU (Least Recently Used) cache class in Python using OrderedDict with O(1) get and put methods.",
        help="Prompt to send for code generation testing",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning effort level (default: high - automatically mapped to xhigh)",
    )
    return parser.parse_args()


def check_models_endpoint(base_url: str, api_key: str):
    """Check /v1/models endpoint to verify adapter availability."""
    import urllib.request
    import urllib.error

    clean_url = base_url.rstrip("/")
    if not clean_url.endswith("/v1"):
        models_url = f"{clean_url}/v1/models"
    else:
        models_url = f"{clean_url}/models"

    print(f"\n🔍 1. Checking available models at {models_url} ...")
    req = urllib.request.Request(
        models_url,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data", [])
            model_ids = [m.get("id") for m in models]
            print("✅ Loaded models on server:")
            for mid in model_ids:
                if mid == "qwen3.8-opencode":
                    print(f"   ✨ \033[92m{mid}\033[0m  <-- [Active LoRA Adapter]")
                else:
                    print(f"   🔹 {mid}")
            return model_ids
    except urllib.error.HTTPError as err:
        print(f"⚠️ HTTP Error {err.code}: {err.read().decode('utf-8', errors='ignore')}")
    except Exception as exc:
        print(f"⚠️ Could not connect to models endpoint: {exc}")
    return []


def run_with_openai_sdk(base_url: str, api_key: str, model: str, prompt: str, reasoning_effort: str):
    """Test streaming completion using the official OpenAI SDK."""
    print(f"\n🚀 2. Sending streaming chat request to model '{model}' ...")
    print(f"📝 Prompt: {prompt}")
    print(f"⚙️ reasoning_effort: {reasoning_effort}")
    print("-" * 70)

    client = OpenAI(
        base_url=base_url,
        api_key=api_key or "sk-vllm-placeholder",
    )

    start_time = time.time()
    first_token_time = None
    full_content = []
    reasoning_content = []

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert AI programming assistant."},
                {"role": "user", "content": prompt},
            ],
            stream=True,
            stream_options={"include_usage": True},
            reasoning_effort=reasoning_effort,
        )

        for chunk in response:
            if not chunk.choices:
                # Usage chunk at the end
                if hasattr(chunk, "usage") and chunk.usage:
                    u = chunk.usage
                    print("\n" + "=" * 70)
                    print(f"📊 Token Usage:")
                    print(f"   - Prompt tokens:     {u.prompt_tokens}")
                    print(f"   - Completion tokens: {u.completion_tokens}")
                    print(f"   - Total tokens:      {u.total_tokens}")
                continue

            delta = chunk.choices[0].delta

            # Capturing chain-of-thought tokens if present
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                if first_token_time is None:
                    first_token_time = time.time()
                sys.stdout.write(f"\033[90m{delta.reasoning_content}\033[0m")
                sys.stdout.flush()
                reasoning_content.append(delta.reasoning_content)

            # Capturing actual answer / code tokens
            if delta.content:
                if first_token_time is None:
                    first_token_time = time.time()
                sys.stdout.write(delta.content)
                sys.stdout.flush()
                full_content.append(delta.content)

        elapsed = time.time() - start_time
        ttft = (first_token_time - start_time) if first_token_time else elapsed
        print("\n" + "-" * 70)
        print(f"⏱️ Total latency: {elapsed:.2f}s | Time to First Token (TTFT): {ttft:.2f}s")
        print("🎉 LoRA adapter test completed successfully!")

    except Exception as e:
        print(f"\n❌ Request error: {e}")


def run_with_urllib(base_url: str, api_key: str, model: str, prompt: str, reasoning_effort: str):
    """Test using Python standard library (no external dependencies required)."""
    import urllib.request
    import urllib.error

    chat_url = base_url.rstrip("/")
    if not chat_url.endswith("/v1"):
        chat_url = f"{chat_url}/v1/chat/completions"
    else:
        chat_url = f"{chat_url}/chat/completions"

    print(f"\n🚀 2. Sending request to {chat_url} with model '{model}' ...")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert AI programming assistant."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "reasoning_effort": reasoning_effort,
    }

    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'sk-vllm-placeholder'}",
        },
        method="POST",
    )

    start_time = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            elapsed = time.time() - start_time
            print(f"⏱️ Response time: {elapsed:.2f}s")
            choice = data.get("choices", [{}])[0]
            msg = choice.get("message", {})
            if msg.get("reasoning_content"):
                print(f"\n🧠 Model Reasoning:\n{msg.get('reasoning_content')}\n")
            print("💻 Model Code Response:\n" + "=" * 70)
            print(msg.get("content", ""))
            print("=" * 70)
            usage = data.get("usage", {})
            print(f"📊 Tokens: Prompt: {usage.get('prompt_tokens')}, Completion: {usage.get('completion_tokens')}, Total: {usage.get('total_tokens')}")
            print("🎉 LoRA adapter test completed successfully!")
    except urllib.error.HTTPError as err:
        print(f"❌ HTTP Error {err.code}: {err.read().decode('utf-8', errors='ignore')}")
    except Exception as exc:
        print(f"❌ Error: {exc}")


def main():
    args = parse_args()
    api_key = args.api_key.strip()
    if not api_key:
        print("💡 Note: No API key provided. You can generate a key from the admin dashboard at http://localhost:8080/admin.")
        try:
            user_input = input("Enter your full API key (sk-vllm-...): ").strip()
            if user_input:
                api_key = user_input
        except (EOFError, KeyboardInterrupt):
            pass

    if api_key and ("..." in api_key or (api_key.startswith("sk-vllm-") and len(api_key) <= 18)):
        print(f"\n⚠️ Warning: The provided key ('{api_key}') looks like a truncated prefix, not a full 48-character secret key!")
        print("   The prefix shown in the admin table is for identification only.")
        print("   If you lost the full key, click the 🔄 (Rotate) button in the admin dashboard to generate a new one.\n")

    # 1. Check models
    check_models_endpoint(args.url, api_key)

    # 2. Run completion
    if OpenAI is not None:
        run_with_openai_sdk(args.url, api_key, args.model, args.prompt, args.reasoning_effort)
    else:
        run_with_urllib(args.url, api_key, args.model, args.prompt, args.reasoning_effort)


if __name__ == "__main__":
    main()
