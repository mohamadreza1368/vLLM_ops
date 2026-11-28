#!/usr/bin/env python3
"""
Convertor vLLM - LoRA Adapter Test Script
اسکریپت تست و اعتبارسنجی مدل ادپتر LoRA (qwen3.8-opencode) از طریق Convertor Gateway

نحوه اجرا:
    python test_lora_adapter.py
یا با کلید اختصاصی:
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
    print("⚠️ پکیج openai نصب نیست. در حال استفاده از کتابخانه استاندارد urllib...")
    OpenAI = None


def parse_args():
    parser = argparse.ArgumentParser(description="تست مدل ادپتر LoRA در Convertor vLLM")
    parser.add_argument(
        "--url",
        default=os.getenv("GATEWAY_URL", "http://localhost:8080/v1"),
        help="آدرس پایه گیتوی (پیش‌فرض: http://localhost:8080/v1)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("CONVERTOT_API_KEY", ""),
        help="کلید API ساخته‌شده در داشبورد ادمین (sk-vllm-...)",
    )
    parser.add_argument(
        "--model",
        default="qwen3.8-opencode",
        help="نام مدل ادپتر برای تست (پیش‌فرض: qwen3.8-opencode)",
    )
    parser.add_argument(
        "--prompt",
        default="یک کلاس کش LRU (Least Recently Used) کامل در پایتون با استفاده از OrderedDict بنویس که متدهای get و put با پیچیدگی O(1) داشته باشد.",
        help="پرامپت ارسالی برای تست تولید کد",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        choices=["low", "medium", "high", "xhigh"],
        help="درجه سختی استدلال (پیش‌فرض: high - به صورت خودکار به xhigh نگاشت می‌شود)",
    )
    return parser.parse_args()


def check_models_endpoint(base_url: str, api_key: str):
    """بررسی اندپوینت /v1/models جهت اطمینان از وجود ادپتر"""
    import urllib.request
    import urllib.error

    clean_url = base_url.rstrip("/")
    if not clean_url.endswith("/v1"):
        models_url = f"{clean_url}/v1/models"
    else:
        models_url = f"{clean_url}/models"

    print(f"\n🔍 ۱. بررسی فهرست مدل‌های در دسترس از {models_url} ...")
    req = urllib.request.Request(
        models_url,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data", [])
            model_ids = [m.get("id") for m in models]
            print("✅ مدل‌های لودشده در سرور:")
            for mid in model_ids:
                if mid == "qwen3.8-opencode":
                    print(f"   ✨ \033[92m{mid}\033[0m  <-- [ادپتر LoRA فعال]")
                else:
                    print(f"   🔹 {mid}")
            return model_ids
    except urllib.error.HTTPError as err:
        print(f"⚠️ خطای HTTP {err.code}: {err.read().decode('utf-8', errors='ignore')}")
    except Exception as exc:
        print(f"⚠️ امکان اتصال به اندپوینت مدل‌ها فراهم نشد: {exc}")
    return []


def run_with_openai_sdk(base_url: str, api_key: str, model: str, prompt: str, reasoning_effort: str):
    """تست استریمینگ با کتابخانه رسمی OpenAI"""
    print(f"\n🚀 ۲. ارسال درخواست چت استریم به مدل «{model}» ...")
    print(f"📝 پرامپت: {prompt}")
    print(f"⚙️ پارامتر reasoning_effort: {reasoning_effort}")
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
                    print(f"📊 آمار توکن‌های مصرفی (Usage):")
                    print(f"   - توکن‌های ورودی (Prompt):     {u.prompt_tokens}")
                    print(f"   - توکن‌های خروجی (Completion): {u.completion_tokens}")
                    print(f"   - کل توکن‌ها (Total):          {u.total_tokens}")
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
        print(f"⏱️ زمان پاسخ‌دهی کل: {elapsed:.2f} ثانیه | زمان دریافت اولین توکن (TTFT): {ttft:.2f} ثانیه")
        print("🎉 تست ادپتر LoRA با موفقیت کامل انجام شد!")

    except Exception as e:
        print(f"\n❌ بروز خطا هنگام فراخوانی: {e}")


def run_with_urllib(base_url: str, api_key: str, model: str, prompt: str, reasoning_effort: str):
    """تست با کتابخانه استاندارد پایتون (بدون نیاز به نصب پکیج خارجی)"""
    import urllib.request
    import urllib.error

    chat_url = base_url.rstrip("/")
    if not chat_url.endswith("/v1"):
        chat_url = f"{chat_url}/v1/chat/completions"
    else:
        chat_url = f"{chat_url}/chat/completions"

    print(f"\n🚀 ۲. ارسال درخواست به {chat_url} با مدل «{model}» ...")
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
            print(f"⏱️ زمان پاسخ: {elapsed:.2f} ثانیه")
            choice = data.get("choices", [{}])[0]
            msg = choice.get("message", {})
            if msg.get("reasoning_content"):
                print(f"\n🧠 تفکر مدل:\n{msg.get('reasoning_content')}\n")
            print("💻 پاسخ کد مدل:\n" + "=" * 70)
            print(msg.get("content", ""))
            print("=" * 70)
            usage = data.get("usage", {})
            print(f"📊 توکن‌ها: Prompt: {usage.get('prompt_tokens')}, Completion: {usage.get('completion_tokens')}, Total: {usage.get('total_tokens')}")
            print("🎉 تست ادپتر LoRA با موفقیت انجام شد!")
    except urllib.error.HTTPError as err:
        print(f"❌ خطای HTTP {err.code}: {err.read().decode('utf-8', errors='ignore')}")
    except Exception as exc:
        print(f"❌ خطا: {exc}")


def main():
    args = parse_args()
    api_key = args.api_key.strip()
    if not api_key:
        print("💡 نکته: کلید API مشخص نشده است. می‌توانید کلید کامل را از داشبورد http://localhost:8080/admin دریافت کنید.")
        try:
            user_input = input("لطفاً کلید API کامل خود را وارد کنید (sk-vllm-...): ").strip()
            if user_input:
                api_key = user_input
        except (EOFError, KeyboardInterrupt):
            pass

    if api_key and ("..." in api_key or (api_key.startswith("sk-vllm-") and len(api_key) <= 18)):
        print(f"\n⚠️ اخطار: کلید ارائه‌شده ('{api_key}') شبیه به پیشوند کوتاه است، نه کلید اصلی ۴۸ کاراکتری!")
        print("   پیشوند موجود در جدول ادمین فقط برای شناسایی است.")
        print("   اگر کلید اصلی را ندارید، در داشبورد ادمین روی دکمه 🔄 (Rotate) کاربر کلیک کنید تا کلید جدید کامل تولید و نمایش داده شود.\n")

    # 1. Check models
    check_models_endpoint(args.url, api_key)

    # 2. Run completion
    if OpenAI is not None:
        run_with_openai_sdk(args.url, api_key, args.model, args.prompt, args.reasoning_effort)
    else:
        run_with_urllib(args.url, api_key, args.model, args.prompt, args.reasoning_effort)


if __name__ == "__main__":
    main()
