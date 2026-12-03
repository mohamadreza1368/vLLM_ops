import base64
import os
import subprocess
import sys
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MD_PATH = BASE_DIR / "USER_GUIDE.md"
HTML_PATH = BASE_DIR / "USER_GUIDE.html"
PDF_PATH = BASE_DIR / "USER_GUIDE.pdf"
DOCS_IMG_DIR = BASE_DIR / "docs" / "images"


def get_base64_image(img_path: Path) -> str:
    if not img_path.exists():
        print(f"Warning: Image not found at {img_path}")
        return ""
    with open(img_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    ext = img_path.suffix.lower().replace(".", "")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{data}"


def build_html() -> str:
    dash_img_b64 = get_base64_image(DOCS_IMG_DIR / "dashboard_overview.png")
    alias_img_b64 = get_base64_image(DOCS_IMG_DIR / "model_aliases.png")

    dash_img_tag = f'<img src="{dash_img_b64}" alt="User Dashboard Overview" class="screenshot" />' if dash_img_b64 else ""
    alias_img_tag = f'<img src="{alias_img_b64}" alt="Model Aliases Configuration" class="screenshot" />' if alias_img_b64 else ""

    html_content = f"""<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Convertor AI Gateway — Developer & Coding Agent Guide</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        @page {{
            size: A4 portrait;
            margin: 14mm 15mm 14mm 15mm;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #ffffff;
            color: #1e293b;
            line-height: 1.7;
            font-size: 10pt;
            direction: ltr;
            text-align: left;
            -webkit-print-color-adjust: exact;
            print-color-adjust: exact;
        }}
        .header-banner {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
            color: #ffffff;
            padding: 22px 24px;
            border-radius: 14px;
            margin-bottom: 20px;
            page-break-inside: avoid;
        }}
        .header-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #bfdbfe;
            font-size: 9pt;
            font-weight: 700;
            padding: 3px 12px;
            border-radius: 20px;
            margin-bottom: 10px;
            border: 1px solid rgba(255, 255, 255, 0.25);
        }}
        .header-title {{ font-size: 17pt; font-weight: 800; margin-bottom: 8px; line-height: 1.3; color: #ffffff; }}
        .header-desc {{ font-size: 10pt; color: #e2e8f0; line-height: 1.65; }}
        h2 {{ font-size: 13pt; font-weight: 700; color: #0f172a; margin: 22px 0 10px 0; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
        h3 {{ font-size: 11pt; font-weight: 700; color: #1e3a8a; margin: 14px 0 6px 0; }}
        p {{ margin-bottom: 10px; }}
        ul, ol {{ margin: 8px 0 12px 22px; }}
        li {{ margin-bottom: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 12px 0 16px 0; font-size: 9.2pt; }}
        th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
        th {{ background-color: #f1f5f9; font-weight: 700; color: #0f172a; }}
        code {{
            font-family: 'JetBrains Mono', monospace;
            background: #f1f5f9;
            padding: 2px 5px;
            border-radius: 4px;
            font-size: 8.8pt;
            color: #0f172a;
        }}
        pre {{
            background: #0f172a;
            color: #e2e8f0;
            padding: 12px 14px;
            border-radius: 8px;
            overflow-x: auto;
            font-family: 'JetBrains Mono', monospace;
            font-size: 8.6pt;
            line-height: 1.5;
            margin: 10px 0 14px 0;
        }}
        .screenshot {{
            width: 100%;
            border-radius: 10px;
            border: 1px solid #cbd5e1;
            margin: 12px 0;
            page-break-inside: avoid;
        }}
    </style>
</head>
<body>
    <div class="header-banner">
        <div class="header-badge">Convertor AI Gateway • v2.0</div>
        <div class="header-title">Developer &amp; AI Coding Agent Integration Guide</div>
        <div class="header-desc">
            High-performance, OpenAI-compatible API gateway for local vLLM GPU clusters.
            Designed for Cline, Roo Code, Continue.dev, Aider, Cursor, and Python/TS applications.
        </div>
    </div>

    <h2>1. Connection Specifications</h2>
    <table>
        <thead>
            <tr><th>Parameter</th><th>Value</th><th>Notes</th></tr>
        </thead>
        <tbody>
            <tr><td><strong>API Provider</strong></td><td><code>OpenAI Compatible</code></td><td>Standard OpenAI v1 REST &amp; SSE protocol</td></tr>
            <tr><td><strong>Base URL</strong></td><td><code>http://&lt;gateway-host&gt;:8080/v1</code></td><td>Always include <code>/v1</code></td></tr>
            <tr><td><strong>API Key</strong></td><td><code>sk-vllm-...</code></td><td>Generated in Admin Dashboard (<code>/admin</code>)</td></tr>
            <tr><td><strong>Default Model</strong></td><td><code>Qwen/Qwen3.8-27B-FP8</code></td><td>Or any configured Model Alias / LoRA module</td></tr>
            <tr><td><strong>Context Window</strong></td><td>Up to <code>1,000,000</code> tokens</td><td>YaRN + SimpleCPUOffloadConnector</td></tr>
        </tbody>
    </table>

    <h2>2. IDE &amp; Coding Agent Setup</h2>
    <h3>Cline / Roo Code (VS Code)</h3>
    <ol>
        <li>Open <strong>Settings</strong> and set <strong>API Provider</strong> to <code>OpenAI Compatible</code>.</li>
        <li>Set <strong>Base URL</strong> to <code>http://&lt;gateway-host&gt;:8080/v1</code>.</li>
        <li>Paste your <code>sk-vllm-...</code> API key and select <code>Qwen/Qwen3.8-27B-FP8</code>.</li>
    </ol>

    <h3>Python OpenAI SDK</h3>
    <pre>from openai import OpenAI

client = OpenAI(
    base_url="http://&lt;gateway-host&gt;:8080/v1",
    api_key="sk-vllm-YOUR_KEY_HERE",
)
resp = client.chat.completions.create(
    model="Qwen/Qwen3.8-27B-FP8",
    messages=[{{"role": "user", "content": "Hello!"}}],
)</pre>

    <h2>3. User Dashboard &amp; Quota Monitoring</h2>
    <p>Visit <code>http://&lt;gateway-host&gt;:8080/dashboard</code> to monitor lifetime/daily token usage, inspect recent requests, and receive 85% / 100% quota alerts.</p>
    {dash_img_tag}
    {alias_img_tag}
</body>
</html>
"""
    return html_content


def main():
    print("Generating English USER_GUIDE.html...")
    html_code = build_html()
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_code)
    print(f"Generated HTML at: {HTML_PATH}")

    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    browser_bin = next((c for c in candidates if os.path.exists(c)), None)
    if not browser_bin:
        print("Notice: Chrome/Edge not found; skipping PDF compilation.")
        return

    print(f"Using browser: {browser_bin}")
    cmd = [
        browser_bin,
        "--headless=new",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        str(HTML_PATH),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if PDF_PATH.exists() and PDF_PATH.stat().st_size > 0:
        size_kb = PDF_PATH.stat().st_size / 1024
        print(f"SUCCESS: PDF generated at {PDF_PATH} ({size_kb:.1f} KB)")
    else:
        print(f"Warning: PDF generation returned: {result.stderr}")


if __name__ == "__main__":
    main()
