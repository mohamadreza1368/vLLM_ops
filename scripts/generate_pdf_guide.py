import base64
import os
import subprocess
import sys
from pathlib import Path

# Paths
BASE_DIR = Path(r"d:\projects\convertot-vllm")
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

    html_content = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>راهنمای جامع کاربری سامانه هوش مصنوعی (Convertot AI Gateway)</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
    <style>
        @page {{
            size: A4 portrait;
            margin: 14mm 15mm 14mm 15mm;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: 'Vazirmatn', 'Segoe UI', Tahoma, -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #ffffff;
            color: #1e293b;
            line-height: 1.75;
            font-size: 10pt;
            direction: rtl;
            text-align: right;
            -webkit-print-color-adjust: exact;
            print-color-adjust: exact;
        }}

        /* Header Banner */
        .header-banner {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
            color: #ffffff;
            padding: 22px 24px;
            border-radius: 14px;
            margin-bottom: 20px;
            box-shadow: 0 8px 20px -4px rgba(37, 99, 235, 0.2);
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

        .header-title {{
            font-size: 17pt;
            font-weight: 800;
            margin-bottom: 8px;
            line-height: 1.4;
            color: #ffffff;
        }}

        .header-desc {{
            font-size: 10pt;
            color: #e2e8f0;
            line-height: 1.75;
            font-weight: 400;
        }}

        /* Section Headings */
        h2 {{
            font-size: 13pt;
            font-weight: 800;
            color: #0f172a;
            margin-top: 18px;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            border-bottom: 2px solid #e2e8f0;
            padding-bottom: 6px;
            page-break-after: avoid;
            page-break-inside: avoid;
        }}

        h3 {{
            font-size: 11pt;
            font-weight: 700;
            color: #1e3a8a;
            margin-top: 12px;
            margin-bottom: 8px;
            page-break-after: avoid;
        }}

        /* Concept Cards */
        .cards-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin: 12px 0 16px 0;
            page-break-inside: avoid;
        }}

        .concept-card {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-top: 4px solid #3b82f6;
            border-radius: 10px;
            padding: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
            page-break-inside: avoid;
        }}

        .concept-card.accent-green {{
            border-top-color: #10b981;
        }}

        .concept-card.accent-purple {{
            border-top-color: #8b5cf6;
        }}

        .concept-title {{
            font-size: 10.5pt;
            font-weight: 800;
            color: #0f172a;
            margin-bottom: 5px;
        }}

        .concept-body {{
            font-size: 9pt;
            color: #475569;
            line-height: 1.6;
        }}

        /* Modern Table */
        .table-container {{
            margin: 12px 0 16px 0;
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #cbd5e1;
            box-shadow: 0 1px 4px rgba(0,0,0,0.03);
            page-break-inside: avoid;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 9.5pt;
            text-align: right;
        }}

        th {{
            background: #f1f5f9;
            color: #0f172a;
            font-weight: 800;
            padding: 10px 12px;
            border-bottom: 2px solid #cbd5e1;
            font-size: 9.5pt;
        }}

        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #f1f5f9;
            vertical-align: top;
            line-height: 1.6;
        }}

        tr:nth-child(even) td {{
            background-color: #f8fafc;
        }}

        .code-tag {{
            display: inline-block;
            background: #e0f2fe;
            color: #0369a1;
            font-family: Consolas, monospace;
            padding: 2px 7px;
            border-radius: 5px;
            font-weight: 700;
            direction: ltr;
            font-size: 9pt;
        }}

        /* Screenshots / Media */
        .screenshot-card {{
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            padding: 8px;
            margin: 10px 0 12px 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
            page-break-inside: avoid;
            text-align: center;
        }}

        .screenshot-img {{
            max-width: 82%;
            max-height: 250px;
            height: auto;
            border-radius: 6px;
            display: block;
            margin: 0 auto;
            object-fit: contain;
        }}

        .screenshot-caption {{
            font-size: 8.5pt;
            color: #64748b;
            margin-top: 6px;
            font-weight: 600;
        }}

        /* Ordered & Unordered Lists */
        ol, ul {{
            margin-right: 18px;
            margin-bottom: 10px;
        }}

        li {{
            margin-bottom: 5px;
            line-height: 1.65;
            font-size: 9.5pt;
        }}

        li strong {{
            color: #0f172a;
        }}

        /* Callout Box */
        .callout-box {{
            background: #eff6ff;
            border-right: 4px solid #3b82f6;
            border-radius: 8px;
            padding: 10px 14px;
            margin: 10px 0;
            color: #1e3a8a;
            font-size: 9.5pt;
            line-height: 1.65;
            page-break-inside: avoid;
        }}

        .callout-box.tip {{
            background: #f0fdf4;
            border-right-color: #22c55e;
            color: #14532d;
        }}

        /* Code Snippet Box */
        .code-container {{
            background: #0f172a;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0 14px 0;
            border: 1px solid #1e293b;
            direction: ltr;
            text-align: left;
            page-break-inside: avoid;
        }}

        .code-header {{
            background: #1e293b;
            color: #94a3b8;
            padding: 6px 14px;
            font-size: 8pt;
            font-family: Consolas, monospace;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #334155;
        }}

        pre {{
            margin: 0;
            padding: 10px 14px;
            color: #f8fafc;
            font-family: 'Cascadia Code', Consolas, 'Courier New', monospace;
            font-size: 8.5pt;
            line-height: 1.5;
            overflow-x: auto;
        }}

        .code-keyword {{ color: #f43f5e; font-weight: bold; }}
        .code-string {{ color: #34d399; }}
        .code-comment {{ color: #64748b; font-style: italic; }}

        /* FAQ Q&A Items */
        .faq-item {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
            page-break-inside: avoid;
        }}

        .faq-question {{
            font-size: 10pt;
            font-weight: 800;
            color: #1e3a8a;
            margin-bottom: 4px;
            display: flex;
            align-items: center;
            gap: 6px;
        }}

        .faq-answer {{
            font-size: 9.5pt;
            color: #334155;
            line-height: 1.65;
        }}

        /* Footer */
        .footer {{
            margin-top: 24px;
            padding-top: 12px;
            border-top: 2px dashed #cbd5e1;
            text-align: center;
            font-size: 9.5pt;
            color: #475569;
            font-weight: 700;
            page-break-inside: avoid;
        }}

        .step-badge {{
            display: inline-block;
            background: #2563eb;
            color: #ffffff;
            width: 20px;
            height: 20px;
            line-height: 20px;
            border-radius: 50%;
            text-align: center;
            font-size: 8.5pt;
            font-weight: 800;
            margin-left: 6px;
        }}

        .page-break {{
            page-break-before: always;
        }}
    </style>
</head>
<body>

    <!-- ================= PAGE 1 ================= -->
    <div class="header-banner">
        <div class="header-badge">🚀 هوش مصنوعی سازمانی • نگارش ۳.۰</div>
        <h1 class="header-title">🌟 راهنمای جامع و خودمانی استفاده از سامانه هوش مصنوعی (Convertot AI Gateway)</h1>
        <p class="header-desc">
            به سامانه پردازش هوش مصنوعی سازمان خوش آمدید! این سامانه مانند یک نسخه اختصاصی، فوق‌سریع، امن و بدون فیلتر از <strong>ChatGPT</strong> است که روی سرورهای قدرتمند داخلی شرکت با شتاب‌دهنده‌های GPU اجرا می‌شود. با استفاده از این راهنما، بدون نیاز به داشتن دانش فنی، می‌توانید به‌راحتی از امکانات سامانه و داشبورد کاربری آن بهره‌مند شوید.
        </p>
    </div>

    <!-- Section 1: Concepts -->
    <h2>📚 ۱. اصطلاحات مهم به زبان خیلی ساده</h2>
    <div class="cards-grid">
        <div class="concept-card">
            <div class="concept-title">🤖 مدل هوش مصنوعی (Model)</div>
            <div class="concept-body">
                تصور کنید مدل‌ها مثل کارشناسان مختلف هستند. در این سامانه مدل برتر و استدلالی مستقر است که در تحلیل‌های عمیق، استدلال و کدنویسی استاد است.
            </div>
        </div>
        <div class="concept-card accent-green">
            <div class="concept-title">🪙 توکن (Token)</div>
            <div class="concept-body">
                واحد اندازه‌گیری متن در هوش مصنوعی است. تقریباً هر ۲ تا ۳ کلمه فارسی یا انگلیسی معادل چند توکن است؛ همانند بسته اینترنت یا سوخت مصرفی هوش مصنوعی.
            </div>
        </div>
        <div class="concept-card accent-purple">
            <div class="concept-title">🔑 کلید دسترسی (API Key)</div>
            <div class="concept-body">
                یک عبارت طولانی که با <code>sk-</code> شروع می‌شود و حکم کارت شناسایی و رمز عبور اختصاصی شما را دارد تا میزان سهمیه و مصرف شما تفکیک شود.
            </div>
        </div>
    </div>

    <!-- Section 2: Active Models -->
    <h2>🤖 ۲. مدل فعال سرور (آماده سرویس‌دهی)</h2>
    <p style="margin-bottom: 6px;">در این سرور، مدل قدرتمند و بهینه‌سازی شده هوش مصنوعی در دسترس شما قرار دارد:</p>
    <div class="table-container">
        <table>
            <thead>
                <tr>
                    <th style="width: 28%;">نام مدل (شناسه رسمی)</th>
                    <th style="width: 18%;">نام نمایشی</th>
                    <th style="width: 24%;">کاربرد اصلی</th>
                    <th style="width: 30%;">چه زمانی استفاده کنیم؟</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><span class="code-tag">Qwen/Qwen3.8-27B-FP8</span></td>
                    <td><strong>Qwen 3.8-27B</strong></td>
                    <td>هوش اصلی، نگارش، استدلال و برنامه‌نویسی</td>
                    <td>تحلیل مسائل سنگین، تولید متون علمی و اداری، نوشتن کدهای برنامه‌نویسی و کارهای پیچیده با پنجره زمینه طولانی (تا ۲۵۶ هزار توکن).</td>
                </tr>
            </tbody>
        </table>
    </div>

    <!-- ================= PAGE 2 ================= -->
    <div class="page-break"></div>
    <h2>🖥️ ۳. راهنمای کار با داشبورد مصرف توکن کاربران</h2>
    <p>داشبورد کاربری به شما اجازه می‌دهد در هر لحظه وضعیت مصرف، سهمیه روزانه و مدل‌های آنلاین را بدون لاگین پیچیده مشاهده کنید.</p>
    <div class="callout-box">
        🌐 <strong>آدرس دسترسی به داشبورد:</strong>
        <span class="code-tag" style="font-size: 9.5pt; margin-right: 8px;">http://&lt;آدرس-سرور&gt;:8080/dashboard</span>
    </div>

    <div class="screenshot-card">
        <img class="screenshot-img" src="{dash_img_b64}" alt="نمای کلی داشبورد کاربران">
        <div class="screenshot-caption">شکل ۱: نمای کلی داشبورد گزارش مصرف توکن کاربران</div>
    </div>

    <h3>بخش‌های مختلف داشبورد (مطابق شکل بالا):</h3>
    <ol>
        <li><strong>منوی مدل‌های فعال سرور (Active Models):</strong> در بالای صفحه، منوی کشویی وضعیت سبز مدل آنلاین و آماده به کار را نشان می‌دهد. با زدن دکمه <em>«کپی نام مدل»</em>، شناسه رسمی آن برای استفاده کپی می‌شود.</li>
        <li><strong>کادر ورود کلید API:</strong> کلید اختصاصی خود (شروع با <code>sk-</code>) را در کادر قرار داده و دکمه آبی‌رنگ <em>«دریافت آمار»</em> را بزنید.</li>
        <li><strong>نمودار مصرف روزانه توکن‌ها (امروز):</strong> درصد مصرف سهمیه امروز شما را نشان می‌دهد. با نزدیک شدن به ۱۰۰٪ تغییر رنگ هشدار می‌دهد.</li>
        <li><strong>نمودار مصرف کل توکن‌ها:</strong> کل توکن‌های مصرف‌شده از ابتدای ساخت حساب شما را گزارش می‌دهد.</li>
    </ol>

    <!-- ================= PAGE 3 ================= -->
    <div class="page-break"></div>
    <h2>🏷️ ۴. نام‌های مستعار مدل‌ها (Model Aliases) — یک ویژگی راحت و هوشمند</h2>
    <p>
        آیا نوشتن شناسه‌های طولانی مثل <code>Qwen/Qwen3.8-27B-FP8</code> در نرم‌افزارها برایتان سخت است؟  
        با بخش <strong>مدیریت نام‌های مستعار</strong>، می‌توانید یک اسم کوتاه و دلخواه (مثل <code>my-ai</code> یا <code>fast-qwen</code>) تعریف کنید تا در تمام برنامه‌ها فقط با همان اسم کوتاه کار کنید!
    </p>

    <div class="screenshot-card">
        <img class="screenshot-img" src="{alias_img_b64}" alt="مدیریت نام های مستعار مدل">
        <div class="screenshot-caption">شکل ۲: محیط ثبت و مدیریت نام‌های مستعار اختصاصی مدل‌ها</div>
    </div>

    <h3>نحوه ثبت نام مستعار در ۳ مرحله ساده:</h3>
    <p style="margin-bottom: 5px;"><span class="step-badge">۱</span> در بخش <strong>«انتخاب مدل اصلی»</strong>، مدل مورد نظر را انتخاب کنید (مثلاً Qwen).</p>
    <p style="margin-bottom: 5px;"><span class="step-badge">۲</span> در کادر <strong>«نام مستعار دلخواه (Alias)»</strong>، نام مورد نظرتان را بنویسید (مثلاً: <code>fast-model</code> یا <code>my-qwen</code>).</p>
    <p style="margin-bottom: 10px;"><span class="step-badge">۳</span> روی دکمه آبی‌رنگ <strong>«+ ثبت نام مستعار»</strong> کلیک کنید.</p>

    <div class="callout-box tip">
        💡 <strong>نکته امنیتی و شخصی‌سازی:</strong> این نام مستعار فقط متعلق به کلید API اختصاصی شماست و برای سایر کاربران تداخلی ایجاد نمی‌کند. از این پس در هر برنامه‌ای کافی است همین نام کوتاه را وارد کنید.
    </div>

    <!-- ================= PAGE 4 ================= -->
    <div class="page-break"></div>
    <h2>🔌 ۵. نحوه اتصال به سامانه در نرم‌افزارهای مختلف</h2>
    <p>این سامانه کاملاً با استاندارد بین‌المللی <strong>OpenAI</strong> سازگار است. یعنی هر نرم‌افزاری که می‌تواند به ChatGPT متصل شود، به این سامانه نیز متصل خواهد شد!</p>

    <div class="cards-grid" style="grid-template-columns: repeat(3, 1fr); margin: 10px 0;">
        <div class="concept-card">
            <div class="concept-title">📍 ۱. آدرس سرور (Base URL)</div>
            <div class="concept-body"><span class="code-tag">http://&lt;آدرس-سرور&gt;:8080/v1</span></div>
        </div>
        <div class="concept-card accent-green">
            <div class="concept-title">🔑 ۲. کلید دسترسی (API Key)</div>
            <div class="concept-body"><span class="code-tag">sk-...</span> (کلید اختصاصی شما)</div>
        </div>
        <div class="concept-card accent-purple">
            <div class="concept-title">🏷️ ۳. نام مدل (Model Name)</div>
            <div class="concept-body"><span class="code-tag">Qwen/Qwen3.8-27B-FP8</span> یا نام مستعار</div>
        </div>
    </div>

    <h3>نمونه استفاده در نرم‌افزارهای چت (مانند Chatbox یا Open WebUI):</h3>
    <ul>
        <li>وارد بخش <strong>Settings</strong> برنامه شوید.</li>
        <li>ارائه‌دهنده (Provider) را روی <strong>OpenAI API</strong> بگذارید.</li>
        <li>فیلد <strong>API Host / Base URL</strong> را برابر <code>http://&lt;آدرس-سرور&gt;:8080/v1</code> قرار دهید.</li>
        <li>فیلد <strong>API Key</strong> را با کلید خودتان پر کنید و شروع به چت کنید!</li>
    </ul>

    <h3>نمونه استفاده برای برنامه‌نویسان (Python):</h3>
    <div class="code-container">
        <div class="code-header">
            <span>example.py</span>
            <span>Python 3</span>
        </div>
        <pre><span class="code-keyword">from</span> openai <span class="code-keyword">import</span> OpenAI

client = OpenAI(
    base_url=<span class="code-string">"http://&lt;آدرس-سرور&gt;:8080/v1"</span>,
    api_key=<span class="code-string">"sk-your-personal-api-key"</span>
)

response = client.chat.completions.create(
    model=<span class="code-string">"Qwen/Qwen3.8-27B-FP8"</span>,  <span class="code-comment"># یا نام مستعار دلخواه شما (مثلاً my-qwen)</span>
    messages=[
        {{"role": <span class="code-string">"user"</span>, "content": <span class="code-string">"سلام! لطفاً یک خلاصه کوتاه از هوش مصنوعی برای من بنویس."</span>}}
    ]
)

print(response.choices[0].message.content)</pre>
    </div>

    <!-- ================= PAGE 5 ================= -->
    <div class="page-break"></div>
    <h2>❓ ۶. پرسش‌های متداول و راهنمای حل مشکلات</h2>

    <div class="faq-item">
        <div class="faq-question">❓ ۱. اگر سهمیه روزانه من تمام شود چه اتفاقی می‌افتد؟</div>
        <div class="faq-answer">
            پیام خطای سهمیه (<code>Quota Exceeded</code>) دریافت می‌کنید. سهمیه روزانه شما هر شب رأس ساعت ۰۰:۰۰ به صورت خودکار تمدید و صفر می‌شود. اگر برای انجام وظایف به سهمیه بیشتری نیاز دارید، با مدیر سیستم تماس بگیرید.
        </div>
    </div>

    <div class="faq-item">
        <div class="faq-question">❓ ۲. اگر متنم خیلی طولانی باشد سیستم خطا می‌دهد؟</div>
        <div class="faq-answer">
            خیر! سامانه به تنظیم هوشمند کانتکست (Smart Context Clamping) و بافر ۲۵۶ هزار توکنی مجهز است. اگر پرامپت شما بسیار بلند باشد، سیستم خودش پارامترها را تنظیم می‌کند تا بدون قطعی یا کرش، پاسخ کامل دریافت شود.
        </div>
    </div>

    <div class="faq-item">
        <div class="faq-question">❓ ۳. سیستم چطور سرعت پاسخ‌دهی را چند برابر می‌کند؟</div>
        <div class="faq-answer">
            این گیت‌وی به سامانه <strong>کش چند لایه و کش معنایی (Semantic Cache)</strong> مجهز است. اگر شما یا همکارتان سؤالی بپرسید که قبلاً پاسخی برای آن تولید شده یا مشابه آن وجود داشته باشد، پاسخ در کسری از ثانیه و بدون مصرف مجدد منابع GPU ظاهر می‌شود.
        </div>
    </div>

    <div class="faq-item">
        <div class="faq-question">❓ ۴. کلید API خود را گم کرده‌ام؛ چه کنم؟</div>
        <div class="faq-answer">
            کلیدهای API برای حفظ امنیت پس از تولید به صورت رمزنگاری‌شده نگهداری می‌شوند. در صورت فراموشی، به ادمین سیستم اطلاع دهید تا کلید قبلی را غیرفعال کرده و یک کلید جدید اختصاصی برای شما صادر نماید.
        </div>
    </div>

    <!-- Footer -->
    <div class="footer">
        🌟 موفق باشید! سامانه پردازش هوش مصنوعی با افتخار در خدمت پیشبرد امور شماست. 🚀
    </div>

</body>
</html>
"""
    return html_content

def main():
    print("Converting USER_GUIDE.md to styled HTML...")
    html_code = build_html()
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_code)
    print(f"Generated HTML at: {HTML_PATH}")

    # Look for Chrome or Edge
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    browser_bin = None
    for c in candidates:
        if os.path.exists(c):
            browser_bin = c
            break

    if not browser_bin:
        print("Error: Neither Chrome nor Edge executable was found.")
        sys.exit(1)

    print(f"Using browser: {browser_bin}")
    print("Compiling HTML to PDF via headless browser...")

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
        print(f"SUCCESS: PDF successfully generated at: {PDF_PATH} ({size_kb:.1f} KB)")
    else:
        print(f"Error generating PDF: {result.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    main()
