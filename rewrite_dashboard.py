import os

file_path = 'app/templates/user_dashboard.html'
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

# First, remove the old injection logic from the JS and HTML if present
if '<div id="chartsContainer"' in text:
    start_html = text.find('<div id="chartsContainer"')
    end_html = text.find('</div>\n</div>\n\n<script>') + 6
    if end_html > 6:
        text = text[:start_html] + text[end_html:]

if '// Render pie charts if data is present' in text:
    start_js = text.find('// Render pie charts if data is present')
    end_js = text.find('// Show refresh badge briefly')
    if end_js > -1:
        text = text[:start_js] + text[end_js:]

# Define new HTML injection (before the JSON output)
new_html = """
    <div id="chartsContainer" style="display: none; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-top: 20px; margin-bottom: 30px;">
        <div class="json-box" style="display: flex; flex-direction: column; align-items: center;">
            <h3 style="color: white; margin-bottom: 15px;">مصرف کل</h3>
            <div id="pieTotalUsage" style="width: 150px; height: 150px; border-radius: 50%; background: #21262d; margin-bottom: 15px;"></div>
            <div id="pieTotalUsageLegend" style="font-size: 13px; width: 100%;"></div>
        </div>
        <div class="json-box" style="display: flex; flex-direction: column; align-items: center;">
            <h3 style="color: white; margin-bottom: 15px;">مصرف روزانه</h3>
            <div id="pieDailyUsage" style="width: 150px; height: 150px; border-radius: 50%; background: #21262d; margin-bottom: 15px;"></div>
            <div id="pieDailyUsageLegend" style="font-size: 13px; width: 100%;"></div>
        </div>
    </div>
"""

# Insert new HTML right before the "خروجی مصرف لحظه‌ای" section
target_html = '<div style="display: flex; justify-content: space-between; align-items: center; margin-top: 10px;">'
text = text.replace(target_html, new_html + '\n    ' + target_html)

new_js = """
            // Render new Usage Pie Charts
            if (data.limits) {
                document.getElementById('chartsContainer').style.display = 'grid';
                
                // Chart 1: Total Usage
                let tUsed = data.limits.total_tokens_used || 0;
                let tLimit = data.limits.total_tokens_limit || 0;
                if (tLimit > 0) {
                    let pct = Math.min((tUsed / tLimit) * 100, 100);
                    document.getElementById('pieTotalUsage').style.background = `conic-gradient(#ff7b72 0% ${pct}%, #2ea043 ${pct}% 100%)`;
                    document.getElementById('pieTotalUsageLegend').innerHTML = `
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#ff7b72">مصرف شده:</span> <span class="font-mono">${tUsed.toLocaleString()} (${pct.toFixed(1)}%)</span></div>
                        <div style="display:flex; justify-content:space-between;"><span style="color:#2ea043">سقف مجاز:</span> <span class="font-mono">${tLimit.toLocaleString()}</span></div>
                    `;
                } else {
                    document.getElementById('pieTotalUsage').style.background = `conic-gradient(#58a6ff 0% 100%)`;
                    document.getElementById('pieTotalUsageLegend').innerHTML = `
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#58a6ff">مصرف شده:</span> <span class="font-mono">${tUsed.toLocaleString()}</span></div>
                        <div style="display:flex; justify-content:space-between;"><span style="color:#8b949e">سقف مجاز:</span> <span>نامحدود</span></div>
                    `;
                }
                
                // Chart 2: Daily Usage
                let dUsed = data.limits.daily_tokens_used || 0;
                let dLimit = data.limits.daily_tokens_limit || 0;
                if (dLimit > 0) {
                    let pct = Math.min((dUsed / dLimit) * 100, 100);
                    document.getElementById('pieDailyUsage').style.background = `conic-gradient(#d29922 0% ${pct}%, #3fb950 ${pct}% 100%)`;
                    document.getElementById('pieDailyUsageLegend').innerHTML = `
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#d29922">مصرف شده (امروز):</span> <span class="font-mono">${dUsed.toLocaleString()} (${pct.toFixed(1)}%)</span></div>
                        <div style="display:flex; justify-content:space-between;"><span style="color:#3fb950">سقف مجاز روزانه:</span> <span class="font-mono">${dLimit.toLocaleString()}</span></div>
                    `;
                } else {
                    document.getElementById('pieDailyUsage').style.background = `conic-gradient(#1f6feb 0% 100%)`;
                    document.getElementById('pieDailyUsageLegend').innerHTML = `
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#1f6feb">مصرف شده (امروز):</span> <span class="font-mono">${dUsed.toLocaleString()}</span></div>
                        <div style="display:flex; justify-content:space-between;"><span style="color:#8b949e">سقف مجاز روزانه:</span> <span>نامحدود</span></div>
                    `;
                }
            } else {
                document.getElementById('chartsContainer').style.display = 'none';
            }
"""

target_js = 'jsonOutput.textContent = JSON.stringify(data, null, 2);'
text = text.replace(target_js, target_js + '\n' + new_js)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(text)
print("Updated user_dashboard.html")

