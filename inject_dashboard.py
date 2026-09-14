import os

file_path = 'app/templates/user_dashboard.html'
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

injection_html = """
    <div id="chartsContainer" style="display: none; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-top: 20px;">
        <div class="json-box" style="display: flex; flex-direction: column; align-items: center;">
            <h3 style="color: white; margin-bottom: 15px;">مصرف کل (پرامپت / پاسخ)</h3>
            <div id="pieTotal" style="width: 150px; height: 150px; border-radius: 50%; background: #21262d; margin-bottom: 15px;"></div>
            <div id="pieTotalLegend" style="font-size: 12px; width: 100%;"></div>
        </div>
        <div class="json-box" style="display: flex; flex-direction: column; align-items: center;">
            <h3 style="color: white; margin-bottom: 15px;">تفکیک بر اساس مدل (JSON)</h3>
            <div id="pieModel" style="width: 150px; height: 150px; border-radius: 50%; background: #21262d; margin-bottom: 15px;"></div>
            <div id="pieModelLegend" style="font-size: 12px; width: 100%; max-height: 100px; overflow-y: auto;"></div>
        </div>
    </div>
"""

injection_js = """
            // Render pie charts if data is present
            if (data.usage && data.usage.total_tokens > 0) {
                document.getElementById('chartsContainer').style.display = 'grid';
                
                // Chart 1: Total Tokens (Prompt vs Completion)
                let promptTokens = data.usage.prompt_tokens || 0;
                let compTokens = data.usage.completion_tokens || 0;
                let total = promptTokens + compTokens;
                if (total > 0) {
                    let promptPct = (promptTokens / total) * 100;
                    document.getElementById('pieTotal').style.background = `conic-gradient(#58a6ff 0% ${promptPct}%, #3fb950 ${promptPct}% 100%)`;
                    document.getElementById('pieTotalLegend').innerHTML = `
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#58a6ff">پرامپت:</span> <span>${promptTokens.toLocaleString()} (${promptPct.toFixed(1)}%)</span></div>
                        <div style="display:flex; justify-content:space-between;"><span style="color:#3fb950">پاسخ:</span> <span>${compTokens.toLocaleString()} (${(100 - promptPct).toFixed(1)}%)</span></div>
                    `;
                }
                
                // Chart 2: Model Distribution
                if (data.model_stats && data.model_stats.length > 0) {
                    let mTotal = data.model_stats.reduce((acc, m) => acc + m.tokens, 0);
                    if (mTotal > 0) {
                        let gradient = "";
                        let currentPct = 0;
                        let legendHtml = "";
                        const colors = ['#d29922', '#8957e5', '#ff7b72', '#2ea043', '#1f6feb', '#58a6ff', '#3fb950', '#f2cc60'];
                        
                        data.model_stats.forEach((m, i) => {
                            if (m.tokens > 0) {
                                let pct = (m.tokens / mTotal) * 100;
                                let nextPct = currentPct + pct;
                                let color = colors[i % colors.length];
                                gradient += `${color} ${currentPct}% ${nextPct}%, `;
                                legendHtml += `<div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:${color}">${m.model_name}:</span> <span>${m.tokens.toLocaleString()} (${pct.toFixed(1)}%)</span></div>`;
                                currentPct = nextPct;
                            }
                        });
                        gradient = gradient.slice(0, -2); // remove last comma
                        document.getElementById('pieModel').style.background = `conic-gradient(${gradient})`;
                        document.getElementById('pieModelLegend').innerHTML = legendHtml;
                    }
                }
            } else {
                document.getElementById('chartsContainer').style.display = 'none';
            }
"""

if 'id="chartsContainer"' not in text:
    text = text.replace('</div>\n\n<script>', injection_html + '</div>\n\n<script>')
    text = text.replace('jsonOutput.textContent = JSON.stringify(data, null, 2);', 'jsonOutput.textContent = JSON.stringify(data, null, 2);\n' + injection_js)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print("Injected UI charts successfully")
else:
    print("Already injected")

