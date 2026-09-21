import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

_gpu_temp_cache: Dict[str, Any] = {
    "data": None,
    "timestamp": 0.0,
}


def _find_nvidia_smi() -> Optional[str]:
    """Locate nvidia-smi executable across standard Linux and Windows paths."""
    found = shutil.which("nvidia-smi")
    if found:
        return found

    candidates = [
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
        "/usr/local/cuda/bin/nvidia-smi",
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def get_gpu_temperature() -> Dict[str, Any]:
    """
    Fetch live GPU temperature in Celsius.
    Categorizes temperature into 3 tiers:
      - Under 60°C: Normal (Green: #3fb950)
      - 60°C to 80°C: Warning/Warm (Yellow: #d29922)
      - Over 80°C: Critical/Hot (Red: #f85149)

    Caches results for 3 seconds to avoid spawning unnecessary processes.
    """
    now = time.time()
    if _gpu_temp_cache["data"] is not None and (now - _gpu_temp_cache["timestamp"]) < 3.0:
        return _gpu_temp_cache["data"]

    smi_path = _find_nvidia_smi()
    gpus: List[Dict[str, Any]] = []
    max_temp: Optional[int] = None

    if smi_path:
        try:
            cmd = [
                smi_path,
                "--query-gpu=index,name,temperature.gpu",
                "--format=csv,noheader,nounits",
            ]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                lines = result.stdout.strip().splitlines()
                for line in lines:
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        try:
                            idx = int(parts[0])
                            name = parts[1]
                            temp_val = int(parts[2])
                            gpus.append({"index": idx, "name": name, "temperature": temp_val})
                            if max_temp is None or temp_val > max_temp:
                                max_temp = temp_val
                        except ValueError:
                            continue
        except Exception:
            pass

    # Determine status and color based on exact user specification
    if max_temp is not None:
        if max_temp < 60:
            status = "normal"
            color = "#3fb950"
            bg_color = "rgba(63, 185, 80, 0.15)"
            label = "عادی"
            label_en = "Normal"
        elif max_temp <= 80:
            status = "warning"
            color = "#d29922"
            bg_color = "rgba(210, 153, 34, 0.15)"
            label = "هشدار / گرم"
            label_en = "Warning"
        else:
            status = "critical"
            color = "#f85149"
            bg_color = "rgba(248, 81, 73, 0.15)"
            label = "بحرانی / داغ"
            label_en = "Critical"
    else:
        status = "unknown"
        color = "#8b949e"
        bg_color = "rgba(139, 148, 158, 0.15)"
        label = "در دسترس نیست"
        label_en = "N/A"

    data = {
        "temperature": max_temp,
        "status": status,
        "color": color,
        "bg_color": bg_color,
        "label": label,
        "label_en": label_en,
        "gpus": gpus,
        "available": max_temp is not None,
    }

    _gpu_temp_cache["data"] = data
    _gpu_temp_cache["timestamp"] = now
    return data
