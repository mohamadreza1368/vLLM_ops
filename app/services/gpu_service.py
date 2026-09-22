import ctypes
import json
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

_gpu_temp_cache: Dict[str, Any] = {
    "data": None,
    "timestamp": 0.0,
}


def _query_nvml() -> Optional[List[Dict[str, Any]]]:
    """
    Directly query NVIDIA NVML (libnvidia-ml.so.1 / nvml.dll) using ctypes.
    This works inside Docker containers when NVIDIA_DRIVER_CAPABILITIES=utility is set,
    even if the nvidia-smi CLI binary is not present in PATH.
    """
    lib_candidates = [
        "libnvidia-ml.so.1",
        "libnvidia-ml.so",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so",
        "/usr/local/nvidia/lib64/libnvidia-ml.so.1",
        "/usr/local/cuda/lib64/stubs/libnvidia-ml.so",
        "nvml.dll",
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
    ]

    nvml = None
    for lib_path in lib_candidates:
        try:
            nvml = ctypes.CDLL(lib_path)
            if nvml:
                break
        except Exception:
            continue

    if not nvml:
        return None

    try:
        init_fn = getattr(nvml, "nvmlInit_v2", getattr(nvml, "nvmlInit", None))
        if not init_fn or init_fn() != 0:
            return None

        device_count = ctypes.c_uint()
        get_count = getattr(nvml, "nvmlDeviceGetCount_v2", getattr(nvml, "nvmlDeviceGetCount", None))
        if not get_count or get_count(ctypes.byref(device_count)) != 0:
            if hasattr(nvml, "nvmlShutdown"):
                nvml.nvmlShutdown()
            return None

        gpus: List[Dict[str, Any]] = []
        get_handle = getattr(
            nvml, "nvmlDeviceGetHandleByIndex_v2", getattr(nvml, "nvmlDeviceGetHandleByIndex", None)
        )
        get_temp = getattr(nvml, "nvmlDeviceGetTemperature", None)
        get_name = getattr(nvml, "nvmlDeviceGetName", None)

        if not get_handle or not get_temp:
            if hasattr(nvml, "nvmlShutdown"):
                nvml.nvmlShutdown()
            return None

        for i in range(device_count.value):
            handle = ctypes.c_void_p()
            if get_handle(ctypes.c_uint(i), ctypes.byref(handle)) == 0:
                name = f"GPU {i}"
                if get_name:
                    buf = ctypes.create_string_buffer(96)
                    if get_name(handle, buf, ctypes.c_uint(96)) == 0:
                        decoded = buf.value.decode("utf-8", errors="ignore").strip()
                        if decoded:
                            name = decoded

                temp = ctypes.c_uint()
                # 0 = NVML_TEMPERATURE_GPU
                if get_temp(handle, ctypes.c_uint(0), ctypes.byref(temp)) == 0:
                    gpus.append({
                        "index": i,
                        "name": name,
                        "temperature": int(temp.value),
                    })

        if hasattr(nvml, "nvmlShutdown"):
            nvml.nvmlShutdown()

        return gpus if gpus else None
    except Exception:
        return None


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


def _query_nvidia_smi() -> Optional[List[Dict[str, Any]]]:
    """Execute nvidia-smi command-line tool if present."""
    smi_path = _find_nvidia_smi()
    if not smi_path:
        return None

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
            gpus: List[Dict[str, Any]] = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    try:
                        idx = int(parts[0])
                        name = parts[1]
                        temp_val = int(parts[2])
                        gpus.append({"index": idx, "name": name, "temperature": temp_val})
                    except ValueError:
                        continue
            return gpus if gpus else None
    except Exception:
        pass
    return None


def _query_file_cache() -> Optional[List[Dict[str, Any]]]:
    """Check if an external monitoring agent or sidecar wrote GPU metrics to a shared file."""
    paths = [
        "/app/data/gpu_temp.json",
        "/tmp/gpu_temp.json",
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
                    elif isinstance(data, dict) and "temperature" in data:
                        return [{
                            "index": data.get("index", 0),
                            "name": data.get("name", "GPU 0"),
                            "temperature": int(data["temperature"]),
                        }]
            except Exception:
                continue
    return None


def get_gpu_temperature() -> Dict[str, Any]:
    """
    Fetch live GPU temperature in Celsius using multiple discovery strategies:
      1. Direct NVML (libnvidia-ml.so.1 via ctypes)
      2. nvidia-smi CLI execution
      3. Shared JSON file cache

    Categorizes temperature into 3 tiers:
      - Under 60°C: Normal (Green: #3fb950)
      - 60°C to 80°C: Warning/Warm (Yellow: #d29922)
      - Over 80°C: Critical/Hot (Red: #f85149)

    Caches results for 3 seconds to avoid spawning unnecessary processes.
    """
    now = time.time()
    if _gpu_temp_cache["data"] is not None and (now - _gpu_temp_cache["timestamp"]) < 3.0:
        return _gpu_temp_cache["data"]

    # 1. Try Direct NVML (fastest & works directly in Docker with GPU capabilities)
    gpus = _query_nvml()

    # 2. Fallback to nvidia-smi executable
    if not gpus:
        gpus = _query_nvidia_smi()

    # 3. Fallback to shared file cache
    if not gpus:
        gpus = _query_file_cache()

    max_temp: Optional[int] = None
    if gpus:
        temps = [g["temperature"] for g in gpus if "temperature" in g and g["temperature"] is not None]
        if temps:
            max_temp = max(temps)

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
        "gpus": gpus or [],
        "available": max_temp is not None,
    }

    _gpu_temp_cache["data"] = data
    _gpu_temp_cache["timestamp"] = now
    return data
