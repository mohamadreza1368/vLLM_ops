import ctypes
import ctypes.util
import glob
import json
import logging
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_gpu_temp_cache: Dict[str, Any] = {
    "data": None,
    "timestamp": 0.0,
}

_pynvml_initialized = False
_nvml_initialized = False
_cached_nvml_lib: Optional[ctypes.CDLL] = None
_cached_nvml_fns: Dict[str, Any] = {}


def _query_pynvml() -> Optional[List[Dict[str, Any]]]:
    """
    Query GPU metrics using official pynvml (nvidia-ml-py).
    Self-healing: automatically handles initialization, session recovery, and clean shutdown on error.
    """
    global _pynvml_initialized
    try:
        import pynvml

        if not _pynvml_initialized:
            try:
                pynvml.nvmlInit()
                _pynvml_initialized = True
            except Exception as init_exc:
                err_str = str(init_exc).lower()
                # NVML_ERROR_ALREADY_INITIALIZED is error code 5
                if "already initialized" in err_str or getattr(init_exc, "value", None) == 5:
                    _pynvml_initialized = True
                else:
                    _pynvml_initialized = False
                    return None

        count = pynvml.nvmlDeviceGetCount()
        if count <= 0:
            return None

        gpus: List[Dict[str, Any]] = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            gpus.append({
                "index": i,
                "name": str(name).strip(),
                "temperature": int(temp),
            })
        return gpus if gpus else None
    except Exception as exc:
        logger.debug(f"pynvml query error: {exc}")
        # Reset initialization state so next cycle attempts fresh nvmlInit
        _pynvml_initialized = False
        try:
            import pynvml
            pynvml.nvmlShutdown()
        except Exception:
            pass
        return None


def _get_or_load_nvml_lib() -> Optional[ctypes.CDLL]:
    """Load NVML shared library once and cache handle to prevent glibc dlopen TLS slot exhaustion."""
    global _cached_nvml_lib, _cached_nvml_fns
    if _cached_nvml_lib is not None:
        return _cached_nvml_lib

    lib_candidates = [
        "libnvidia-ml.so.1",
        "libnvidia-ml.so",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so",
        "/usr/lib/x86_64-linux-gnu/nvidia/current/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so",
        "/usr/lib/libnvidia-ml.so.1",
        "/usr/lib/libnvidia-ml.so",
        "/usr/local/nvidia/lib64/libnvidia-ml.so.1",
        "/usr/local/nvidia/lib/libnvidia-ml.so.1",
        "/usr/local/cuda/lib64/stubs/libnvidia-ml.so",
        "/usr/lib/wsl/lib/libnvidia-ml.so.1",
        "nvml.dll",
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
    ]

    for name in ("nvidia-ml", "nvml"):
        try:
            found = ctypes.util.find_library(name)
            if found and found not in lib_candidates:
                lib_candidates.insert(0, found)
        except Exception:
            pass

    for lib_path in lib_candidates:
        try:
            lib = ctypes.CDLL(lib_path)
            if lib:
                _cached_nvml_lib = lib
                _cached_nvml_fns.clear()
                return _cached_nvml_lib
        except Exception:
            continue

    return None


def _query_nvml() -> Optional[List[Dict[str, Any]]]:
    """
    Directly query NVIDIA NVML (libnvidia-ml.so.1 / nvml.dll) using ctypes.
    Uses cached library handle and auto-reinitializes on driver session reset.
    """
    global _nvml_initialized, _cached_nvml_lib, _cached_nvml_fns

    nvml = _get_or_load_nvml_lib()
    if not nvml:
        return None

    try:
        if "init_fn" not in _cached_nvml_fns:
            init_fn = getattr(nvml, "nvmlInit_v2", getattr(nvml, "nvmlInit", None))
            if not init_fn:
                return None
            init_fn.restype = ctypes.c_int
            init_fn.argtypes = []
            _cached_nvml_fns["init_fn"] = init_fn
        else:
            init_fn = _cached_nvml_fns["init_fn"]

        if not _nvml_initialized:
            ret = init_fn()
            # 0 = NVML_SUCCESS, 5 = NVML_ERROR_ALREADY_INITIALIZED
            if ret == 0 or ret == 5:
                _nvml_initialized = True
            else:
                logger.debug(f"nvmlInit failed with return code {ret}")
                _nvml_initialized = False
                return None

        if "get_count" not in _cached_nvml_fns:
            get_count = getattr(nvml, "nvmlDeviceGetCount_v2", getattr(nvml, "nvmlDeviceGetCount", None))
            if not get_count:
                return None
            get_count.restype = ctypes.c_int
            get_count.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            _cached_nvml_fns["get_count"] = get_count
        else:
            get_count = _cached_nvml_fns["get_count"]

        device_count = ctypes.c_uint()
        ret_count = get_count(ctypes.byref(device_count))
        if ret_count != 0:
            # If failed, NVML session might have reset; force re-init next cycle
            _nvml_initialized = False
            return None

        if "get_handle" not in _cached_nvml_fns:
            get_handle = getattr(
                nvml, "nvmlDeviceGetHandleByIndex_v2", getattr(nvml, "nvmlDeviceGetHandleByIndex", None)
            )
            get_temp = getattr(nvml, "nvmlDeviceGetTemperature", None)
            get_name = getattr(nvml, "nvmlDeviceGetName", None)

            if not get_handle or not get_temp:
                return None

            get_handle.restype = ctypes.c_int
            get_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]

            get_temp.restype = ctypes.c_int
            get_temp.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]

            if get_name:
                get_name.restype = ctypes.c_int
                get_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]

            _cached_nvml_fns["get_handle"] = get_handle
            _cached_nvml_fns["get_temp"] = get_temp
            _cached_nvml_fns["get_name"] = get_name
        else:
            get_handle = _cached_nvml_fns["get_handle"]
            get_temp = _cached_nvml_fns["get_temp"]
            get_name = _cached_nvml_fns.get("get_name")

        gpus: List[Dict[str, Any]] = []
        for i in range(device_count.value):
            handle = ctypes.c_void_p()
            if get_handle(ctypes.c_uint(i), ctypes.byref(handle)) == 0 and handle.value:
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
            else:
                # If handle retrieval failed, mark session for re-initialization
                _nvml_initialized = False

        return gpus if gpus else None
    except Exception as exc:
        logger.debug(f"Exception during NVML ctypes query: {exc}")
        _nvml_initialized = False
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
        "/usr/lib/wsl/lib/nvidia-smi",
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
    except Exception as exc:
        logger.debug(f"nvidia-smi execution error: {exc}")
    return None


def _query_sysfs() -> Optional[List[Dict[str, Any]]]:
    """Fallback: read GPU temperature from /sys/class/hwmon if available."""
    try:
        for name_path in glob.glob("/sys/class/hwmon/hwmon*/name"):
            try:
                with open(name_path, "r", encoding="utf-8") as f:
                    dev_name = f.read().strip()
                if "nvidia" in dev_name.lower() or "nouveau" in dev_name.lower():
                    dir_path = os.path.dirname(name_path)
                    temp_path = os.path.join(dir_path, "temp1_input")
                    if os.path.exists(temp_path):
                        with open(temp_path, "r", encoding="utf-8") as tf:
                            val = int(tf.read().strip())
                            temp_c = val // 1000 if val > 1000 else val
                            return [{"index": 0, "name": dev_name, "temperature": temp_c}]
            except Exception:
                continue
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
      1. pynvml (nvidia-ml-py) if installed
      2. Direct NVML (libnvidia-ml.so.1 via ctypes)
      3. nvidia-smi CLI execution
      4. Linux sysfs / hwmon
      5. Shared JSON file cache

    Categorizes temperature into 3 tiers:
      - Under 60°C: Normal (Green: #3fb950)
      - 60°C to 80°C: Warning/Warm (Yellow: #d29922)
      - Over 80°C: Critical/Hot (Red: #f85149)

    Caches results for 3 seconds to avoid spawning unnecessary processes.
    """
    now = time.time()
    if _gpu_temp_cache["data"] is not None and (now - _gpu_temp_cache["timestamp"]) < 3.0:
        return _gpu_temp_cache["data"]

    # 1. Try pynvml (if installed)
    gpus = _query_pynvml()

    # 2. Try Direct NVML (fastest & works directly in Docker with runtime: nvidia)
    if not gpus:
        gpus = _query_nvml()

    # 3. Fallback to nvidia-smi executable
    if not gpus:
        gpus = _query_nvidia_smi()

    # 4. Fallback to sysfs hwmon
    if not gpus:
        gpus = _query_sysfs()

    # 5. Fallback to shared file cache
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
            label = "Normal"
            label_en = "Normal"
        elif max_temp <= 80:
            status = "warning"
            color = "#d29922"
            bg_color = "rgba(210, 153, 34, 0.15)"
            label = "Warning / Warm"
            label_en = "Warning"
        else:
            status = "critical"
            color = "#f85149"
            bg_color = "rgba(248, 81, 73, 0.15)"
            label = "Critical / Hot"
            label_en = "Critical"
    else:
        status = "unknown"
        color = "#8b949e"
        bg_color = "rgba(139, 148, 158, 0.15)"
        label = "Unavailable"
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
