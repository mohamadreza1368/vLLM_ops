from unittest.mock import patch, MagicMock
from app.api.admin.keys import format_compact
from app.services.gpu_service import get_gpu_temperature, _gpu_temp_cache


def test_format_compact():
    assert format_compact(0) == "0"
    assert format_compact(450) == "450"
    assert format_compact(999) == "999"
    assert format_compact(1000) == "1K"
    assert format_compact(1500) == "1.5K"
    assert format_compact(15400) == "15.4K"
    assert format_compact(120000) == "120K"
    assert format_compact(1000000) == "1M"
    assert format_compact(2500000) == "2.5M"
    assert format_compact(45000000) == "45M"
    assert format_compact(1000000000) == "1B"
    assert format_compact(2000000000) == "2B"
    assert format_compact(2150000000) == "2.15B"
    assert format_compact(None) == "0"


def test_gpu_temperature_fallback():
    _gpu_temp_cache["data"] = None
    _gpu_temp_cache["timestamp"] = 0.0

    with patch("app.services.gpu_service._query_pynvml", return_value=None):
        with patch("app.services.gpu_service._query_nvml", return_value=None):
            with patch("app.services.gpu_service._find_nvidia_smi", return_value=None):
                with patch("app.services.gpu_service._query_sysfs", return_value=None):
                    with patch("app.services.gpu_service._query_file_cache", return_value=None):
                        res = get_gpu_temperature()
                        assert res["temperature"] is None
                        assert res["status"] == "unknown"
                        assert res["available"] is False
                        assert res["color"] == "#8b949e"


def test_gpu_temperature_nvml():
    _gpu_temp_cache["data"] = None
    _gpu_temp_cache["timestamp"] = 0.0

    mock_gpus = [{"index": 0, "name": "NVIDIA RTX 4090", "temperature": 52}]
    with patch("app.services.gpu_service._query_pynvml", return_value=None):
        with patch("app.services.gpu_service._query_nvml", return_value=mock_gpus):
            res = get_gpu_temperature()
            assert res["temperature"] == 52
            assert res["status"] == "normal"
            assert res["color"] == "#3fb950"
            assert res["available"] is True


def test_gpu_temperature_tiers():
    tiers = [
        (45, "normal", "#3fb950"),
        (59, "normal", "#3fb950"),
        (60, "warning", "#d29922"),
        (75, "warning", "#d29922"),
        (80, "warning", "#d29922"),
        (81, "critical", "#f85149"),
        (92, "critical", "#f85149"),
    ]

    for temp, expected_status, expected_color in tiers:
        _gpu_temp_cache["data"] = None
        _gpu_temp_cache["timestamp"] = 0.0

        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = f"0, NVIDIA RTX 4090, {temp}\n"

        with patch("app.services.gpu_service._query_pynvml", return_value=None):
            with patch("app.services.gpu_service._query_nvml", return_value=None):
                with patch("app.services.gpu_service._find_nvidia_smi", return_value="/usr/bin/nvidia-smi"):
                    with patch("subprocess.run", return_value=mock_proc):
                        res = get_gpu_temperature()
                        assert res["temperature"] == temp
                        assert res["status"] == expected_status
                        assert res["color"] == expected_color
                        assert res["available"] is True
