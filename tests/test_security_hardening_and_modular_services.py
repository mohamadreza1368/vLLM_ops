import unittest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.config import settings
from app.core.formatters import format_compact
from app.core.json_utils import deep_parse_json
from app.core.security import get_client_ip, validate_production_security
from app.main import app
from app.services.context_guard import try_adjust_max_tokens_for_context_overflow
from app.services.message_normalizer import clean_system_reminders, normalize_message
from app.services.metrics_parser import parse_prometheus_metrics
from app.services.tag_filter import StreamTagFilter


class TestSecurityHardeningAndModularServices(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_security_headers_present(self):
        """Verify that SecurityHeadersMiddleware attaches hardening headers to responses."""
        resp = self.client.get("/health/live")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(resp.headers.get("x-frame-options"), "SAMEORIGIN")
        self.assertIn("strict-origin", resp.headers.get("referrer-policy", ""))
        self.assertIn("1; mode=block", resp.headers.get("x-xss-protection", ""))

    def test_cors_headers_support(self):
        """Verify that CORS middleware processes requests from external web frontends."""
        resp = self.client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        self.assertIn(resp.status_code, (200, 204))
        self.assertIn("access-control-allow-origin", resp.headers)

    def test_get_client_ip_spoofing_defense(self):
        """Verify that untrusted direct client cannot spoof X-Forwarded-For."""
        # Untrusted public IP
        untrusted_req = MagicMock()
        untrusted_req.client.host = "203.0.113.50"
        untrusted_req.headers = {"x-forwarded-for": "10.0.0.1"}
        # Must return the real client socket IP, ignoring spoofed header
        self.assertEqual(get_client_ip(untrusted_req), "203.0.113.50")

        # Trusted loopback proxy (e.g. local Nginx / docker)
        trusted_req = MagicMock()
        trusted_req.client.host = "127.0.0.1"
        trusted_req.headers = {"x-forwarded-for": "198.51.100.25, 127.0.0.1"}
        self.assertEqual(get_client_ip(trusted_req), "198.51.100.25")

    def test_validate_production_security(self):
        """Verify that default session secret and weak passwords trigger warnings."""
        dummy_settings = MagicMock()
        dummy_settings.session_secret = "convertor-vllm-super-secret-key-production-change-me"
        dummy_settings.admin_password = "admin123456"

        warnings = validate_production_security(dummy_settings)
        self.assertTrue(any("SESSION_SECRET" in w for w in warnings))
        self.assertTrue(any("ADMIN_PASSWORD" in w for w in warnings))

        # Secure settings should yield no warnings
        secure_settings = MagicMock()
        secure_settings.session_secret = "a" * 64
        secure_settings.admin_password = "SuperStrongPassword!#992"
        self.assertEqual(len(validate_production_security(secure_settings)), 0)

    def test_modular_tag_filter(self):
        """Verify StreamTagFilter isolated processing."""
        f = StreamTagFilter()
        out = f.process("Hello <system-reminder>secret</system-reminder>world")
        out += f.flush()
        self.assertEqual(out, "Hello world")

    def test_modular_message_normalizer(self):
        """Verify message_normalizer cleans reminders and flattens multi-part text."""
        cleaned = clean_system_reminders("<system-reminder>tokens left</system-reminder>result")
        self.assertEqual(cleaned, "result")

        msg = {
            "role": "user",
            "content": [{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}],
            "name": None,
        }
        normalized = normalize_message(msg)
        self.assertEqual(normalized["content"], "part1\npart2")
        self.assertNotIn("name", normalized)

    def test_modular_context_guard(self):
        """Verify context_guard calculates remaining output tokens accurately."""
        err_msg = "maximum context length is 4096 tokens, requested 2000 output tokens, prompt contains at least 3000 input tokens"
        payload = {"max_tokens": 2000}
        adjusted = try_adjust_max_tokens_for_context_overflow(err_msg, payload)
        # 4096 - 3000 - 4 = 1092
        self.assertEqual(adjusted, 1092)

    def test_modular_metrics_parser(self):
        """Verify metrics_parser parses Prometheus outputs."""
        sample_metrics = """
        # HELP vllm:gpu_cache_usage_factor GPU KV-cache usage
        vllm:gpu_cache_usage_factor 0.45
        vllm:prefix_cache_hit_rate 0.885
        vllm:num_requests_running 3
        """
        parsed = parse_prometheus_metrics(sample_metrics)
        self.assertEqual(parsed["gpu_cache_usage_percent"], 45.0)
        self.assertEqual(parsed["prefix_cache_hit_rate"], 88.5)
        self.assertEqual(parsed["num_requests_running"], 3)

    def test_modular_json_utils(self):
        """Verify deep_parse_json unwraps recursively escaped JSON structures."""
        escaped = '{"key": "{\\"inner\\": [1, 2, 3]}"}'
        parsed = deep_parse_json(escaped)
        self.assertEqual(parsed, {"key": {"inner": [1, 2, 3]}})

    def test_modular_formatters(self):
        """Verify format_compact formats metrics correctly."""
        self.assertEqual(format_compact(500), "500")
        self.assertEqual(format_compact(1500), "1.5K")
        self.assertEqual(format_compact(2500000), "2.5M")
        self.assertEqual(format_compact(1200000000), "1.2B")
