import os
import re
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.core.security import _login_failures, reset_failed_login
from app.db.migrations import init_db
from app.db.repositories.admin_users import AdminUserRepository
from app.main import create_app


class TestTemperatureEndpoint(unittest.TestCase):
    def setUp(self):
        _login_failures.clear()
        reset_failed_login("testclient")
        reset_failed_login("127.0.0.1")

        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = self.temp_file.name
        init_db(self.db_path)

        self.env_patch = patch.dict(os.environ, {"DATABASE_PATH": self.db_path})
        self.env_patch.start()
        self.app = create_app()
        self.client = TestClient(self.app)

    def tearDown(self):
        _login_failures.clear()
        self.env_patch.stop()
        try:
            os.remove(self.db_path)
        except OSError:
            pass

    def _login_temperature(self, username: str, password: str):
        reset_failed_login("testclient")
        reset_failed_login("127.0.0.1")

        client = TestClient(self.app)
        res_get = client.get("/temperature/login")
        self.assertEqual(res_get.status_code, 200)

        m = re.search(r'name="csrf_token"\s+value="([^"]+)"', res_get.text)
        token = m.group(1) if m else ""

        res_post = client.post(
            "/temperature/login",
            data={"username": username, "password": password, "csrf_token": token},
            follow_redirects=False,
        )
        return client, res_post

    def test_unauthenticated_access_redirects_to_login(self):
        """Unauthenticated requests to /temperature and its live API must redirect to /temperature/login."""
        res = self.client.get("/temperature", follow_redirects=False)
        self.assertEqual(res.status_code, 303)
        self.assertIn("/temperature/login", res.headers.get("location", ""))

        res_api = self.client.get("/temperature/api/live", follow_redirects=False)
        self.assertEqual(res_api.status_code, 303)
        self.assertIn("/temperature/login", res_api.headers.get("location", ""))

    def test_network_user_creation_and_temperature_login(self):
        """Super Admin can create a network monitor user who logs in and views the gauge page."""
        # 1. Create a network monitor user
        user = AdminUserRepository.create("noc_admin", "SecureNoc123", role="network", db_path=self.db_path)
        self.assertEqual(user["role"], "network")

        # 2. Login via /temperature/login
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            client, login_res = self._login_temperature("noc_admin", "SecureNoc123")
            self.assertEqual(login_res.status_code, 303)
            self.assertEqual(login_res.headers.get("location"), "/temperature")

            # 3. Access /temperature
            page_res = client.get("/temperature")
            self.assertEqual(page_res.status_code, 200)
            page_html = page_res.text

            # Verify gauge elements exist
            self.assertIn("GPU Core Temperature", page_html)
            self.assertIn("gaugeArcFill", page_html)
            self.assertIn("noc_admin", page_html)

            # Strict Isolation: verify zero administrative data leaked
            self.assertNotIn("API Key Management", page_html)
            self.assertNotIn("Model Catalog", page_html)
            self.assertNotIn("Rate Limit", page_html)
            self.assertNotIn("Clear Cache", page_html)
            self.assertNotIn("Manage Admins", page_html)

    def test_temperature_api_live_isolated_payload(self):
        """The /temperature/api/live endpoint returns ONLY GPU temperature and device status."""
        AdminUserRepository.create("noc_operator", "NocPass456", role="network", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            client, _ = self._login_temperature("noc_operator", "NocPass456")

            api_res = client.get("/temperature/api/live")
            self.assertEqual(api_res.status_code, 200)
            data = api_res.json()

            # Expected keys
            for expected_key in ("temperature", "color", "bg_color", "label", "device_name", "available"):
                self.assertIn(expected_key, data)

            # Strictly verify NO system stats leaked
            for forbidden_key in ("total_tokens", "prompt_tokens", "total_keys", "models", "requests", "rpm"):
                self.assertNotIn(forbidden_key, data)

    def test_network_user_strictly_isolated_from_admin_routes(self):
        """A user with role 'network' cannot access any /admin routes or APIs."""
        AdminUserRepository.create("noc_shield", "ShieldPass789", role="network", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            client, _ = self._login_temperature("noc_shield", "ShieldPass789")

            # Attempt GET /admin/ -> redirected to /temperature
            admin_dash_res = client.get("/admin/", follow_redirects=False)
            self.assertEqual(admin_dash_res.status_code, 303)
            self.assertEqual(admin_dash_res.headers.get("location"), "/temperature")

            # Attempt GET /admin/admins -> redirected to /temperature
            admin_admins_res = client.get("/admin/admins", follow_redirects=False)
            self.assertEqual(admin_admins_res.status_code, 303)
            self.assertEqual(admin_admins_res.headers.get("location"), "/temperature")

            # Attempt GET /admin/api/live-stats with JSON Accept -> 403 Forbidden
            admin_api_res = client.get("/admin/api/live-stats", headers={"Accept": "application/json"})
            self.assertEqual(admin_api_res.status_code, 403)

    def test_superadmin_and_regular_admin_can_also_view_temperature(self):
        """Superadmins and regular admins can also view /temperature."""
        AdminUserRepository.create("reg_admin", "RegPass123", role="admin", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            client, login_res = self._login_temperature("reg_admin", "RegPass123")
            self.assertEqual(login_res.status_code, 303)

            page_res = client.get("/temperature")
            self.assertEqual(page_res.status_code, 200)
            self.assertIn("GPU Core Temperature", page_res.text)

    def test_temperature_logout(self):
        """Logging out clears session and redirects to /temperature/login."""
        AdminUserRepository.create("logout_user", "PassLogout123", role="network", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            client, _ = self._login_temperature("logout_user", "PassLogout123")

            # Get csrf token from page
            page = client.get("/temperature")
            m = re.search(r'name="csrf_token"\s+value="([^"]+)"', page.text)
            token = m.group(1) if m else ""

            # Post logout
            logout_res = client.post("/temperature/logout", data={"csrf_token": token}, follow_redirects=False)
            self.assertEqual(logout_res.status_code, 303)
            self.assertEqual(logout_res.headers.get("location"), "/temperature/login")

            # Next request to /temperature without session must redirect
            next_res = client.get("/temperature", follow_redirects=False)
            self.assertEqual(next_res.status_code, 303)
            self.assertIn("/temperature/login", next_res.headers.get("location", ""))

    def test_env_configured_temperature_credentials_login(self):
        """Dedicated TEMPERATURE_USERNAME & TEMPERATURE_PASSWORD environment credentials authenticate to /temperature."""
        custom_env = {
            "DATABASE_PATH": self.db_path,
            "TEMPERATURE_USERNAME": "noc_operator",
            "TEMPERATURE_PASSWORD": "NocSecretPassword123",
            "LORA_MODULES": "qwen3.8-opencode=harness-hub/Qwen3.8-27B-opencode-adapted",
        }
        with patch.dict(os.environ, custom_env):
            from app.db.migrations import init_db
            init_db(self.db_path)

            client, login_res = self._login_temperature("noc_operator", "NocSecretPassword123")
            self.assertEqual(login_res.status_code, 303)
            self.assertEqual(login_res.headers.get("location"), "/temperature")

            # Access /temperature
            page_res = client.get("/temperature")
            self.assertEqual(page_res.status_code, 200)
            self.assertIn("noc_operator", page_res.text)

            # Strictly blocked from /admin
            admin_res = client.get("/admin/", follow_redirects=False)
            self.assertEqual(admin_res.status_code, 303)
            self.assertEqual(admin_res.headers.get("location"), "/temperature")
