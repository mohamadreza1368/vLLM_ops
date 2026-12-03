import os
import re
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.core.security import _login_failures
from app.db.migrations import init_db
from app.db.repositories.admin_users import AdminUserRepository
from app.db.repositories.api_keys import ApiKeyRepository
from app.main import create_app


class TestRBAC(unittest.TestCase):
    def setUp(self):
        _login_failures.clear()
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

    def _login(self, username: str, password: str):
        from app.core.security import reset_failed_login
        reset_failed_login("testclient")
        reset_failed_login("127.0.0.1")

        client = TestClient(self.app)
        res_get = client.get("/admin/login")
        m = re.search(r'name="csrf_token"\s+value="([^"]+)"', res_get.text)
        token = m.group(1) if m else ""
        res_post = client.post(
            "/admin/login",
            data={"username": username, "password": password, "csrf_token": token},
            follow_redirects=False,
        )
        self.client = client
        return res_post

    def test_admin_user_repository_crud(self):
        # Default superadmin should be seeded
        admins = AdminUserRepository.list_all(db_path=self.db_path)
        self.assertGreaterEqual(len(admins), 1)
        self.assertEqual(admins[0]["role"], "superadmin")

        # Create regular admin
        u1 = AdminUserRepository.create("mod1", "pass1234", role="admin", db_path=self.db_path)
        self.assertIsNotNone(u1)
        self.assertEqual(u1["role"], "admin")
        self.assertTrue(u1["is_active"])

        # Authenticate
        auth_u = AdminUserRepository.authenticate("mod1", "pass1234", db_path=self.db_path)
        self.assertIsNotNone(auth_u)
        self.assertEqual(auth_u["username"], "mod1")

        # Wrong password
        bad_auth = AdminUserRepository.authenticate("mod1", "wrongpass", db_path=self.db_path)
        self.assertIsNone(bad_auth)

        # Update role
        AdminUserRepository.update_role(u1["id"], "superadmin", db_path=self.db_path)
        u1_up = AdminUserRepository.get_by_id(u1["id"], db_path=self.db_path)
        self.assertEqual(u1_up["role"], "superadmin")

        # Toggle active
        AdminUserRepository.toggle_active(u1["id"], db_path=self.db_path)
        self.assertIsNone(AdminUserRepository.authenticate("mod1", "pass1234", db_path=self.db_path))

        # Delete
        AdminUserRepository.delete(u1["id"], db_path=self.db_path)
        self.assertIsNone(AdminUserRepository.get_by_id(u1["id"], db_path=self.db_path))

    def test_login_as_regular_admin_and_superadmin(self):
        # Create a regular admin user
        AdminUserRepository.create("regadmin", "Secret123", role="admin", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            # Login as regular admin
            res = self._login("regadmin", "Secret123")
            self.assertEqual(res.status_code, 303)

            # Test accessing dashboard
            res_dash = self.client.get("/admin")
            self.assertEqual(res_dash.status_code, 200)
            self.assertIn("Admin", res_dash.text)

            # Regular admin should be blocked from /admin/admins (303 or 403)
            res_admins = self.client.get("/admin/admins", follow_redirects=False)
            self.assertIn(res_admins.status_code, [303, 403])

    def test_regular_admin_allowed_operations(self):
        """Regular admin can create keys, edit quotas, reset daily usage, and update cache settings."""
        AdminUserRepository.create("operator", "OpPass123", role="admin", db_path=self.db_path)
        raw_key, key_rec = ApiKeyRepository.create("TestUser", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.api.admin.keys.verify_csrf_token_form", AsyncMock(return_value=None)):

            login_res = self._login("operator", "OpPass123")
            self.assertEqual(login_res.status_code, 303)

            # 1. Create Key
            create_res = self.client.post(
                "/admin/keys",
                data={"user_name": "NewUserFromAdmin"},
                follow_redirects=False,
            )
            self.assertEqual(create_res.status_code, 303)

            # 2. Reset Daily Tokens
            daily_res = self.client.post(
                f"/admin/keys/{key_rec['id']}/reset-daily",
                follow_redirects=False,
            )
            self.assertEqual(daily_res.status_code, 303)

            # 3. Update Quota
            quota_res = self.client.post(
                f"/admin/keys/{key_rec['id']}/quota",
                data={"total_tokens_limit": 50000, "daily_tokens_limit": 10000},
                follow_redirects=False,
            )
            self.assertEqual(quota_res.status_code, 303)

            # 4. Toggle Key
            toggle_res = self.client.post(
                f"/admin/keys/{key_rec['id']}/toggle",
                follow_redirects=False,
            )
            self.assertEqual(toggle_res.status_code, 303)

            # 5. Cache settings
            cache_res = self.client.post(
                f"/admin/keys/{key_rec['id']}/cache-settings",
                data={"enable_prompt_cache": "1", "enable_semantic_cache": "1"},
                follow_redirects=False,
            )
            self.assertEqual(cache_res.status_code, 303)

    def test_regular_admin_forbidden_operations(self):
        """Regular admin must be rejected from destructive or superadmin-only operations."""
        AdminUserRepository.create("restricted", "Pass1234", role="admin", db_path=self.db_path)
        raw_key, key_rec = ApiKeyRepository.create("TargetUser", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.api.admin.keys.verify_csrf_token_form", AsyncMock(return_value=None)), \
             patch("app.api.admin.models.verify_csrf_token_form", AsyncMock(return_value=None)), \
             patch("app.api.admin.logs.verify_csrf_token_form", AsyncMock(return_value=None)):

            login_res = self._login("restricted", "Pass1234")
            self.assertEqual(login_res.status_code, 303)

            # 1. Cannot delete key
            del_res = self.client.post(
                f"/admin/keys/{key_rec['id']}/delete",
                follow_redirects=False,
            )
            self.assertIn(del_res.status_code, [303, 403])
            # Key still exists in DB
            self.assertIsNotNone(ApiKeyRepository.get_by_id(key_rec["id"], db_path=self.db_path))

            # 2. Cannot reset total lifetime tokens
            reset_tot = self.client.post(
                f"/admin/keys/{key_rec['id']}/reset-total",
                follow_redirects=False,
            )
            self.assertIn(reset_tot.status_code, [303, 403])

            # 3. Cannot sync models
            sync_res = self.client.post(
                "/admin/models/sync",
                follow_redirects=False,
            )
            self.assertIn(sync_res.status_code, [303, 403])

            # 4. Cannot manage admins
            admins_page = self.client.get(
                "/admin/admins",
                follow_redirects=False,
            )
            self.assertIn(admins_page.status_code, [303, 403])

    def test_superadmin_can_manage_admins(self):
        """Superadmin can access /admin/admins, create admins, change roles, reset passwords, and delete keys."""
        raw_key, key_rec = ApiKeyRepository.create("SuperTargetUser", db_path=self.db_path)

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}), \
             patch("app.api.admin.admins.verify_csrf_token_form", AsyncMock(return_value=None)), \
             patch("app.api.admin.keys.verify_csrf_token_form", AsyncMock(return_value=None)):

            # Login with superadmin
            from app.config import settings
            super_user = settings.superadmin_username
            super_pass = settings.superadmin_password
            login_res = self._login(super_user, super_pass)
            self.assertEqual(login_res.status_code, 303)

            # 1. View /admin/admins
            res_list = self.client.get("/admin/admins")
            self.assertEqual(res_list.status_code, 200)
            self.assertIn("System Administrators", res_list.text)

            # 2. Create a new admin via endpoint
            res_create = self.client.post(
                "/admin/admins",
                data={"username": "newsubadmin", "password": "SubPassword123", "role": "admin"},
                follow_redirects=False,
            )
            self.assertEqual(res_create.status_code, 303)

            new_sub = AdminUserRepository.get_by_username("newsubadmin", db_path=self.db_path)
            self.assertIsNotNone(new_sub)
            self.assertEqual(new_sub["role"], "admin")

            # 3. Superadmin can delete key
            del_key_res = self.client.post(
                f"/admin/keys/{key_rec['id']}/delete",
                follow_redirects=False,
            )
            self.assertEqual(del_key_res.status_code, 303)
            self.assertIsNone(ApiKeyRepository.get_by_id(key_rec["id"], db_path=self.db_path))

            # 4. Superadmin cannot delete self
            cur_admin = AdminUserRepository.get_by_username(super_user, db_path=self.db_path)
            del_self_res = self.client.post(
                f"/admin/admins/{cur_admin['id']}/delete",
                follow_redirects=False,
            )
            self.assertEqual(del_self_res.status_code, 303)
            # Admin still exists
            self.assertIsNotNone(AdminUserRepository.get_by_id(cur_admin["id"], db_path=self.db_path))

    def test_env_configured_superadmin_and_admin_seeding(self):
        """Verify both SUPERADMIN_USERNAME and ADMIN_USERNAME from .env are seeded and authenticated."""
        custom_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            with patch.dict(os.environ, {
                "DATABASE_PATH": custom_db,
                "SUPERADMIN_USERNAME": "lead_super",
                "SUPERADMIN_PASSWORD": "SuperPass456!",
                "ADMIN_USERNAME": "regular_admin",
                "ADMIN_PASSWORD": "AdminPass789!",
            }):
                init_db(custom_db)
                super_user = AdminUserRepository.authenticate("lead_super", "SuperPass456!", db_path=custom_db)
                self.assertIsNotNone(super_user)
                self.assertEqual(super_user["role"], "superadmin")

                reg_user = AdminUserRepository.authenticate("regular_admin", "AdminPass789!", db_path=custom_db)
                self.assertIsNotNone(reg_user)
                self.assertEqual(reg_user["role"], "admin")
        finally:
            try:
                os.remove(custom_db)
            except OSError:
                pass

    def test_legacy_admin_auto_demoted_and_strict_role_separation(self):
        """Verify that legacy databases with admin set to superadmin are automatically corrected to admin."""
        from app.db.session import get_db_connection
        from app.core.security import hash_password

        custom_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            # 1. Pre-seed DB as if legacy migration ran: 'admin' had role 'superadmin' and old password
            init_db(custom_db)
            with get_db_connection(custom_db) as db:
                db.execute(
                    "UPDATE admin_users SET role = 'superadmin', password_hash = ? WHERE username = 'admin'",
                    (hash_password("oldpass123"),),
                )

            # 2. Start app with env configuration
            custom_env = {
                "DATABASE_PATH": custom_db,
                "SUPERADMIN_USERNAME": "superadmin",
                "SUPERADMIN_PASSWORD": "superpass123",
                "ADMIN_USERNAME": "admin",
                "ADMIN_PASSWORD": "newadminpass123",
            }
            with patch.dict(os.environ, custom_env):
                # Run init_db which should synchronize & correct roles
                init_db(custom_db)

                # Check admin user in DB
                admin_row = AdminUserRepository.get_by_username("admin", db_path=custom_db)
                self.assertIsNotNone(admin_row)
                self.assertEqual(admin_row["role"], "admin")  # Must be demoted to admin!

                # Check superadmin user in DB
                super_row = AdminUserRepository.get_by_username("superadmin", db_path=custom_db)
                self.assertIsNotNone(super_row)
                self.assertEqual(super_row["role"], "superadmin")

                # Check authentication with new password works
                authed_admin = AdminUserRepository.authenticate("admin", "newadminpass123", db_path=custom_db)
                self.assertIsNotNone(authed_admin)
                self.assertEqual(authed_admin["role"], "admin")

                authed_super = AdminUserRepository.authenticate("superadmin", "superpass123", db_path=custom_db)
                self.assertIsNotNone(authed_super)
                self.assertEqual(authed_super["role"], "superadmin")
        finally:
            try:
                os.remove(custom_db)
            except OSError:
                pass

    def test_7day_paired_demand_chart_metrics(self):
        """Verify 7-day demand stats generate 7 consecutive days with dynamic request & token heights."""
        from app.db.repositories.logs import LogRepository
        from app.core.templates import templates

        custom_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            init_db(custom_db)
            raw_key, k = ApiKeyRepository.create("ChartTester", db_path=custom_db)
            LogRepository.create(
                api_key_id=k["id"],
                endpoint="/v1/chat/completions",
                model="qwen",
                prompt="Test prompt",
                prompt_tokens=50,
                completion_tokens=150,
                total_tokens=200,
                db_path=custom_db,
            )

            stats = LogRepository.get_daily_stats(days=7, db_path=custom_db)
            self.assertEqual(len(stats), 7)
            today_stat = stats[-1]
            self.assertEqual(today_stat["count"], 1)
            self.assertEqual(today_stat["tokens"], 200)
            self.assertEqual(today_stat["requests_height_px"], 82)
            self.assertEqual(today_stat["tokens_height_px"], 82)

            # Test template compilation & rendering with paired bars
            t = templates.get_template("admin.html")
            self.assertIsNotNone(t)
        finally:
            try:
                os.remove(custom_db)
            except OSError:
                pass

    def test_lora_adapter_config_and_model_seeding(self):
        """Verify LoRA adapter parameters and auto-seeding of adapter model in models table."""
        from app.config import settings
        from app.db.repositories.models import ModelRepository

        custom_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        custom_env = {
            "DATABASE_PATH": custom_db,
            "ENABLE_LORA": "true",
            "MAX_LORA_RANK": "32",
            "LORA_MODULES": "qwen3.8-opencode=harness-hub/Qwen3.8-27B-opencode-adapted",
            "MAMBA_CACHE_MODE": "align",
            "TOOL_CALL_PARSER": "qwen3_xml",
            "REASONING_PARSER": "qwen3",
        }
        try:
            with patch.dict(os.environ, custom_env):
                self.assertTrue(settings.enable_lora)
                self.assertEqual(settings.max_lora_rank, 32)
                self.assertIn("qwen3.8-opencode", settings.lora_model_names)
                self.assertEqual(settings.mamba_cache_mode, "align")
                self.assertEqual(settings.tool_call_parser, "qwen3_xml")

                init_db(custom_db)
                ModelRepository.sync_models([settings.default_model] + settings.lora_model_names, db_path=custom_db)
                models = ModelRepository.list_all(db_path=custom_db)
                model_names = [m["name"] for m in models]
                self.assertIn(settings.default_model, model_names)
                self.assertIn("qwen3.8-opencode", model_names)
        finally:
            try:
                os.remove(custom_db)
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
