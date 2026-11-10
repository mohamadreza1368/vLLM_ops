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

        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            self.app = create_app()
            self.client = TestClient(self.app)

    def tearDown(self):
        _login_failures.clear()
        try:
            os.remove(self.db_path)
        except OSError:
            pass

    def _login(self, username: str, password: str):
        self.client.cookies.clear()
        with patch.dict(os.environ, {"DATABASE_PATH": self.db_path}):
            res_get = self.client.get("/admin/login")
            m = re.search(r'name="csrf_token"\s+value="([^"]+)"', res_get.text)
            token = m.group(1) if m else ""
            res = self.client.post(
                "/admin/login",
                data={"username": username, "password": password, "csrf_token": token},
                follow_redirects=False,
            )
            if res.status_code != 303:
                m_err = re.search(r'class="alert[^"]*"[^>]*>(.*?)</div>', res.text, re.DOTALL)
                print(f"\nLOGIN FAILED FOR {username}: status={res.status_code}, error={m_err.group(1).strip() if m_err else 'NO ALERT'}")
            return res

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
            self.assertIn("مدیر", res_dash.text)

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

            # Login with default superadmin
            login_res = self._login("admin", "admin123456")
            self.assertEqual(login_res.status_code, 303)

            # 1. View /admin/admins
            res_list = self.client.get("/admin/admins")
            self.assertEqual(res_list.status_code, 200)
            self.assertIn("مدیریت مدیران سیستم", res_list.text)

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
            cur_admin = AdminUserRepository.get_by_username("admin", db_path=self.db_path)
            del_self_res = self.client.post(
                f"/admin/admins/{cur_admin['id']}/delete",
                follow_redirects=False,
            )
            self.assertEqual(del_self_res.status_code, 303)
            # Admin still exists
            self.assertIsNotNone(AdminUserRepository.get_by_id(cur_admin["id"], db_path=self.db_path))


if __name__ == "__main__":
    unittest.main()
