import os
import re
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.cache import PromptCache
from app.core.security import (
    generate_api_key,
    generate_csrf_token,
    hash_key,
    hash_password,
    validate_production_security,
    verify_csrf_token,
    verify_key_hash,
    verify_password,
)
from app.core.semantic_cache import SemanticCache
from app.db.migrations import init_db
from app.db.repositories.admin_users import AdminUserRepository
from app.main import create_app


class TestSecurity(unittest.TestCase):
    def test_api_key_generation_and_hashing(self):
        raw_key, prefix, key_hash = generate_api_key(prefix="sk-vllm-")
        self.assertTrue(raw_key.startswith("sk-vllm-"))
        self.assertTrue(prefix.startswith("sk-vllm-"))
        self.assertTrue(len(key_hash) == 64)
        self.assertTrue(verify_key_hash(raw_key, key_hash))
        self.assertFalse(verify_key_hash("sk-vllm-wrongkey", key_hash))

    def test_password_hashing_and_verification(self):
        password = "SecurePassword123!"
        hashed = hash_password(password)
        self.assertTrue(hashed.startswith("pbkdf2:sha256:100000$"))
        self.assertTrue(verify_password(password, hashed))
        self.assertFalse(verify_password("WrongPassword", hashed))
        # Ensure submitting the raw PBKDF2 hash string as password never matches
        self.assertFalse(verify_password(hashed, hashed))

    def test_csrf_token(self):
        token = generate_csrf_token()
        self.assertTrue(len(token) > 20)
        self.assertTrue(verify_csrf_token(token, token))
        self.assertFalse(verify_csrf_token(token, "invalid_token"))

    def test_cache_tenant_isolation(self):
        messages = [{"role": "user", "content": "What is the internal release code?"}]
        resp_a = {"choices": [{"message": {"role": "assistant", "content": "Alpha-99"}}]}

        pc = PromptCache()
        pc.set("test-model", messages, resp_a, tenant_id=1)
        self.assertIsNotNone(pc.get("test-model", messages, tenant_id=1))
        self.assertIsNone(pc.get("test-model", messages, tenant_id=2))

        sc = SemanticCache(threshold=0.5)
        sc.set("test-model", messages, resp_a, tenant_id=1)
        hit_a, _, _ = sc.get("test-model", messages, tenant_id=1)
        hit_b, _, _ = sc.get("test-model", messages, tenant_id=2)
        self.assertIsNotNone(hit_a)
        self.assertIsNone(hit_b)

    def test_logout_csrf_enforced_and_inactive_env_fallback_blocked(self):
        tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            with patch.dict(
                os.environ,
                {
                    "DATABASE_PATH": tmp_db,
                    "ADMIN_USERNAME": "admin",
                    "ADMIN_PASSWORD": "EnvAdminPassword123!",
                    "CORS_ALLOW_ORIGINS": "*",
                },
            ):
                init_db(tmp_db)
                app = create_app()
                client = TestClient(app)

                # 1. Login with valid credentials
                login_page = client.get("/admin/login")
                m = re.search(r'name="csrf_token"\s+value="([^"]+)"', login_page.text)
                self.assertIsNotNone(m)
                csrf = m.group(1)

                res = client.post(
                    "/admin/login",
                    data={"username": "admin", "password": "EnvAdminPassword123!", "csrf_token": csrf},
                    follow_redirects=False,
                )
                self.assertEqual(res.status_code, 303)

                # 2. Logout without valid CSRF must be rejected with 403 and session preserved
                bad_logout = client.post("/admin/logout", data={"csrf_token": "invalid"}, follow_redirects=False)
                self.assertEqual(bad_logout.status_code, 403)
                still_authed = client.get("/admin/", follow_redirects=False)
                self.assertEqual(still_authed.status_code, 200)

                # 3. Deactivate admin in DB -> .env fallback must NOT log them in
                admin_row = AdminUserRepository.get_by_username("admin", db_path=tmp_db)
                self.assertIsNotNone(admin_row)
                AdminUserRepository.toggle_active(admin_row["id"], db_path=tmp_db)

                client2 = TestClient(app)
                lp2 = client2.get("/admin/login")
                csrf2 = re.search(r'name="csrf_token"\s+value="([^"]+)"', lp2.text).group(1)
                blocked = client2.post(
                    "/admin/login",
                    data={"username": "admin", "password": "EnvAdminPassword123!", "csrf_token": csrf2},
                    follow_redirects=False,
                )
                self.assertEqual(blocked.status_code, 401)
        finally:
            try:
                os.remove(tmp_db)
            except OSError:
                pass

    def test_validate_production_security_warns_on_defaults(self):
        from app.config import settings

        with patch.dict(
            os.environ,
            {
                "SESSION_SECRET": "convertor-vllm-super-secret-key-production-change-me",
                "SUPERADMIN_PASSWORD": "superadmin123456",
                "ADMIN_PASSWORD": "admin123456",
                "TEMPERATURE_PASSWORD": "noc123456",
                "SESSION_COOKIE_SECURE": "false",
                "CORS_ALLOW_ORIGINS": "*",
            },
        ):
            warnings = validate_production_security(settings)
            joined = "\n".join(warnings)
            self.assertIn("SESSION_SECRET", joined)
            self.assertIn("SUPERADMIN_PASSWORD", joined)
            self.assertIn("ADMIN_PASSWORD", joined)
            self.assertIn("TEMPERATURE_PASSWORD", joined)
            self.assertIn("SESSION_COOKIE_SECURE", joined)
            self.assertIn("CORS_ALLOW_ORIGINS", joined)


if __name__ == "__main__":
    unittest.main()
