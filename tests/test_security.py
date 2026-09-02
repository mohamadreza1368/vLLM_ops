import unittest
from app.core.security import (
    generate_api_key,
    generate_csrf_token,
    hash_key,
    hash_password,
    verify_csrf_token,
    verify_key_hash,
    verify_password,
)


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

    def test_csrf_token(self):
        token = generate_csrf_token()
        self.assertTrue(len(token) > 20)
        self.assertTrue(verify_csrf_token(token, token))
        self.assertFalse(verify_csrf_token(token, "invalid_token"))


if __name__ == "__main__":
    unittest.main()
