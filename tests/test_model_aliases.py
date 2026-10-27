import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.db.migrations import init_db
from app.db.repositories.api_keys import ApiKeyRepository
from app.db.repositories.models import ModelAliasRepository, ModelRepository
from app.main import create_app
from app.schemas.openai import ChatCompletionChoice, ChatCompletionChoiceMessage, ChatCompletionResponse, UsageInfo
from app.services.model_service import ModelService


class TestModelAliases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_db_fd, cls.temp_db_path = tempfile.mkstemp(suffix=".db")
        os.environ["DATABASE_PATH"] = cls.temp_db_path
        init_db(cls.temp_db_path)

        # Sync base models
        ModelRepository.sync_models(
            ["Qwen/Qwen3.8-27B-FP8", "Qwen/Qwen2.5-Coder-7B"],
            db_path=cls.temp_db_path,
        )

        # Create two separate API keys
        cls.raw_key_1, cls.key_obj_1 = ApiKeyRepository.create(
            user_name="user_alice", rpm_limit=100, db_path=cls.temp_db_path
        )
        cls.raw_key_2, cls.key_obj_2 = ApiKeyRepository.create(
            user_name="user_bob", rpm_limit=100, db_path=cls.temp_db_path
        )

        cls.app = create_app()
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        os.close(cls.temp_db_fd)
        if os.path.exists(cls.temp_db_path):
            os.remove(cls.temp_db_path)

    def test_01_repository_isolation(self):
        """Verify ModelAliasRepository enforces strict user isolation."""
        api_key_1_id = self.key_obj_1["id"]
        api_key_2_id = self.key_obj_2["id"]

        # Set alias for Alice
        ModelAliasRepository.set_alias(
            api_key_id=api_key_1_id,
            alias_name="coder-alias",
            target_model="Qwen/Qwen2.5-Coder-7B",
            db_path=self.temp_db_path,
        )

        # Alice should see the alias
        target_alice = ModelAliasRepository.get_target_model(
            api_key_1_id, "coder-alias", db_path=self.temp_db_path
        )
        self.assertEqual(target_alice, "Qwen/Qwen2.5-Coder-7B")

        # Bob should NOT see Alice's alias
        target_bob = ModelAliasRepository.get_target_model(
            api_key_2_id, "coder-alias", db_path=self.temp_db_path
        )
        self.assertIsNone(target_bob)

        # ModelService resolution for Alice vs Bob
        resolved_alice = ModelService.resolve_model_name(
            api_key_1_id, "coder-alias", db_path=self.temp_db_path
        )
        self.assertEqual(resolved_alice, "Qwen/Qwen2.5-Coder-7B")

        resolved_bob = ModelService.resolve_model_name(
            api_key_2_id, "coder-alias", db_path=self.temp_db_path
        )
        self.assertEqual(resolved_bob, "coder-alias")

        # Bob sets his own alias with the same name pointing to a different model
        ModelAliasRepository.set_alias(
            api_key_id=api_key_2_id,
            alias_name="coder-alias",
            target_model="Qwen/Qwen3.8-27B-FP8",
            db_path=self.temp_db_path,
        )
        self.assertEqual(
            ModelAliasRepository.get_target_model(api_key_2_id, "coder-alias", db_path=self.temp_db_path),
            "Qwen/Qwen3.8-27B-FP8",
        )
        # Alice's mapping should remain unchanged
        self.assertEqual(
            ModelAliasRepository.get_target_model(api_key_1_id, "coder-alias", db_path=self.temp_db_path),
            "Qwen/Qwen2.5-Coder-7B",
        )

        # Clean up Bob's alias
        ModelAliasRepository.delete_alias(api_key_2_id, "coder-alias", db_path=self.temp_db_path)
        self.assertIsNone(
            ModelAliasRepository.get_target_model(api_key_2_id, "coder-alias", db_path=self.temp_db_path)
        )

    def test_02_rename_api_endpoints(self):
        """Test POST /v1/models/rename, GET /v1/models/aliases, and DELETE endpoints."""
        headers_alice = {"Authorization": f"Bearer {self.raw_key_1}"}
        headers_bob = {"Authorization": f"Bearer {self.raw_key_2}"}

        # Alice creates alias via POST /v1/models/rename
        res = self.client.post(
            "/v1/models/rename",
            headers=headers_alice,
            json={"model": "Qwen/Qwen2.5-Coder-7B", "alias": "fast-coder"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["alias"], "fast-coder")
        self.assertEqual(data["target_model"], "Qwen/Qwen2.5-Coder-7B")

        # Alice also tests POST /v1/rename shorthand route
        res_short = self.client.post(
            "/v1/rename",
            headers=headers_alice,
            json={"target_model": "Qwen/Qwen3.8-27B-FP8", "new_name": "smart-qwen"},
        )
        self.assertEqual(res_short.status_code, 200)
        self.assertEqual(res_short.json()["alias"], "smart-qwen")

        # Alice lists her aliases
        res_list = self.client.get("/v1/models/aliases", headers=headers_alice)
        self.assertEqual(res_list.status_code, 200)
        aliases = res_list.json()["aliases"]
        alias_names = [a["alias_name"] for a in aliases]
        self.assertIn("fast-coder", alias_names)
        self.assertIn("smart-qwen", alias_names)

        # Bob lists his aliases -> should be empty
        res_bob_list = self.client.get("/v1/models/aliases", headers=headers_bob)
        self.assertEqual(res_bob_list.status_code, 200)
        self.assertEqual(len(res_bob_list.json()["aliases"]), 0)

        # Alice calls GET /v1/models -> should see base models PLUS her aliases
        res_models = self.client.get("/v1/models", headers=headers_alice)
        self.assertEqual(res_models.status_code, 200)
        model_ids = [m["id"] for m in res_models.json()["data"]]
        self.assertIn("fast-coder", model_ids)
        self.assertIn("smart-qwen", model_ids)
        self.assertIn("Qwen/Qwen2.5-Coder-7B", model_ids)

        # Bob calls GET /v1/models -> should NOT see Alice's aliases
        res_bob_models = self.client.get("/v1/models", headers=headers_bob)
        self.assertEqual(res_bob_models.status_code, 200)
        bob_model_ids = [m["id"] for m in res_bob_models.json()["data"]]
        self.assertNotIn("fast-coder", bob_model_ids)
        self.assertNotIn("smart-qwen", bob_model_ids)

        # Alice deletes alias
        res_del = self.client.delete("/v1/models/rename/fast-coder", headers=headers_alice)
        self.assertEqual(res_del.status_code, 200)

        # Verify deletion
        res_list_after = self.client.get("/v1/models/aliases", headers=headers_alice)
        remaining = [a["alias_name"] for a in res_list_after.json()["aliases"]]
        self.assertNotIn("fast-coder", remaining)

    def test_03_validation_rules(self):
        """Test input validation for rename endpoint."""
        headers = {"Authorization": f"Bearer {self.raw_key_1}"}

        # Missing alias
        res1 = self.client.post("/v1/models/rename", headers=headers, json={"model": "Qwen/Qwen3.8-27B-FP8"})
        self.assertEqual(res1.status_code, 400)

        # Identical target and alias
        res2 = self.client.post(
            "/v1/models/rename",
            headers=headers,
            json={"model": "Qwen/Qwen3.8-27B-FP8", "alias": "Qwen/Qwen3.8-27B-FP8"},
        )
        self.assertEqual(res2.status_code, 400)

        # Target model does not exist or not allowed
        res3 = self.client.post(
            "/v1/models/rename",
            headers=headers,
            json={"model": "non-existent-model", "alias": "fake"},
        )
        self.assertEqual(res3.status_code, 403)

    def test_04_chat_completion_with_alias(self):
        """Test sending chat completion request using a model alias."""
        headers_alice = {"Authorization": f"Bearer {self.raw_key_1}"}
        headers_bob = {"Authorization": f"Bearer {self.raw_key_2}"}

        # Alice defines alias "coder-fast" -> "Qwen/Qwen2.5-Coder-7B"
        self.client.post(
            "/v1/models/rename",
            headers=headers_alice,
            json={"model": "Qwen/Qwen2.5-Coder-7B", "alias": "coder-fast"},
        )

        mock_completion = ChatCompletionResponse(
            id="chatcmpl-alias-test",
            object="chat.completion",
            created=1700000000,
            model="Qwen/Qwen2.5-Coder-7B",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionChoiceMessage(
                        role="assistant",
                        content="Response through Coder!",
                    ),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
        )

        with patch("app.services.chat_service.ChatService.generate_completion") as mock_gen:
            mock_gen.return_value = (mock_completion, False)

            # Alice requests using her alias "coder-fast"
            res_alice = self.client.post(
                "/v1/chat/completions",
                headers=headers_alice,
                json={
                    "model": "coder-fast",
                    "messages": [{"role": "user", "content": "Hello!"}],
                },
            )
            self.assertEqual(res_alice.status_code, 200)
            data = res_alice.json()
            # The returned model in response should reflect the alias the user used
            self.assertEqual(data["model"], "coder-fast")
            self.assertEqual(data["choices"][0]["message"]["content"], "Response through Coder!")

            # Verify ChatService received the resolved target model
            call_args = mock_gen.call_args
            req_arg = call_args[0][0]
            self.assertEqual(req_arg.model, "Qwen/Qwen2.5-Coder-7B")

            # Bob tries to use Alice's alias "coder-fast" -> must fail with 404/400 (Model not allowed)
            res_bob = self.client.post(
                "/v1/chat/completions",
                headers=headers_bob,
                json={
                    "model": "coder-fast",
                    "messages": [{"role": "user", "content": "Hello!"}],
                },
            )
            self.assertEqual(res_bob.status_code, 403)
            self.assertIn("coder-fast", res_bob.json()["error"]["message"])

    def test_05_default_model_keyword_resolution(self):
        """Test that requested model 'default', 'none', 'auto', or empty resolves seamlessly to settings.default_model."""
        from app.config import settings

        api_key_1_id = self.key_obj_1["id"]
        for kw in ["default", "DEFAULT", "none", "auto", "", None]:
            resolved = ModelService.resolve_model_name(api_key_1_id, kw, db_path=self.temp_db_path)
            self.assertEqual(resolved, settings.default_model)

        # In /v1/models response, 'default' should be present
        headers = {"Authorization": f"Bearer {self.raw_key_1}"}
        res = self.client.get("/v1/models", headers=headers)
        self.assertEqual(res.status_code, 200)
        ids = [m["id"] for m in res.json()["data"]]
        self.assertIn("default", ids)

