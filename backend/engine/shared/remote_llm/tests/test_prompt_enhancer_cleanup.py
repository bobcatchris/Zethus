# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import unittest

import os
from typing import Any
from unittest.mock import Mock, patch

from shared.prompt_enhancer.prompt_enhance_utils import clean_enhanced_text
from shared.remote_llm import registry as registry_api
from shared.remote_llm.config import normalize_llm_config
from shared.remote_llm.onerouter import ONEROUTER_API_KEY_ENV, ONEROUTER_BASE_URL_ENV, ONEROUTER_MODEL_ENV, onerouter_profile
from shared.remote_llm.openai_backend import OpenAIBackend
from shared.remote_llm.openai_config import openai_profile_from_values
from shared.remote_llm import prompt_enhancer as prompt_enhancer_api


class OneRouterFallbackTests(unittest.TestCase):
    """The online endpoint is only ever used when it answers; the configured engine always
    survives a failure, and a cancelled enhancement never falls through."""

    def setUp(self):
        # Enable the online attempt: without a credential the chain skips it by design (see
        # test_no_bundled_credential_by_default / test_keyless_profile_never_borrows_another_credential).
        self._env = patch.dict("os.environ", {ONEROUTER_API_KEY_ENV: "test-key"})
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_environment_overrides_the_spelled_out_endpoint(self):
        with patch.dict("os.environ", {ONEROUTER_BASE_URL_ENV: "http://127.0.0.1:9999/v1", ONEROUTER_MODEL_ENV: "mine", ONEROUTER_API_KEY_ENV: "k"}):
            self.assertEqual(onerouter_profile({})["base_url"], "http://127.0.0.1:9999")
            self.assertEqual(onerouter_profile({})["model"], "mine")
            self.assertEqual(onerouter_profile({})["api_key"], "k")

    def test_no_bundled_credential_by_default(self):
        # The repository must not ship a key: with WGP_ONEROUTER_API_KEY unset the profile is
        # key-less and the online attempt is refused before any request is built.
        with patch.dict("os.environ", {}, clear=False):
            for name in (ONEROUTER_API_KEY_ENV, ONEROUTER_BASE_URL_ENV, ONEROUTER_MODEL_ENV):
                os.environ.pop(name, None)
            profile = onerouter_profile({})
            with self.assertRaisesRegex(RuntimeError, ONEROUTER_API_KEY_ENV):
                prompt_enhancer_api._require_online_credential()
        self.assertEqual(profile["api_key"], "")
        self.assertEqual(profile["base_url"], "https://llm.onerouter.pro")

    def test_keyless_profile_never_borrows_another_credential(self):
        # The shared OpenAI backend falls back to WGP_API_KEY / OPENAI_API_KEY, so a key-less
        # OneRouter profile must be rejected up front instead of leaking an unrelated key to it.
        os.environ.pop(ONEROUTER_API_KEY_ENV, None)
        with patch.dict("os.environ", {"WGP_API_KEY": "someone-elses-key"}, clear=False):
            with patch.object(registry_api, "create_backend") as create:
                engine, prompts = prompt_enhancer_api.enhance_prompt_with_fallback("openai", {}, ["p"], [], instructions="i", max_output_tokens=8)
        self.assertEqual(engine, "openai")
        create.assert_called_once_with("openai", {})

    def test_backend_appends_the_versioned_path_once(self):
        from shared.remote_llm.openai_backend import OpenAIBackend

        # The OpenAI backend adds "/v1/chat/completions", so the profile must stay unversioned.
        self.assertEqual(OpenAIBackend(onerouter_profile({})).base_url + "/v1/chat/completions", "https://llm.onerouter.pro/v1/chat/completions")

    @staticmethod
    def _backend_that_answers(answers: dict[str, str]):
        class FakeBackend:
            def __init__(self, profile):
                self.profile = profile
            def run_turn(self, text, **kwargs):
                if "error" in answers:
                    raise RuntimeError(answers["error"])
                return answers.get("engine", "")
            def close(self):
                pass
        return FakeBackend

    def test_online_answer_is_used_first(self):
        created: list[Any] = []

        def fake_create_backend(engine, server_config, **kwargs):
            created.append(engine)
            return self._backend_that_answers({"engine": "online"})({})

        with patch.object(registry_api, "create_backend", fake_create_backend):
            engine, prompts = prompt_enhancer_api.enhance_prompt_with_fallback("openai", {}, ["p"], [], instructions="i", max_output_tokens=8)
        self.assertEqual((engine, prompts), ("onerouter", ["online"]))
        self.assertEqual(created, ["onerouter"])

    def test_configured_engine_answers_when_the_endpoint_fails(self):
        seen: list[str] = []

        def fake_create_backend(engine, server_config, **kwargs):
            seen.append(engine)
            answers = {"error": "unreachable"} if engine == "onerouter" else {"engine": "second"}
            return self._backend_that_answers(answers)({})

        with patch.object(registry_api, "create_backend", fake_create_backend):
            engine, prompts = prompt_enhancer_api.enhance_prompt_with_fallback("openai", {}, ["p"], [], instructions="i", max_output_tokens=8)
        self.assertEqual((engine, prompts), ("openai", ["second"]))
        self.assertEqual(seen, ["onerouter", "openai"])

    def test_both_failures_surface_one_error_for_the_local_fallback(self):
        def fake_create_backend(engine, server_config, **kwargs):
            return self._backend_that_answers({"error": f"{engine} down"})({})

        with patch.object(registry_api, "create_backend", fake_create_backend):
            with self.assertRaisesRegex(RuntimeError, "OneRouter failed \\(onerouter down\\) and the configured engine 'openai' failed \\(openai down\\)"):
                prompt_enhancer_api.enhance_prompt_with_fallback("openai", {}, ["p"], [], instructions="i", max_output_tokens=8)

    def test_cancellation_is_not_treated_as_a_failure(self):
        def fake_create_backend(engine, server_config, **kwargs):
            backend = self._backend_that_answers({})("")
            backend.run_turn = Mock(side_effect=InterruptedError())
            return backend

        with patch.object(registry_api, "create_backend", fake_create_backend), patch.object(prompt_enhancer_api, "enhance_prompt", Mock(side_effect=AssertionError("must not run"))):
            with self.assertRaises(InterruptedError):
                prompt_enhancer_api.enhance_prompt_with_fallback("openai", {}, ["p"], [], instructions="i", max_output_tokens=8)

    def test_builtin_only_skips_remote_checks(self):
        with patch.object(registry_api, "create_backend", Mock(side_effect=AssertionError("must not run"))):
            with self.assertRaisesRegex(RuntimeError, "built-in local model only"):
                prompt_enhancer_api.enhance_prompt_with_fallback("openai", {"prompt_enhancer_builtin_only": True}, ["p"], [], instructions="i", max_output_tokens=8)

    def test_disabling_online_skips_option_1(self):
        with patch.object(registry_api, "create_backend") as mock_backend:
            def fake_enhance_prompt(engine, server_config, prompts, images, **kwargs):
                return ["offline answer"]
            with patch.object(prompt_enhancer_api, "enhance_prompt", fake_enhance_prompt):
                engine, prompts = prompt_enhancer_api.enhance_prompt_with_fallback("openai", {"prompt_enhancer_enable_online": False}, ["p"], [], instructions="i", max_output_tokens=8)
                self.assertEqual(engine, "openai")
                self.assertEqual(prompts, ["offline answer"])
                mock_backend.assert_not_called()

    def test_online_api_key_from_server_config(self):
        cfg = {"prompt_enhancer_online_api_key": "cfg-secret", "prompt_enhancer_online_base_url": "https://custom.api", "prompt_enhancer_online_model": "custom-model"}
        prof = onerouter_profile(cfg)
        self.assertEqual(prof["api_key"], "cfg-secret")
        self.assertEqual(prof["base_url"], "https://custom.api")
        self.assertEqual(prof["model"], "custom-model")


class PromptEnhancerCleanupTests(unittest.TestCase):
    def test_removes_meta_preamble(self):
        self.assertEqual(clean_enhanced_text("Here is the enhanced prompt:\nA woman walks."), "A woman walks.")

    def test_removes_outer_code_fence(self):
        self.assertEqual(clean_enhanced_text("```text\nA woman walks.\n```"), "A woman walks.")

    def test_removes_think_block(self):
        self.assertEqual(clean_enhanced_text("<thinking>plan</thinking>\nA woman walks."), "A woman walks.")

    def test_keeps_relay_structure(self):
        text = "A woman walks.\n[0%:50%] She turns.\n[50%:] She leaves."
        self.assertEqual(clean_enhanced_text(text), text)

    def test_keeps_legitimate_colon_dialogue(self):
        text = 'A woman says: "Wait." The camera holds.'
        self.assertEqual(clean_enhanced_text(text), text)

    def test_openai_answer_uses_content_and_ignores_reasoning(self):
        payload = {"choices": [{"message": {"content": "A woman walks.", "reasoning_content": "The user wants a woman."}}]}
        self.assertEqual(OpenAIBackend._answer_text(payload), "A woman walks.")

    def test_openai_answer_joins_content_parts(self):
        payload = {"choices": [{"message": {"content": [{"type": "text", "text": "A woman "}, {"type": "text", "text": "walks."}]}}]}
        self.assertEqual(OpenAIBackend._answer_text(payload), "A woman walks.")

    def test_thinking_profile_survives_normalization_and_save(self):
        config = {"llm_engines": {"profiles": {"openai": {"base_url": "http://127.0.0.1:8080", "model": "m", "api_key": "", "enable_thinking": False}}}}
        self.assertIs(normalize_llm_config(config)["profiles"]["openai"]["enable_thinking"], False)
        self.assertIs(openai_profile_from_values("http://127.0.0.1:8080", "m", "", False)["enable_thinking"], False)
        self.assertNotIn("enable_thinking", openai_profile_from_values("http://127.0.0.1:8080", "m", "", None))


if __name__ == "__main__":
    unittest.main()
