# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

from typing import Any

from .claude_backend import ClaudeBackend
from .codex_backend import CodexBackend
from .config import ENGINE_CLAUDE, ENGINE_CODEX, ENGINE_OPENAI, ENGINE_OPENCODE, normalize_llm_config
from .openai_backend import OpenAIBackend
from .opencode_backend import OpenCodeBackend
from .onerouter import onerouter_profile


def create_backend(engine: str, server_config: dict[str, Any], *, toolbox: Any | None = None):
    if engine == "onerouter":
        return OpenAIBackend(onerouter_profile(server_config), toolbox=toolbox)
    config = normalize_llm_config(server_config)
    profile = config["profiles"].get(engine, {})
    if engine == ENGINE_CODEX:
        return CodexBackend(profile)
    if engine == ENGINE_CLAUDE:
        return ClaudeBackend(profile)
    if engine == ENGINE_OPENCODE:
        return OpenCodeBackend(profile, toolbox=toolbox)
    if engine == ENGINE_OPENAI:
        cfg_offline = dict(profile)
        if server_config.get("prompt_enhancer_offline_base_url"):
            cfg_offline["base_url"] = server_config["prompt_enhancer_offline_base_url"].strip().rstrip("/")
        if server_config.get("prompt_enhancer_offline_model"):
            cfg_offline["model"] = server_config["prompt_enhancer_offline_model"].strip()
        if server_config.get("prompt_enhancer_offline_api_key") is not None:
            cfg_offline["api_key"] = server_config["prompt_enhancer_offline_api_key"].strip()
        return OpenAIBackend(cfg_offline, toolbox=toolbox)
    raise ValueError(f"Unsupported external LLM engine: {engine}")

