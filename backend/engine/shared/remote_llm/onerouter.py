# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Optional OneRouter (OpenRouter-style) cloud engine for the Prompt Enhancer.

It is deliberately **not** one of the selectable LLM engines: Zethus tries it first for on-demand
prompt enhancement, then the configured engine (a local llama.cpp / OpenAI-compatible server by
default), then the built-in local enhancer model. Every failure is reported and swallowed, so an
unreachable or key-less endpoint can never break enhancement."""
from __future__ import annotations

import os
from typing import Any

ONEROUTER_BASE_URL = "https://llm.onerouter.pro"
ONEROUTER_MODEL = "qwen/qwen3.8-27b-abliterated-cyber:free"
# Endpoint, model and key are all environment-driven: no credential is stored in the repository.
# Without WGP_ONEROUTER_API_KEY the attempt is skipped (see onerouter_profile), so the fallback
# chain degrades to the configured engine and then the built-in local enhancer model.
ONEROUTER_BASE_URL_ENV = "WGP_ONEROUTER_BASE_URL"
ONEROUTER_MODEL_ENV = "WGP_ONEROUTER_MODEL"
ONEROUTER_API_KEY_ENV = "WGP_ONEROUTER_API_KEY"
# Purely informational, shown in the Configuration tab: the fallback chain is fixed in
# process_prompt_enhancer (wgp.py) and is not configurable yet.
ONEROUTER_LABEL = "OneRouter (online, first attempt)"


def onerouter_profile(server_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """A plain OpenAI-compatible profile, read once per enhancement so the ``WGP_ONEROUTER_*``
    environment variables or server_config take effect without a restart.

    ``base_url`` is the server root, without the ``/v1`` suffix: the OpenAI backend appends
    ``/v1/chat/completions`` itself. An ``ONEROUTER_BASE_URL`` override that ends in ``/v1`` is
    accepted and normalized, so ``https://llm.onerouter.pro/v1`` and ``https://llm.onerouter.pro``
    are equivalent.

    An empty ``api_key`` means "not configured": the attempt is skipped, so the fallback chain goes
    straight to the configured engine. This is deliberate rather than merely a failed request — the
    shared OpenAI backend would otherwise fall back to ``WGP_API_KEY`` / ``OPENAI_API_KEY`` and send
    an unrelated credential to this third-party endpoint. Callers therefore check ``api_key`` before
    creating the backend (see the OneRouter step of ``process_prompt_enhancer``)."""
    cfg = server_config or {}
    base_url = (cfg.get("prompt_enhancer_online_base_url", "").strip() or os.environ.get(ONEROUTER_BASE_URL_ENV, "").strip() or ONEROUTER_BASE_URL).rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[: -len("/v1")].rstrip("/")
    return {
        "base_url": base_url,
        "model": cfg.get("prompt_enhancer_online_model", "").strip() or os.environ.get(ONEROUTER_MODEL_ENV, "").strip() or ONEROUTER_MODEL,
        "api_key": cfg.get("prompt_enhancer_online_api_key", "").strip() or os.environ.get(ONEROUTER_API_KEY_ENV, "").strip(),
    }
