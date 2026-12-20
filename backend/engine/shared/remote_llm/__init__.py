# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Optional external LLM engines used by Deepy and Prompt Enhancer."""

from .config import (
    LLM_CONFIG_KEY,
    LLM_ENGINE_CHOICES,
    PROMPT_ENGINE_CHOICES,
    VISUAL_INSPECTOR_CHOICES,
    is_remote_engine,
    normalize_llm_config,
    resolve_role_engine,
    validate_llm_config,
)
from .onerouter import (
    ONEROUTER_API_KEY_ENV,
    ONEROUTER_BASE_URL,
    ONEROUTER_BASE_URL_ENV,
    ONEROUTER_MODEL,
    ONEROUTER_MODEL_ENV,
)

__all__ = [
    "LLM_CONFIG_KEY",
    "LLM_ENGINE_CHOICES",
    "PROMPT_ENGINE_CHOICES",
    "VISUAL_INSPECTOR_CHOICES",
    "ONEROUTER_API_KEY_ENV",
    "ONEROUTER_BASE_URL",
    "ONEROUTER_BASE_URL_ENV",
    "ONEROUTER_MODEL",
    "ONEROUTER_MODEL_ENV",
    "is_remote_engine",
    "normalize_llm_config",
    "resolve_role_engine",
    "validate_llm_config",
]
