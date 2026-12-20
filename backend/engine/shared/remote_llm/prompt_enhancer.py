# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

from typing import Any, Sequence

from .images import temporary_image_paths
from .registry import create_backend
from shared.prompt_enhancer.templates import render_system_prompt
from shared.utils.cancellation import check_cancelled


def enhance_prompt_with_fallback(engine: str, server_config: dict[str, Any], prompts: Sequence[str], images: Sequence[Any], **kwargs) -> tuple[str, list[str]]:
    """Try Option 1 (Online LLM / OneRouter) first if enabled, then Option 2 (Configured engine / Unsloth / OpenAI) if enabled.

    Returns ``(engine_that_answered, prompts)`` and raises only when remote engines failed or are disabled,
    so the caller falls back to Option 3 (built-in local enhancer model)."""
    from .registry import create_backend

    if server_config.get("prompt_enhancer_builtin_only", False):
        raise RuntimeError("Prompt enhancer is configured to use built-in local model only (skipping remote checks).")

    enable_online = server_config.get("prompt_enhancer_enable_online", True)
    enable_offline = server_config.get("prompt_enhancer_enable_offline", True)

    online_error = ""
    if enable_online:
        try:
            _require_online_credential(server_config)
            return "onerouter", enhance_prompt_with_backend(create_backend("onerouter", server_config), prompts, images, **kwargs)
        except InterruptedError:
            raise
        except BaseException as exc:
            online_error = str(exc) or exc.__class__.__name__
            print(f"[Zethus] Option 1 (Online LLM / OneRouter) failed ({online_error}). Trying Option 2 ('{engine}').")
    else:
        online_error = "Option 1 (Online LLM) disabled in settings"
        print(f"[Zethus] Option 1 (Online LLM) disabled in settings. Trying Option 2 ('{engine}').")

    if enable_offline:
        try:
            return engine, enhance_prompt(engine, server_config, prompts, images, **kwargs)
        except InterruptedError:
            raise
        except BaseException as exc:
            offline_error = str(exc) or exc.__class__.__name__
            raise RuntimeError(f"OneRouter failed ({online_error}) and the configured engine '{engine}' failed ({offline_error})") from exc
    else:
        raise RuntimeError(f"OneRouter failed ({online_error}) and the configured engine '{engine}' is disabled in settings; Option 3 ready.")


def _require_online_credential(server_config: dict[str, Any] | None = None) -> None:
    """Refuse the online attempt unless an online API key (or ``WGP_ONEROUTER_API_KEY``) is set.

    The shared OpenAI backend falls back to ``WGP_API_KEY`` / ``OPENAI_API_KEY`` when a profile has
    no key, which would leak an unrelated credential to this third-party endpoint, so the profile is
    checked here rather than leaving it to the request."""
    from .onerouter import ONEROUTER_API_KEY_ENV, onerouter_profile

    if not onerouter_profile(server_config).get("api_key"):
        raise RuntimeError(f"no OneRouter credential configured (set {ONEROUTER_API_KEY_ENV} or enter Online API Key in Settings to enable this attempt)")


def enhance_prompt_with_backend(backend, prompts: Sequence[str], images: Sequence[Any], *, instructions: str, max_output_tokens: int, prompt_durations=None, enhancement_progress=None, template_context=None, inject_duration=True, duration_instructions="") -> list[str]:
    try:
        return _run_enhancement(backend, prompts, images, instructions=instructions, max_output_tokens=max_output_tokens, prompt_durations=prompt_durations, enhancement_progress=enhancement_progress,
                                template_context=template_context, inject_duration=inject_duration, duration_instructions=duration_instructions)
    finally:
        backend.close()


def enhance_prompt(engine: str, server_config: dict[str, Any], prompts: Sequence[str], images: Sequence[Any], *, instructions: str, max_output_tokens: int, prompt_durations=None, enhancement_progress=None, template_context=None, inject_duration=True, duration_instructions="") -> list[str]:
    return enhance_prompt_with_backend(create_backend(engine, server_config), prompts, images, instructions=instructions, max_output_tokens=max_output_tokens, prompt_durations=prompt_durations, enhancement_progress=enhancement_progress,
                                       template_context=template_context, inject_duration=inject_duration, duration_instructions=duration_instructions)


def _run_enhancement(backend, prompts: Sequence[str], images: Sequence[Any], *, instructions: str, max_output_tokens: int, prompt_durations=None, enhancement_progress=None, template_context=None, inject_duration=True, duration_instructions="") -> list[str]:
    with temporary_image_paths(images) as image_paths:
        results = []
        for index, prompt in enumerate(prompts):
            if enhancement_progress is not None:
                enhancement_progress.prompt(index, len(prompts), max_output_tokens)
            try:
                duration = prompt_durations[index] if prompt_durations is not None else None
                system_prompt = render_system_prompt(str(instructions or ""), template_context, duration, inject_duration=inject_duration, duration_instructions=duration_instructions)
                def should_stop():
                    try:
                        check_cancelled()
                    except InterruptedError:
                        return True
                    return False

                check_cancelled()
                results.append(backend.run_turn(str(prompt or ""), system_prompt=system_prompt, tools=[], images=image_paths, on_event=lambda event: None, call_tool=lambda name, args: {}, should_stop=should_stop))
                check_cancelled()
            finally:
                backend.close()
        return results
