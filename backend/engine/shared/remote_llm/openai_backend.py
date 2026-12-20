# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""OpenAI-compatible chat backend: local llama.cpp (llama-server), LM Studio, koboldcpp, vLLM servers.

Speaks the plain `/v1/chat/completions` contract (non-streaming), which every local llama.cpp build
exposes. Runs in a separate process from Zethus, so the enhancer leaves Zethus's VRAM/RAM budget entirely
and decodes at the server's native speed. Images are sent as base64 data URLs; if the served model has
no vision projector (its completions come back empty or rejected), the request is retried once
text-only, so text enhancement keeps working."""
from __future__ import annotations

import base64
import mimetypes
import os
import threading
from typing import Any, Sequence

import requests

from shared.llm_io import llm_io_enabled, log_llm_io, media_descriptor

from .base import BackendEvent, EventCallback, StopCallback, ToolCallback


DEFAULT_BASE_URL = "http://127.0.0.1:8080"


def _try(fn):
    try:
        return {"ok": fn()}
    except BaseException as exc:  # re-raised by the caller after the stop-poll loop
        return {"error": exc}


class OpenAIBackend:
    engine = "openai"

    def __init__(self, profile: dict[str, Any], toolbox: Any | None = None) -> None:
        self.profile = dict(profile or {})
        self.base_url = str(self.profile.get("base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL).strip().rstrip("/")
        # The key may come from the tracked (redacted) config or, preferably, the environment,
        # so a real secret never needs to live in wgp_config.json.
        self.api_key = (
            str(self.profile.get("api_key", "") or "").strip()
            or os.environ.get("WGP_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        self._abort = False

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _request(self, method: str, path: str, **kwargs):
        log_llm_io("OUT", self.engine, "http", {"method": method, "path": path, **({"body": kwargs["json"]} if "json" in kwargs else {})})
        try:
            response = requests.request(method, self.base_url + path, timeout=kwargs.pop("timeout", 600), headers=self._headers(), **kwargs)
            response.raise_for_status()
            result = response.json() if response.content else {}
            log_llm_io("IN", self.engine, "http", {"method": method, "path": path, "status": response.status_code, "body": result})
            return result
        except requests.RequestException as exc:
            log_llm_io("IN", self.engine, "http-error", {"method": method, "path": path, "error": str(exc)})
            raise RuntimeError(f"OpenAI-compatible server request failed at {self.base_url}{path}: {exc}") from exc

    def list_models(self) -> list[dict[str, Any]]:
        response = self._request("GET", "/v1/models", timeout=10)
        catalog = []
        for entry in response.get("data", []) if isinstance(response, dict) else []:
            model = str(entry.get("id", "") or "").strip() if isinstance(entry, dict) else ""
            if model:
                catalog.append({"provider": "openai", "provider_name": "Server", "model": model, "display_name": model, "is_default": len(catalog) == 0, "context_window": 0, "reasoning_efforts": []})
        return catalog

    def _image_part(self, path: str) -> dict[str, Any]:
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        with open(path, "rb") as reader:
            url = f"data:{mime};base64,{base64.b64encode(reader.read()).decode('ascii')}"
        return {"type": "image_url", "image_url": {"url": url}}

    @staticmethod
    def _emit_usage(payload: dict[str, Any], on_event: EventCallback) -> None:
        usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
        usage = usage if isinstance(usage, dict) else {}
        total = usage.get("total_tokens", (usage.get("prompt_tokens", 0) or 0) + (usage.get("completion_tokens", 0) or 0))
        if not total:
            return
        on_event(BackendEvent("usage", data={"total_tokens": int(total or 0), "input_tokens": int(usage.get("prompt_tokens", 0) or 0), "output_tokens": int(usage.get("completion_tokens", 0) or 0)}))

    @staticmethod
    def _answer_text(payload: dict[str, Any]) -> str:
        for choice in payload.get("choices", []) if isinstance(payload, dict) else []:
            message = choice.get("message", {}) if isinstance(choice, dict) else {}
            raw = message.get("content", "") if isinstance(message, dict) else ""
            if isinstance(raw, list):
                text = "".join(str(part.get("text", "") or "") for part in raw if isinstance(part, dict))
            else:
                text = str(raw or "")
            if not text and isinstance(choice, dict):
                text = str(choice.get("text", "") or "")
            if text:
                return text.strip()
        return ""

    def _completions(self, messages: list[dict[str, Any]], max_output_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": messages, "stream": False, "temperature": self.profile.get("temperature", 0.6), "max_tokens": int(max_output_tokens or 512)}
        if model := str(self.profile.get("model", "") or "").strip():
            body["model"] = model
        # x-unsloth ChatCompletionRequest extensions (the server's thinking checkbox): per-request
        # reasoning control for supported models. Absent profile keys leave the server default.
        if "enable_thinking" in self.profile:
            body["enable_thinking"] = bool(self.profile["enable_thinking"])
        if effort := str(self.profile.get("reasoning_effort", "") or "").strip():
            body["reasoning_effort"] = effort
        return self._request("POST", "/v1/chat/completions", json=body)

    def _completions_with_stop(self, messages: list[dict[str, Any]], max_output_tokens: int, should_stop: StopCallback) -> dict[str, Any]:
        """One blocking POST on a worker thread; poll should_stop while it runs and abandon the
        result if the user cancelled (the outer check_cancelled raises the real InterruptedError)."""
        result_box: dict[str, Any] = {}
        worker = threading.Thread(target=lambda: result_box.update(_try(lambda: self._completions(messages, max_output_tokens))), name="zethus-openai-turn", daemon=True)
        worker.start()
        while worker.is_alive():
            worker.join(timeout=0.1)
            if self._abort or should_stop():
                return {}
        payload = result_box.get("ok")
        if payload is None:
            raise result_box.get("error") or RuntimeError("OpenAI-compatible server returned no completion.")
        return payload

    def run_turn(self, text: str, *, system_prompt: str, tools: Sequence[dict[str, Any]], images: Sequence[str], on_event: EventCallback, call_tool: ToolCallback, should_stop: StopCallback) -> str:
        self._abort = False
        if llm_io_enabled():
            log_llm_io("OUT", self.engine, "turn-context", {"system_prompt": system_prompt, "user_text": str(text or ""), "images": [media_descriptor(path) for path in images], "tools": list(tools), "model": str(self.profile.get("model", "") or "server default")})
        user_text = str(text or "")
        messages = [{"role": "system", "content": str(system_prompt or "")}, {"role": "user", "content": user_text}]
        if images:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for path in images:
                try:
                    content_parts.append(self._image_part(path))
                except OSError:
                    continue
            messages[1]["content"] = content_parts

        try:
            # 8192: thinking models spend many tokens on reasoning_content before the
            # answer; the enhanced prompt itself stays within the enhancer budget.
            payload = self._completions_with_stop(messages, 8192, should_stop)
        except (RuntimeError, requests.RequestException) as first_error:
            if not images:
                raise
            # Most likely a text-only server (no vision projector) refusing the image parts:
            # retry once text-only so the enhancement still happens.
            print(f"[Zethus] Remote server at {self.base_url} rejected the image input; retrying text-only (image context will be missing).")
            log_llm_io("IN", self.engine, "http-retry-text-only", {"reason": str(first_error)})
            messages[1]["content"] = user_text
            payload = self._completions_with_stop(messages, 8192, should_stop)

        answer = self._answer_text(payload)
        if not answer and images:
            # Some servers answer 200 with empty choices for image parts instead of erroring.
            print(f"[Zethus] Remote server at {self.base_url} returned no text for the image input; retrying text-only (image context will be missing).")
            messages[1]["content"] = user_text
            payload = self._completions_with_stop(messages, 8192, should_stop)
            answer = self._answer_text(payload)
        if answer:
            on_event(BackendEvent("text_delta", answer))
        self._emit_usage(payload, on_event)
        return answer

    def one_shot(self, text: str, *, system_prompt: str, images: Sequence[str], max_output_tokens: int) -> str:
        return self.run_turn(text, system_prompt=system_prompt, tools=[], images=images, on_event=lambda _event: None, call_tool=lambda _name, _args: {}, should_stop=lambda: False)

    def interrupt(self) -> None:
        self._abort = True

    def close(self) -> None:
        self._abort = False
