# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from .config import ENGINE_OPENAI
from .openai_backend import DEFAULT_BASE_URL, OpenAIBackend


@dataclass(slots=True)
class OpenAIConfigUI:
    group: Any
    base_url: Any
    model: Any
    api_key: Any
    refresh: Any
    status: Any

    @property
    def save_components(self) -> list[Any]:
        return [self.base_url, self.model, self.api_key]


def create_openai_config_ui(gr, profile: dict[str, Any], *, visible: bool, lock_config: bool) -> OpenAIConfigUI:
    with gr.Group(visible=visible, elem_classes=["zethus-transparent-group"]) as group:
        gr.Markdown("**llama.cpp / OpenAI-compatible server** — point this at a running `llama-server` (llama.cpp), LM Studio, koboldcpp, or any OpenAI-compatible chat endpoint. Zethus never starts it; launch it yourself, e.g. `llama-server -m <model.gguf> --port 8080 -ngl 99`. AMD ships validated Windows HIP builds at [rocm.docs.amd.com](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/advanced/advancedrad/windows/llm/llamacpp.html). Image-aware enhancement additionally needs a vision projector (mmproj) loaded server-side; without one, enhancement automatically falls back to text-only. For a thinking model, add `\"enable_thinking\": false` to this profile in `wgp_config.json` to skip hidden reasoning and make enhancement much faster.")
        with gr.Row():
            base_url = gr.Textbox(value=profile["base_url"], label="Server URL (OpenAI-compatible)")
            model = gr.Textbox(value=profile["model"], label="Model name (as served, e.g. the GGUF file name)")
        with gr.Row(elem_classes=["zethus-bottom-aligned-row"]):
            api_key = gr.Textbox(value=profile["api_key"], label="API key (only for authenticated servers)", type="password")
            refresh = gr.Button("Test / Refresh", min_width=80, scale=0, interactive=not lock_config)
        status = gr.Markdown()
    return OpenAIConfigUI(group, base_url, model, api_key, refresh, status)


def bind_openai_config_ui(gr, ui: OpenAIConfigUI, server_config: dict[str, Any], server_config_filename: str) -> None:
    def probe(base_url, model, api_key):
        backend = OpenAIBackend({"base_url": str(base_url or DEFAULT_BASE_URL).strip().rstrip("/"), "model": str(model or "").strip(), "api_key": str(api_key or "").strip()})
        try:
            catalog = backend.list_models()
        except Exception as exc:
            return f"**Server not reachable:** {exc}"
        names = ", ".join(entry["model"] for entry in catalog) or "(no models reported)"
        served = " — matches the configured model" if any(entry["model"] == str(model or "").strip() for entry in catalog) else ""
        return f"**Server reachable.** Models: {names}{served}"

    ui.refresh.click(fn=probe, inputs=[ui.base_url, ui.model, ui.api_key], outputs=[ui.status], show_progress="hidden")


def openai_profile_from_values(base_url: Any, model: Any, api_key: Any, enable_thinking: Any = None) -> dict[str, Any]:
    profile = {"base_url": str(base_url or DEFAULT_BASE_URL).strip().rstrip("/"), "model": str(model or "").strip(), "api_key": str(api_key or "").strip()}
    if isinstance(enable_thinking, bool):
        profile["enable_thinking"] = enable_thinking
    return profile


def validate_openai_profile(profile: dict[str, Any]) -> None:
    parsed = urlparse(profile["base_url"])
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("The OpenAI-compatible server URL must be an absolute http:// or https:// URL.")
