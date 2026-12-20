# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Spatial-upsampler helpers as the vendored families import them.

The reference module is a plugin registry: importing it loads every installed upsampler (FlashVSR,
PID, DLSS, Lanczos...) and depends on ``shared.utils.offload_registry``, which this vendored tree
does not carry. The families only need the value helpers and the VAE-output resize, so those are
provided here verbatim (minus the registry lookups, which have no handlers to find). Nothing is
registered or loaded, so the plugin surface stays out of the worker process.
"""
from __future__ import annotations

from typing import Any

MULTIPLIER_SEPARATOR = "*"


def format_multiplier(scale: float) -> str:
    scale = float(scale)
    return str(int(scale)) if scale.is_integer() else f"{scale:g}"


def format_multiplier_value(method: str, scale: float) -> str:
    return f"{str(method or '').strip().lower()}{MULTIPLIER_SEPARATOR}{format_multiplier(scale)}"


def parse_multiplier_suffix(value, method: str, default_scale: float) -> float | None:
    text = str(value or "").strip().lower()
    method = str(method or "").strip().lower()
    if not text.startswith(method):
        return None
    suffix = text[len(method):]
    if suffix.startswith(MULTIPLIER_SEPARATOR):
        suffix = suffix[len(MULTIPLIER_SEPARATOR):]
        if not suffix:
            return None
    elif MULTIPLIER_SEPARATOR in suffix:
        return None
    try:
        return float(suffix or default_scale)
    except ValueError:
        return None


def _method_choices(handler_def: dict[str, Any]) -> list[tuple[str, str]]:
    return handler_def.get("methods", []) + handler_def.get("vae_methods", [])


def _default_multiplier_from_def(handler_def: dict[str, Any], method: str) -> float | None:
    """The handler's first multiplier, unless its default value names another one (no registry here)."""
    multipliers = tuple(handler_def.get("multipliers", {}).get(method, ()))
    if not multipliers:
        return None
    default_value = handler_def.get("default_spatial_upsampling", "")
    scale = parse_multiplier_suffix(default_value, method, multipliers[0])
    return scale if scale in multipliers else multipliers[0]


class SimpleScaleSuffixMixin:
    """Value helpers writing '<method>*<multiplier>' while accepting the legacy concatenated form."""

    def _method_keys(self):
        handler_def = self.query_upsampler_def()
        return [key for _, key in _method_choices(handler_def)]

    def split_value(self, value):
        text = str(value or "").strip().lower()
        for method in sorted(self._method_keys(), key=len, reverse=True):
            if text.startswith(method):
                suffix = text[len(method):]
                multipliers = tuple(self.query_upsampler_def().get("multipliers", {}).get(method, ()))
                if not multipliers:
                    return (method, 1.0) if not suffix else None
                scale = parse_multiplier_suffix(text, method, 2.0)
                return None if scale is None else (method, scale)
        return None

    def build_value(self, method, scale):
        method = str(method or "").strip().lower()
        if method not in self._method_keys():
            return None
        multipliers = self.query_upsampler_def().get("multipliers", {}).get(method, ())
        if not multipliers:
            return method
        scale = float(scale or 0)
        if scale not in multipliers:
            scale = _default_multiplier_from_def(self.query_upsampler_def(), method) or 0
        return format_multiplier_value(method, scale)

    def is_upsampling(self, value) -> bool:
        return self.split_value(value) is not None


def resize_x2_vae_output(sample, scale):
    """Brings the output of a VAE decoder that always upsamples x2 to the selected multiplier.

    x2 is the decoder's own output and is returned untouched (the reference fast path). Any other
    multiplier is a bicubic resize of the same tensor — the reference routes it through its Lanczos
    plugin, which is not vendored; bicubic is what that plugin is called with here too.
    """
    if scale == 2.0:
        return sample
    target = (round(sample.shape[-2] * scale / 2), round(sample.shape[-1] * scale / 2))
    import torch
    batched = sample.dim() == 4
    work = sample if batched else sample.unsqueeze(0)
    out = torch.nn.functional.interpolate(work, size=target, mode="bicubic", align_corners=False)
    return out if batched else out.squeeze(0)