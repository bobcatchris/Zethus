"""Provider dispatch — local (default) / HuggingFace hub / OpenAI-compatible API."""

from typing import Optional

from .base import BaseProvider, ProviderSpec
from .hf import HFProvider
from .local import LocalProvider
from .openai import OpenAICompatibleProvider


def load_via(spec: Optional[ProviderSpec], model_class, *args, **kwargs):
    """Dispatch to the right provider based on spec.provider.

    spec is None → local checkpoint loading (stock behavior, no env vars set).
    """
    if spec is None or spec.is_local():
        return LocalProvider(spec).load(model_class, *args, **kwargs)
    elif spec.is_hf():
        return HFProvider(spec).load(model_class, *args, **kwargs)
    else:
        return OpenAICompatibleProvider(spec).load(model_class, *args, **kwargs)


def get_specs() -> dict:
    """Build per-component specs from the 9 optional ZETHUS_* env vars.

    Components with no env config are simply absent — callers treat a missing
    spec as "load from the local checkpoint".
    """
    prefixes = {
        "transformer": "ZETHUS_TRANSFORMER",
        "text_encoder": "ZETHUS_T5",
        "vae": "ZETHUS_VAE",
    }
    specs = {}
    for name, prefix in prefixes.items():
        spec = ProviderSpec.from_env(prefix)
        if spec is not None:
            specs[name] = spec
    return specs


__all__ = [
    "BaseProvider",
    "ProviderSpec",
    "LocalProvider",
    "HFProvider",
    "OpenAICompatibleProvider",
    "load_via",
    "get_specs",
]
