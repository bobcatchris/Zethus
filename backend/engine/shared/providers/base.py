"""
Provider layer — lets each Wan model (T5 / VAE / transformer) load from a
local checkpoint, a HuggingFace hub repo (with token), or an OpenAI-compatible
HTTP endpoint (inference.sh / infron.ai style).

Unset env vars → 100% local loading, byte-identical to stock behavior.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProviderSpec:
    provider: str
    url: Optional[str] = None
    key: Optional[str] = None
    model: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def provider_type(self) -> str:
        return self.provider

    def is_local(self) -> bool:
        return not self.provider or self.provider.lower() == "local"

    def is_hf(self) -> bool:
        return bool(self.provider and self.provider.lower() == "hf")

    def is_openai(self) -> bool:
        return bool(self.provider and self.provider.lower() in ("openai", "remote", "infron"))

    @classmethod
    def from_env(cls, prefix: str) -> Optional["ProviderSpec"]:
        """Build a spec from ZETHUS_<NAME>_{URL,KEY,MODEL} env vars.

        Returns None when the component has no remote config (URL+MODEL),
        which callers treat as "load from the local checkpoint".
        """
        url = os.environ.get(f"{prefix}_URL")
        key = os.environ.get(f"{prefix}_KEY")
        model = os.environ.get(f"{prefix}_MODEL")
        if not url or not model:
            return None
        return cls(
            provider="openai" if url.startswith("http") else "hf",
            url=url,
            key=key,
            model=model,
        )


class BaseProvider(ABC):
    """Loads a model instance for a given ProviderSpec."""

    def __init__(self, spec: Optional[ProviderSpec] = None):
        self.spec = spec

    @abstractmethod
    def load(self, model_class, *args, **kwargs):
        ...
