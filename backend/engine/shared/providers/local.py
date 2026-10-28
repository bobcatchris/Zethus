"""Local provider — checkpoint on disk, stock behavior."""

from .base import BaseProvider, ProviderSpec


class LocalProvider(BaseProvider):
    def load(self, model_class, *args, **kwargs):
        return model_class(*args, **kwargs)
