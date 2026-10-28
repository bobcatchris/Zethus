"""HF provider — hf_hub_download with token= for gated repos."""

from .base import BaseProvider, ProviderSpec


class HFProvider(BaseProvider):
    def load(self, model_class, *args, **kwargs):
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(
            repo_id=self.spec.url,
            filename=self.spec.model,
            token=self.spec.key,
            local_dir=kwargs.pop("local_dir", "ckpts"),
        )
        if "checkpoint_path" in kwargs:
            kwargs["checkpoint_path"] = local_path
        elif "vae_pth" in kwargs:
            kwargs["vae_pth"] = local_path
        return model_class(*args, **kwargs)
