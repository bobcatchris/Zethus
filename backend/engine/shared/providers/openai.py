"""OpenAI-compatible provider — POST {url} with a Bearer key.

Works with inference.sh / infron.ai style endpoints:
  load:    {"model", "load": {"config", "ckpt"}} → {"state_dict": {name: bytes}}
  forward: {"model", "forward": {k: tensor}}    → {"output": {k: tensor}}
"""

import requests

from .base import BaseProvider, ProviderSpec


class OpenAICompatibleProvider(BaseProvider):
    def __init__(self, spec: ProviderSpec):
        super().__init__(spec)
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {spec.key}"
        self.session.headers["Content-Type"] = "application/json"

    def _post(self, payload: dict, stream=False):
        resp = self.session.post(self.spec.url, json=payload, stream=stream, timeout=300)
        if resp.status_code >= 400:
            try:
                err = resp.json()
            except Exception:
                err = {"error": resp.text}
            raise RuntimeError(f"OpenAI provider error ({resp.status_code}): {err}") from None
        return resp

    def load(self, model_class, *args, **kwargs):
        import torch

        cfg = kwargs.pop("config", None) or {}
        checkpoint_path = kwargs.pop("checkpoint_path", kwargs.get("vae_pth", None))
        payload = {
            "model": self.spec.model,
            "load": {"config": cfg, "ckpt": checkpoint_path},
        }
        state_dict = {
            k: torch.frombuffer(v).contiguous()
            for k, v in self._post(payload, stream=True).json()["state_dict"].items()
        }
        model = model_class(*args, **kwargs)
        model.load_state_dict(state_dict)
        return model

    def forward(self, **kwargs) -> dict:
        import torch

        payload = {
            "model": self.spec.model,
            "forward": {
                k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                for k, v in kwargs.items()
            },
        }
        out = {}
        for k, v in self._post(payload).json()["output"].items():
            out[k] = torch.tensor(v)
        return out

    def close(self):
        self.session.close()
