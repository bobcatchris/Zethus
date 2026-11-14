"""CPU unit probe for Krea 2 image-to-image conditioning.

Verifies:
A. engine_bridge._generate_family for krea_noct / krea2_turbo / krea2_raw without an Edit LoRA
   passes input_frames + denoising_strength and does NOT pass input_ref_images / video_prompt_type='I'
   (which without an Edit LoRA overlays the reference image over the generated frame).
B. Default UI denoising_strength=1.0 maps to 0.75 for ordinary Krea 2 img2img with an explanatory
   note; explicit strengths < 1.0 are forwarded verbatim.
C. Attaching an Edit/Style/Control LoRA retains input_ref_images + video_prompt_type='I'.
D. Krea2Pipeline.__call__ runs maskless flow-matching img2img when source_image is passed without
   image_mask: it encodes the source image via VAE, mixes original latents with noise according
   to denoising_strength, keeps transformer token sequence un-concatenated (target_len only),
   and runs only the sliced denoising steps.
"""
from __future__ import annotations

import base64
import io
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "backend" / "engine"))
os.environ.setdefault("ZETHUS_ROOT", str(REPO_ROOT))


def check(cond: bool, msg: str, detail: str = ""):
    if cond:
        print(f"[PASS] {msg}" + (f"  -- {detail}" if detail else ""))
    else:
        print(f"[FAIL] {msg}" + (f"  -- {detail}" if detail else ""))
        sys.exit(1)


def _png_b64(w: int, h: int, color=(40, 120, 200)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _run_bridge_case(family: str, denoising_strength: float, attached_loras=None):
    from app.engine import engine_bridge

    captured = {}

    class _FakePipeline:
        class _Inner:
            _interrupt = False

        pipeline = _Inner()

        def generate(self, **kwargs):
            captured.update(kwargs)
            w, h = kwargs["width"], kwargs["height"]
            return torch.zeros((3, 1, h, w), dtype=torch.uint8)

    handle = {"family": family, "pipeline": _FakePipeline(), "pipe": {}, "offloadobj": None}
    job = {
        "job_id": f"probe_krea_{family}",
        "prompt": "editorial portrait in warm sunlight",
        "negative_prompt": "",
        "resolution": "512x512",
        "steps": 8,
        "seed": 42,
        "denoising_strength": denoising_strength,
        "image_b64": _png_b64(640, 480),
        "_attached_loras": list(attached_loras or []),
    }
    res = engine_bridge._generate_family(
        handle,
        job,
        cancel_flag=None,
        emit=lambda _ev: None,
        vram_sample=lambda: (0.0, 0.0),
        stage={"prompt": job["prompt"], "applied": False, "seconds": None, "notes": []},
    )
    return captured, res


# Case A/B/C: engine_bridge routing across Krea families
for fam in ("krea_noct", "krea2_turbo", "krea2_raw"):
    calls, res = _run_bridge_case(fam, 0.65)
    check("input_ref_images" not in calls and "video_prompt_type" not in calls,
          f"{fam} img2img omits input_ref_images/video_prompt_type without Edit LoRA")
    check(isinstance(calls.get("input_frames"), Image.Image) and abs(calls.get("denoising_strength", 0) - 0.65) < 1e-6,
          f"{fam} img2img forwards input_frames and explicit denoising_strength=0.65")

    calls_def, res_def = _run_bridge_case(fam, 1.0)
    check("input_ref_images" not in calls_def and abs(calls_def.get("denoising_strength", 0) - 0.75) < 1e-6,
          f"{fam} img2img defaults denoising_strength=1.0 to 0.75",
          detail=f"notes={res_def.get('notes')}")
    check(any("0.75" in n for n in res_def.get("notes") or []),
          f"{fam} emits explanatory note when default strength=1.0 -> 0.75")

calls_edit, _ = _run_bridge_case(
    "krea_noct",
    1.0,
    attached_loras=[{"name": "krea2_general_edit_v2", "path": "krea2/krea2_general_edit_v2.safetensors", "strength": 1.0}],
)
check("input_ref_images" in calls_edit and calls_edit.get("video_prompt_type") == "I",
      "krea_noct with Edit LoRA attached keeps input_ref_images + video_prompt_type='I'")


# Case D: Krea2Pipeline.__call__ maskless img2img execution on CPU
from models.krea2.krea2_main import Krea2Pipeline  # noqa: E402


class _FakeVAE:
    def __init__(self):
        self.dtype = torch.float32
        self.config = SimpleNamespace(
            latents_mean=[0.0] * 16,
            latents_std=[1.0] * 16,
        )
        self.encoded_sizes = []

    def encode(self, tensor):
        self.encoded_sizes.append(tuple(tensor.shape))
        b, _, _, h, w = tensor.shape
        latent = torch.full((b, 16, 1, h // 8, w // 8), 2.5, dtype=torch.float32)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    def decode_to_cpu_uint8(self, latents):
        b, _, t, h, w = latents.shape
        return torch.full((b, 3, t, h * 8, w * 8), 128, dtype=torch.uint8)


class _FakeTransformer:
    def __init__(self):
        self.config = SimpleNamespace(patch=2)
        self._interrupt = False
        self.txtfusion = SimpleNamespace(_interrupt=False)
        self.seen_img_shapes = []
        self.seen_start_imgs = []

    def prepare_context(self, txt_list, mask, context_len):
        return txt_list[0][:, :context_len, :8]

    def prepare_timestep(self, t_values):
        n = t_values.shape[0]
        return torch.zeros((n, 8)), torch.zeros((n, 48))

    def __call__(self, img, context, t, tvec, pos, mask, NAG=None, neg_context=None, neg_mask=None, target_len=None):
        self.seen_img_shapes.append(tuple(img.shape))
        self.seen_start_imgs.append(img.detach().clone())
        # Zero velocity prediction preserves initial img state for deterministic inspection
        return torch.zeros((img.shape[0], target_len, img.shape[2]), dtype=img.dtype)


class _FakeEncoder:
    max_length = 16
    select_layers = (1,)
    _interrupt = False

    def __init__(self):
        self.qwen = SimpleNamespace(language_model=SimpleNamespace(_interrupt=False))

    def __call__(self, prompts, device, images=None):
        assert images is None, "standard img2img must not run Qwen3-VL grounding images"
        b = len(prompts)
        return torch.zeros((b, 8, 8)), torch.ones((b, 8), dtype=torch.bool)


fake_vae = _FakeVAE()
fake_xf = _FakeTransformer()
pipe = Krea2Pipeline(fake_xf, fake_vae, _FakeEncoder(), dtype=torch.float32)

# Override runtime_device to CPU for deterministic CPU unit testing
pipe_cls_prop = Krea2Pipeline.runtime_device
try:
    Krea2Pipeline.runtime_device = property(lambda self: torch.device("cpu"))
    src_img = Image.new("RGB", (192, 128), (200, 100, 50))
    step_events = []

    def _cb(step_idx, _latent, _force, **kw):
        step_events.append((step_idx, kw))

    out = pipe(
        prompts=["a fox"],
        width=128,
        height=128,
        steps=8,
        guidance=0.0,
        seed=7,
        source_image=src_img,
        denoising_strength=0.75,
        callback=_cb,
    )
finally:
    Krea2Pipeline.runtime_device = pipe_cls_prop

expected_tokens = (128 // 16) * (128 // 16)  # 64 packed patch=2 tokens
check(len(fake_vae.encoded_sizes) == 1 and fake_vae.encoded_sizes[0] == (1, 3, 1, 128, 128),
      "Krea2Pipeline encodes source_image resized to target 128x128",
      detail=str(fake_vae.encoded_sizes))
check(all(s == (1, expected_tokens, 64) for s in fake_xf.seen_img_shapes),
      "transformer receives ONLY target canvas tokens (no reference_tokens concatenated)",
      detail=str(fake_xf.seen_img_shapes))
check(len(fake_xf.seen_img_shapes) == 6,
      "denoising_strength=0.75 at 8 steps slices schedule to 6 denoising steps",
      detail=f"ran {len(fake_xf.seen_img_shapes)} steps, init event={step_events[0]}")
# Since original latent is constant +2.5 and noise has mean ~0, noised img must carry positive mean > 0.15
init_mean = float(fake_xf.seen_start_imgs[0].mean())
check(init_mean > 0.15,
      "initial denoising latent carries source_image signal rather than pure zero-mean noise",
      detail=f"init_mean={init_mean:.4f}")
check(tuple(out.shape) == (1, 3, 128, 128),
      "output shape matches (1, 3, H, W)",
      detail=str(tuple(out.shape)))

print("\nALL PASSED")
