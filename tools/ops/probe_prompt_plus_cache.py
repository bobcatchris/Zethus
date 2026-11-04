"""CPU-only probe: Prompt+ must not let the engine's GGUF dense-weight cache fill the card past the cap.

On the CUDA cell the engine has no fast kernel for a Q4_K/Q6_K weight (llama.cpp's kernels are not installed and
the Triton ones are HIP-only), so every linear dequantises to a dense copy and the engine keeps each copy it has
room for. It asks the card for 4 GB of headroom, not for the project's cap: the 9 GB Q4_K_M language model is 18 GB
dense, the first forward pass took the card from 1.1 GB to 14.2 GB in two seconds, and the VRAM guard cancelled the
job (13,586 MB bound) after five tokens, which reached the page as "the Prompt+ language model could not write a
prompt". With the cache off the same rewrite completed in 39 s and peaked at 9.3 GB.

`prompt_plus._bound_dense_weight_cache` switches the cache off for the stage's lifetime where that is the cure, and
leaves it alone where it is not (HIP, llama.cpp's kernels present, an owner who set WGP_GGUF_DENSE_CACHE).
`_restore_dense_weight_cache` gives the engine its own setting back. No GPU, no torch, no engine import:

    python tools/ops/probe_prompt_plus_cache.py
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import prompt_plus as pp  # noqa: E402

SOURCE = (ROOT / "backend" / "app" / "engine" / "prompt_plus.py").read_text(encoding="utf-8")
failures = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def engine(cache: bool = True, kernels: bool = False):
    """A stand-in for shared.qtypes.gguf, installed where `from shared.qtypes import gguf` finds it."""
    fake = types.SimpleNamespace(_GGUF_DENSE_CACHE=cache, _gguf_cuda_kernels_enabled=lambda: kernels)
    package = types.ModuleType("shared.qtypes")
    package.gguf = fake
    sys.modules["shared"] = types.ModuleType("shared")
    sys.modules["shared.qtypes"] = package
    sys.modules["shared.qtypes.gguf"] = fake
    pp._DENSE_CACHE_WAS = None
    return fake


def cleanup():
    for name in ("shared", "shared.qtypes", "shared.qtypes.gguf"):
        sys.modules.pop(name, None)
    pp._DENSE_CACHE_WAS = None


try:
    # ---- the CUDA cell: no kernels, no owner setting -> the cache goes off, and comes back
    fake = engine()
    switched = pp._bound_dense_weight_cache(fake, None, environ={})
    check("CUDA, no llama.cpp kernels, no setting: the dense cache is switched off", switched and fake._GGUF_DENSE_CACHE is False)
    check("the engine's own setting is remembered", pp._DENSE_CACHE_WAS is True)
    again = pp._bound_dense_weight_cache(fake, None, environ={})
    check("a second call does not clobber what was remembered", again is False and pp._DENSE_CACHE_WAS is True)
    pp._restore_dense_weight_cache()
    check("release gives the engine its own setting back", fake._GGUF_DENSE_CACHE is True and pp._DENSE_CACHE_WAS is None)
    pp._restore_dense_weight_cache()
    check("restoring twice is harmless", fake._GGUF_DENSE_CACHE is True)

    # ---- where it must not touch anything
    fake = engine()
    check("HIP (the ROCm cell): untouched", pp._bound_dense_weight_cache(fake, "7.2.0", environ={}) is False and fake._GGUF_DENSE_CACHE is True)
    fake = engine(kernels=True)
    check("llama.cpp CUDA kernels present: untouched", pp._bound_dense_weight_cache(fake, None, environ={}) is False and fake._GGUF_DENSE_CACHE is True)
    fake = engine()
    check("an owner who set WGP_GGUF_DENSE_CACHE=1 keeps it", pp._bound_dense_weight_cache(fake, None, environ={"WGP_GGUF_DENSE_CACHE": "1"}) is False
          and fake._GGUF_DENSE_CACHE is True)
    fake = engine(cache=False)
    check("an owner who set it to 0 keeps 0 and nothing is remembered",
          pp._bound_dense_weight_cache(fake, None, environ={"WGP_GGUF_DENSE_CACHE": "0"}) is False and pp._DENSE_CACHE_WAS is None)
    fake = engine(cache=False)
    switched = pp._bound_dense_weight_cache(fake, None, environ={})
    pp._restore_dense_weight_cache()
    check("a cache the engine had off stays off after the round trip", switched and fake._GGUF_DENSE_CACHE is False)
finally:
    cleanup()

# ---- the wiring, read from the source
load = re.search(r"def _load\(.*?\n(?=def )", SOURCE, re.S)
release = re.search(r"def _release\(.*?\n(?=# MiniMax|def )", SOURCE, re.S)
rewrite = re.search(r"def rewrite\(.*", SOURCE, re.S)
check("_load bounds the cache after the engine's environment is prepared",
      load is not None and re.search(r"engine_bridge\.prepare_environment\(\)\s*\n\s*_bound_dense_weight_cache\(gguf_qtypes, torch\.version\.hip\)", load.group(0)) is not None)
check("_load passes the loader's own HIP flag, not a guess", load is not None and "torch.version.hip" in load.group(0))
check("_release restores the setting", release is not None and "_restore_dense_weight_cache()" in release.group(0))
check("a failed load restores it too (both failure branches)", rewrite is not None and rewrite.group(0).count("_restore_dense_weight_cache()") >= 2)
check("the module is still torch-free to import", re.search(r"^(import torch|from torch)", SOURCE, re.M) is None)

print(f"\n{'FAILED' if failures else 'OK'}: {failures} failing check(s)")
sys.exit(1 if failures else 0)
