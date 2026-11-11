# RDNA3 silicon kernel suite (gfx1100).
#
# * *_veda.pyd      - native Wave32 HIP sparse attention (binary extension)
# * *_wmma.pyd      - native HIP/WMMA flash attention + int8 GEMM (binary extension)
# * hip_flash.py    - host-side wrapper for the WMMA flash-attention kernel
# * elementwise.py  - fused SwiGLU / gated residual / RMSNorm+RoPE Triton kernels
#
# The binary extensions are optional at import time: they link against the HIP
# runtime that ships inside the ROCm torch build, and every consumer falls back
# to a reference path when `available()` is False.
#
# The extensions are located by file-name suffix (`native_module("wmma")`), never
# by a hard-coded module name: a rebuilt or re-prefixed binary is picked up without
# touching any Python source, and the module keeps whatever name its `PyInit_*`
# symbol was compiled under.
import importlib
from pathlib import Path

_NATIVE_DIR = Path(__file__).resolve().parent
_native_cache: dict = {}


def native_module(kind: str):
    """Import the prebuilt native kernel extension whose file is named ``*_<kind>.pyd``
    (``kind`` is ``"wmma"`` or ``"veda"``). Returns the module, or ``None`` when the binary
    is absent or cannot be loaded (wrong ABI, missing HIP runtime). The outcome, including
    a miss, is cached for the life of the process."""
    if kind in _native_cache:
        return _native_cache[kind]
    module = None
    for path in sorted(_NATIVE_DIR.glob(f"*_{kind}.pyd")):
        try:
            module = importlib.import_module(f"{__name__}.{path.stem}")
            break
        except Exception:
            continue
    _native_cache[kind] = module
    return module


def engine_native_module(kind: str):
    """The same resolver, for the vendored engine's own imports (`shared.kernels.*`).

    The vendored files used to import the binary by its literal file stem, which meant the
    brand lived in a Python import line and a rebuild under another name needed a source
    edit. Resolving by suffix here keeps the shipped artefacts free to be re-prefixed: the
    engine package and this one share one directory, so the glob is the same and only the
    module name the interpreter uses to load it differs."""
    if kind in _native_cache:
        return _native_cache[kind]
    module = None
    for path in sorted(_NATIVE_DIR.glob(f"*_{kind}.pyd")):
        try:
            module = importlib.import_module(f"shared.kernels.{path.stem}")
            break
        except Exception:
            continue
    _native_cache[kind] = module
    return module
