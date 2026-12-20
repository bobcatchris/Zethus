# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Round-to-nearest libdevice ops + the few transcendentals the repo's Triton kernels use, portable across backends.

The `*_rn` intrinsics exist only in `triton.language.extra.cuda.libdevice`: their purpose on NVIDIA is to force IEEE
round-to-nearest and to stop the compiler from substituting faster approximations or contracting into FMAs. Triton's
HIP bindings (`triton.language.extra.hip.libdevice`) do not define them at all.

Why importing the generic `triton.language.extra.libdevice` from anywhere but itself breaks: that module is a file of
bare stubs (`def exp(arg0): ...` — no decorator, returns None), and kernels using it work only because the backends'
`get_module_map()` rewrites that one exact dotted module name onto the backend module at TTIR generation
(`triton/backends/{amd,nvidia}/compiler.py`). A re-exported reference out of another module is never rewritten: the
stub is called like a plain Python function at trace time and returns None (`1.0 + None` inside a kernel — the
`_causal_pad_kernel` failure of 2026-10-14). So this shim never touches the alias: on each backend it binds the
backend module itself (`extra.cuda` / `extra.hip`), whose functions are real `core.extern` builtins.

On gfx1100 the native FP32 instructions the fallbacks map to are IEEE correctly rounded already (`v_mul_f32`,
`v_add_f32`, `v_sub_f32`; `tl.fdiv(ieee_rounding=True)`; OCML `sqrt`), so the *_rn semantics — and speed — are
identical here. On CUDA nothing changes: the same extern calls the module map would have produced."""
import torch
import triton
import triton.language as tl

_IS_HIP = getattr(torch.version, "hip", None) is not None

if _IS_HIP:
    from triton.language.extra.hip import libdevice as _bl
else:
    from triton.language.extra.cuda import libdevice as _bl

if not _IS_HIP or hasattr(_backend := _bl, "sqrt_rn"):
    mul_rn = _bl.mul_rn
    sub_rn = _bl.sub_rn
    add_rn = _bl.add_rn
    div_rn = _bl.div_rn
    sqrt_rn = _bl.sqrt_rn
else:  # HIP: plain FP32 ops, correctly rounded by the hardware; kernels keeping strict op order disable fp fusion

    @triton.jit
    def mul_rn(a, b):
        return a * b

    @triton.jit
    def sub_rn(a, b):
        return a - b

    @triton.jit
    def add_rn(a, b):
        return a + b

    @triton.jit
    def div_rn(a, b):
        return tl.fdiv(a, b, ieee_rounding=True)

    @triton.jit
    def sqrt_rn(x):
        return _backend.sqrt(x)  # OCML's FP32 sqrt is correctly rounded


# present in both backends' bindings as real externs; forwarded from the backend module (never the alias) so the
# module_map is not needed
exp = _bl.exp
rsqrt = _bl.rsqrt
sin = _bl.sin
