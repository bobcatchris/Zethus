"""HIP libdevice shims for Triton 3.7 on ROCm.

Triton 3.7's ``triton.language.extra.hip.libdevice`` dropped the round-to-nearest
intrinsics (``mul_rn`` / ``add_rn`` / ``sub_rn``) that the fused RoPE kernels call.
On fp32 those three operations ARE the plain IEEE-754 round-to-nearest multiply,
add and subtract -- the only rounding mode Triton arithmetic has -- so a jit shim
performs exactly the same arithmetic the CUDA libdevice intrinsics would. The
shims exist so the LTX-family rope kernels compile on this stack; on CUDA nothing
is patched (the intrinsics are present).

``install()`` is idempotent, torch-free to import, and must run before the first
generation (engine_bridge.prepare_environment calls it during worker startup).
"""
from __future__ import annotations

import triton
import triton.language as tl


def _mul_rn(a, b):
    return a * b


def _add_rn(a, b):
    return a + b


def _sub_rn(a, b):
    return a - b


_installed = False


def _install_distributed_shims() -> list[str]:
    """Ensure torch.distributed has the minimal symbols required for FLA inference on Windows ROCm."""
    import sys
    import types
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        return []

    patched = []
    try:
        from torch.distributed.device_mesh import DeviceMesh
        if not hasattr(dist, "DeviceMesh"):
            dist.DeviceMesh = DeviceMesh
            patched.append("DeviceMesh")
    except Exception:
        if not hasattr(dist, "DeviceMesh"):
            class DummyDeviceMesh:
                pass
            dist.DeviceMesh = DummyDeviceMesh
            patched.append("DummyDeviceMesh")

    if not hasattr(dist, "all_gather_into_tensor"):
        dist.all_gather_into_tensor = getattr(dist, "_all_gather_base", lambda *a, **kw: None)
        patched.append("all_gather_into_tensor")

    if "torch.distributed.tensor" not in sys.modules:
        dt_mod = types.ModuleType("torch.distributed.tensor")
        dt_mod.Replicate = lambda: None
        dt_mod.Shard = lambda *a: None
        dt_mod.Placement = type("Placement", (), {})
        dt_mod.distribute_module = lambda m, *a, **kw: m
        dt_mod.DTensor = type("DTensor", (torch.Tensor,), {})
        sys.modules["torch.distributed.tensor"] = dt_mod
        patched.append("torch.distributed.tensor")

    if "torch.distributed.tensor.parallel" not in sys.modules:
        dt_par = types.ModuleType("torch.distributed.tensor.parallel")
        class DummyParallelStyle:
            def __init__(self, *a, **kw): pass
        dt_par.ParallelStyle = DummyParallelStyle
        sys.modules["torch.distributed.tensor.parallel"] = dt_par
        patched.append("torch.distributed.tensor.parallel")

    return patched


def install() -> list[str]:
    """Register the missing *_rn shims on the HIP backend's libdevice module.

    Triton's code generator resolves attributes of ``triton.language.extra.libdevice``
    against the active backend's module (``...extra.hip.libdevice`` on ROCm), so the
    shims must land there -- patching the dispatcher module would be bypassed.
    """
    global _installed
    if _installed:
        return []
    _install_distributed_shims()
    shims = {"mul_rn": _mul_rn, "add_rn": _add_rn, "sub_rn": _sub_rn}
    patched = []
    try:
        import triton.language.extra.hip.libdevice as backend_libdevice
    except ImportError:                          # not a ROCm triton: nothing to shim
        return []
    for name, fn in shims.items():
        if not hasattr(backend_libdevice, name):
            setattr(backend_libdevice, name, triton.jit(fn))
            patched.append(name)
    _installed = True
    return patched
