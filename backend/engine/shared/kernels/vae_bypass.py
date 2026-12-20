# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Scoped MIOpen bypass for VAE encode/decode (opt-in with WGP_VAE_NOMIOPEN=1).

The VAE phases are convolution-dominated; on Windows ROCm, MIOpen may pick slow solvers for the causal
3D/2D convs (naive fallbacks, per-shape tuning stalls). Disabling cuDNN (which maps to MIOpen on ROCm)
around ONLY the VAE calls routes the convolutions to ATen's vol2col/im2col + rocBLAS GEMM path, which can
be substantially faster on RDNA3 at the cost of some peak VRAM — acceptable on a 24 GB card.

Default off: the context manager is a no-op unless the env var is set, so behaviour is unchanged for
callers and for NVIDIA (where cuDNN's VAE kernels are usually the fastest option)."""
import contextlib
import functools
import os

import torch


def _enabled():
    return os.environ.get("WGP_VAE_NOMIOPEN", "0") == "1" and torch.backends.cudnn.is_available()


@contextlib.contextmanager
def vae_conv_bypass():
    if _enabled():
        with torch.backends.cudnn.flags(enabled=False):
            yield
    else:
        yield


def vae_bypass_scoped(fn):
    """Decorate a whole-function VAE entry point (one that returns its result rather than yielding)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with vae_conv_bypass():
            return fn(*args, **kwargs)
    return wrapper
