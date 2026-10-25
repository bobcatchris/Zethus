# RDNA3 silicon kernel suite (gfx1100).
#
# * wangp_veda.pyd  - native Wave32 HIP sparse attention (binary extension)
# * wangp_wmma.pyd  - native HIP/WMMA flash attention + Argon int8 GEMM (binary extension)
# * hip_flash.py    - host-side wrapper for the WMMA flash-attention kernel
# * elementwise.py  - fused SwiGLU / gated residual / RMSNorm+RoPE Triton kernels
#
# The binary extensions are optional at import time: they link against the HIP
# runtime that ships inside the ROCm torch build, and every consumer falls back
# to a reference path when `available()` is False.
