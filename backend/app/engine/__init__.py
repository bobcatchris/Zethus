# Core inference runtime.
#
# * worker.py       - isolated PyTorch/ROCm worker subprocess (IPC queue, hardware lock, cancel flag)
# * rocm_pacing.py  - WDDM launch pacer, hipStreamQuery flushes, hold_blocks VRAM residency (extracted from Wan2GP rocm_tuning.py)
# * dit/ vae/ schedulers/ - model factories and pipelines (later milestones)
#
# Importing this package does not import torch; only worker.py and rocm_pacing.py
# do, and only inside the worker process.
