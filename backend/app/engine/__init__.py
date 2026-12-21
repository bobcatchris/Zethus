# Core inference runtime.
#
# * worker.py       - isolated worker subprocess (IPC queue, hardware lock, cancel flag); it stages a job for the native core
# * rocm_pacing.py  - the GPU memory telemetry (WDDM and procfs counters, the core's process, the desktop's share)
#
# Importing this package does not import torch; only worker.py and rocm_pacing.py
# do, and only inside the worker process.
