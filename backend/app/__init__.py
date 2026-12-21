# Zethus backend application package.
#
# Importing ``app`` must stay cheap and torch-free so the FastAPI gateway process never links the ROCm runtime:
# the heavy imports (torch, triton) happen only inside the engine worker subprocess.
#
# The vendored reference engine (``backend/engine``) is not on this package's import path and none of its modules
# is imported here. Its checkpoints, configs, model defaults and FFmpeg build are read as files
# (``config.REFERENCE_ENGINE_ROOT``), and the Prompt+ reference sheets are read from theirs with ast. The memory
# manager that lived in it went with the Python engine (handoff 2026-12-20, Section 2); tools/ops/probe_mmgp_free.py
# holds the gateway to this.

__version__ = "0.1.0"
